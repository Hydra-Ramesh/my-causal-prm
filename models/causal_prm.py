import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List

SPECIAL_CAUSAL_TOKEN = "<|causal_score|>"


def format_prm_prompt(state_history: str, candidate_action: str) -> str:
    return (
        f"<|im_start|>system\n"
        f"You are a Causal Process Reward Model (Causal-PRM). "
        f"Evaluate the exact causal necessity of the candidate action toward solving the task.<|im_end|>\n"
        f"<|im_start|>user\n"
        f"[EXECUTION HISTORY]\n{state_history}\n\n"
        f"[CANDIDATE ACTION]\n{candidate_action}\n\n"
        f"Assign credit: +1.0 for pivotal standalone fix, +0.5 for coupled epistatic step, "
        f"0.0 for distractor/no-op, -1.0 for destructive bug.<|im_end|>\n"
        f"<|im_start|>assistant\nCausal score:"
    )


class MockTransformerBackbone(nn.Module):
    def __init__(self, vocab_size: int = 1000, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.hidden_size = hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(input_ids)
        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)


class CausalPRM(nn.Module):
    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        load_in_4bit: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        is_mock: bool = False,
        mock_hidden_size: int = 64,
        vocab_size: int = 1000,
        init_lora: bool = True,
    ):
        super().__init__()
        self.is_mock = is_mock
        self.base_model_name = base_model_name
        self.load_in_4bit = load_in_4bit
        self.mock_hidden_size = mock_hidden_size
        self.vocab_size = vocab_size
        self.decision_threshold = 0.35
        self.score_token = SPECIAL_CAUSAL_TOKEN

        if is_mock:
            self.backbone = MockTransformerBackbone(
                vocab_size=vocab_size,
                hidden_size=mock_hidden_size,
                num_layers=2,
            )
            hidden_size = mock_hidden_size
            self.tokenizer = None
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            try:
                from peft import LoraConfig, get_peft_model, TaskType
            except ImportError:
                LoraConfig = None

            self.tokenizer = AutoTokenizer.from_pretrained(
                base_model_name, trust_remote_code=True, padding_side="right"
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                base_lm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                    use_kernels=False,
                )
            else:
                base_lm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    dtype=torch.float32,
                    trust_remote_code=True,
                    use_kernels=False,
                )

            hidden_size = base_lm.config.hidden_size

            if init_lora and LoraConfig is not None:
                if load_in_4bit:
                    from peft import prepare_model_for_kbit_training
                    base_lm.config.use_cache = False
                    base_lm = prepare_model_for_kbit_training(base_lm, use_gradient_checkpointing=True)
                if target_modules is None:
                    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
                peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=target_modules,
                )
                self.backbone = get_peft_model(base_lm, peft_config)
            else:
                self.backbone = base_lm

        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh(),
        )
        # Auxiliary causal heads: redundancy (distractor vs pivotal) & downstream dependency break
        self.redundancy_head = nn.Linear(hidden_size, 1)
        self.break_head = nn.Linear(hidden_size, 1)

        if not is_mock:
            backbone_device = next(self.backbone.parameters()).device
            self.value_head = self.value_head.to(device=backbone_device, dtype=torch.float32)
            self.redundancy_head = self.redundancy_head.to(device=backbone_device, dtype=torch.float32)
            self.break_head = self.break_head.to(device=backbone_device, dtype=torch.float32)
        self.loss_fn = nn.SmoothL1Loss(beta=0.25)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        redundancy_labels: Optional[torch.Tensor] = None,
        break_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = input_ids.shape[0]

        if self.is_mock:
            hidden_states = self.backbone(input_ids, attention_mask=attention_mask)
        else:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]

        if attention_mask is not None:
            last_indices = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            pooled_repr = hidden_states[torch.arange(batch_size, device=hidden_states.device), last_indices]
        else:
            pooled_repr = hidden_states[:, -1, :]

        head_param = next(self.value_head.parameters())
        pooled_repr = pooled_repr.to(device=head_param.device, dtype=head_param.dtype)
        pooled_repr = F.layer_norm(pooled_repr, (pooled_repr.shape[-1],))

        scores = self.value_head(pooled_repr)
        aux_repr = pooled_repr.detach()
        redundancy_logits = self.redundancy_head(aux_repr)
        break_logits = self.break_head(aux_repr)

        result = {
            "scores": scores,
            "redundancy_logits": redundancy_logits,
            "break_logits": break_logits,
        }

        if labels is not None:
            loss = self.loss_fn(scores.view(-1), labels.to(device=scores.device, dtype=scores.dtype).view(-1))
            if redundancy_labels is not None:
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                    redundancy_logits.view(-1),
                    redundancy_labels.to(device=scores.device, dtype=scores.dtype).view(-1),
                )
            if break_labels is not None:
                loss = loss + 0.15 * F.binary_cross_entropy_with_logits(
                    break_logits.view(-1),
                    break_labels.to(device=scores.device, dtype=scores.dtype).view(-1),
                )
            result["loss"] = loss

        return result

    def predict_details(self, state_history: str, candidate_action: str) -> Dict[str, float]:
        if self.is_mock or self.tokenizer is None:
            dummy_input = torch.tensor([[1, 2, 3]], dtype=torch.long)
            with torch.no_grad():
                out = self.forward(dummy_input)
        else:
            prompt = format_prm_prompt(state_history, candidate_action)
            inputs = self.tokenizer(prompt, return_tensors="pt")
            device = next(self.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self.forward(**inputs)

        return {
            "causal_score": float(out["scores"].item()),
            "is_redundant_prob": float(torch.sigmoid(out["redundancy_logits"]).item()),
            "will_break_prob": float(torch.sigmoid(out["break_logits"]).item()),
        }

    def predict_score(self, state_history: str, candidate_action: str) -> float:
        return self.predict_details(state_history, candidate_action)["causal_score"]

    def save_checkpoint(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        meta = {
            "base_model_name": self.base_model_name,
            "is_mock": self.is_mock,
            "load_in_4bit": self.load_in_4bit,
            "mock_hidden_size": self.mock_hidden_size,
            "vocab_size": self.vocab_size,
            "decision_threshold": float(self.decision_threshold),
        }
        with open(os.path.join(save_dir, "prm_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        torch.save(self.value_head.state_dict(), os.path.join(save_dir, "value_head.pt"))
        torch.save(
            {
                "redundancy_head": self.redundancy_head.state_dict(),
                "break_head": self.break_head.state_dict(),
            },
            os.path.join(save_dir, "aux_heads.pt"),
        )
        if self.is_mock:
            torch.save(self.backbone.state_dict(), os.path.join(save_dir, "mock_backbone.pt"))
        else:
            adapter_dir = os.path.join(save_dir, "adapter")
            self.backbone.save_pretrained(adapter_dir)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(adapter_dir)

    @classmethod
    def from_checkpoint(cls, save_dir: str, load_in_4bit: Optional[bool] = None) -> "CausalPRM":
        with open(os.path.join(save_dir, "prm_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)

        use_4bit = meta.get("load_in_4bit", False) if load_in_4bit is None else load_in_4bit
        model = cls(
            base_model_name=meta["base_model_name"],
            is_mock=meta.get("is_mock", False),
            load_in_4bit=use_4bit,
            mock_hidden_size=meta.get("mock_hidden_size", 64),
            vocab_size=meta.get("vocab_size", 1000),
            init_lora=False,
        )
        model.decision_threshold = float(meta.get("decision_threshold", 0.35))
        if model.is_mock:
            bb_path = os.path.join(save_dir, "mock_backbone.pt")
            if os.path.exists(bb_path):
                model.backbone.load_state_dict(torch.load(bb_path, map_location="cpu"))
        else:
            from peft import PeftModel
            from transformers import AutoTokenizer
            adapter_dir = os.path.join(save_dir, "adapter")
            model.tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
            model.backbone = PeftModel.from_pretrained(model.backbone, adapter_dir)

        head_dev = next(model.value_head.parameters()).device
        vh_state = torch.load(os.path.join(save_dir, "value_head.pt"), map_location=head_dev)
        model.value_head.load_state_dict(vh_state)

        aux_path = os.path.join(save_dir, "aux_heads.pt")
        if os.path.exists(aux_path):
            aux_state = torch.load(aux_path, map_location=head_dev)
            model.redundancy_head.load_state_dict(aux_state["redundancy_head"])
            model.break_head.load_state_dict(aux_state["break_head"])

        model.eval()
        return model