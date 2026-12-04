import os
import sys
import argparse
from typing import Optional, Dict, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_cipo_advantages(
    outcome_rewards: torch.Tensor,
    causal_step_scores: torch.Tensor,
    alpha: float = 0.5,
    lam: float = 0.25,
    eps_threshold: float = 0.08
) -> torch.Tensor:
    mean_r = outcome_rewards.mean()
    std_r = outcome_rewards.std()
    if std_r < 1e-6 or torch.isnan(std_r):
        std_r = torch.tensor(1.0, device=outcome_rewards.device)

    group_adv = ((outcome_rewards - mean_r) / std_r).unsqueeze(-1)  # [G, 1]

    spurious_mask = (causal_step_scores.abs() < eps_threshold).float()
    step_advantages = group_adv + (alpha * causal_step_scores) - (lam * spurious_mask)
    return step_advantages


def compute_standard_grpo_advantages(
    outcome_rewards: torch.Tensor,
    seq_len: int
) -> torch.Tensor:
    mean_r = outcome_rewards.mean()
    std_r = outcome_rewards.std()
    if std_r < 1e-6 or torch.isnan(std_r):
        std_r = torch.tensor(1.0, device=outcome_rewards.device)
    group_adv = ((outcome_rewards - mean_r) / std_r).unsqueeze(-1)  # [G, 1]
    return group_adv.expand(-1, seq_len)


class MockPolicyModel(nn.Module):
    def __init__(self, vocab_size: int = 1000, hidden_size: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embedding(input_ids)
        logits = self.linear(h)
        return logits


class CIPOTrainer:
    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: Optional[nn.Module] = None,
        mode: str = "cipo_grpo",
        lr: float = 1e-5,
        alpha: float = 0.5,
        lam: float = 0.25,
        eps_threshold: float = 0.08,
        clip_eps: float = 0.2,
        kl_beta: float = 0.04
    ):
        self.policy = policy_model
        self.ref_model = ref_model
        self.mode = mode
        self.lr = lr
        self.alpha = alpha if mode == "cipo_grpo" else 0.0
        self.lam = lam if mode == "cipo_grpo" else 0.0
        self.eps_threshold = eps_threshold
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta

        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params if trainable_params else self.policy.parameters(), lr=self.lr
        )

    @staticmethod
    def extract_logits(model_output) -> torch.Tensor:
        return model_output.logits if hasattr(model_output, "logits") else model_output

    def compute_loss(
        self,
        logits: torch.Tensor,
        old_log_probs: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        ref_logits: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        action_log_probs = log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)

        ratio = torch.exp((action_log_probs - old_log_probs).clamp(-10.0, 10.0))

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        per_token_loss = -torch.min(surr1, surr2)

        if action_mask is not None:
            mask = action_mask.float()
            policy_loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            policy_loss = per_token_loss.mean()

        if ref_logits is not None:
            ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
            ref_action_lp = ref_log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
            log_diff = (ref_action_lp - action_log_probs).clamp(-10.0, 10.0)
            per_token_kl = torch.exp(log_diff) - log_diff - 1.0
            if action_mask is not None:
                kl = (per_token_kl * action_mask.float()).sum() / action_mask.float().sum().clamp(min=1.0)
            else:
                kl = per_token_kl.mean()
            loss = policy_loss + self.kl_beta * kl
            kl_val = float(kl.item())
        else:
            loss = policy_loss
            kl_val = 0.0

        stats = {
            "policy_loss": float(policy_loss.item()),
            "mean_advantage": float(advantages.mean().item()),
            "kl": kl_val
        }
        return loss, stats

    def train_step(
        self,
        input_ids: torch.Tensor,
        outcome_rewards: torch.Tensor,
        causal_step_scores: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        old_log_probs: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        self.policy.train()
        G, T = input_ids.shape

        if self.mode == "cipo_grpo":
            advantages = compute_cipo_advantages(
                outcome_rewards=outcome_rewards,
                causal_step_scores=causal_step_scores,
                alpha=self.alpha,
                lam=self.lam,
                eps_threshold=self.eps_threshold
            )
        else:
            advantages = compute_standard_grpo_advantages(
                outcome_rewards=outcome_rewards,
                seq_len=T
            )

        logits = self.extract_logits(self.policy(input_ids))
        if old_log_probs is None:
            with torch.no_grad():
                old_log_probs = F.log_softmax(logits.float(), dim=-1).gather(
                    dim=-1, index=input_ids.unsqueeze(-1)
                ).squeeze(-1)

        ref_logits = None
        if self.ref_model is not None:
            self.ref_model.eval()
            with torch.no_grad():
                ref_logits = self.extract_logits(self.ref_model(input_ids))

        loss, stats = self.compute_loss(
            logits=logits,
            old_log_probs=old_log_probs,
            actions=input_ids,
            advantages=advantages,
            ref_logits=ref_logits,
            action_mask=action_mask
        )

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.policy.parameters() if p.requires_grad], max_norm=1.0
        )
        self.optimizer.step()

        stats["total_loss"] = float(loss.item())
        stats["mode"] = self.mode
        return stats


def load_lora_policy(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    load_in_4bit: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16
):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
            use_kernels=False,
        )
        base.config.use_cache = False
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
            trust_remote_code=True,
            use_kernels=False,
        )

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    policy = get_peft_model(base, peft_cfg)
    return policy, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIPO GRPO Trainer")
    parser.add_argument("--mode", type=str, choices=["cipo_grpo", "standard_grpo"], default="cipo_grpo")
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()

    G, T = args.group_size, args.steps
    dummy_outcomes = torch.tensor([1.0, 1.0, 0.0, 0.0])
    dummy_causal_scores = torch.randn(G, T).clamp(-1.0, 1.0)

    if args.mode == "cipo_grpo":
        adv = compute_cipo_advantages(dummy_outcomes, dummy_causal_scores)
    else:
        adv = compute_standard_grpo_advantages(dummy_outcomes, T)

    print(f"Computed advantages in {args.mode} mode: shape {adv.shape}")
    print(f"Mean advantage: {adv.mean():.4f}, Std: {adv.std():.4f}")