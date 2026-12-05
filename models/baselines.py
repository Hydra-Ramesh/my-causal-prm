import os
import re
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from models.causal_prm import CausalPRM, format_prm_prompt
from models.train_causal_prm import CausalPRMDataset, compute_ece, find_best_threshold, _build_optimizer


def train_mc_outcome_prm(
    train_records: List[Dict],
    val_records: List[Dict],
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 4,
    batch_size: int = 2,
    lr: float = 1e-4,
    max_length: int = 320,
    is_mock: bool = False,
) -> Tuple[CausalPRM, Dict[str, float], np.ndarray]:
    """Math-Shepherd / Monte-Carlo Outcome PRM trained on task completion rate labels."""
    device = torch.device("cuda" if torch.cuda.is_available() and not is_mock else "cpu")
    use_4bit = not is_mock and torch.cuda.is_available()

    mc_train = []
    for r in train_records:
        mc_val = float(r.get("mc_return", r.get("terminal_outcome", 0.0)))
        mc_train.append({**r, "causal_score": mc_val, "is_pivotal": 0})
    mc_val_ds_recs = [{**r, "causal_score": float(r.get("causal_score", 0.0))} for r in val_records]

    model = CausalPRM(base_model_name=model_name, is_mock=is_mock, load_in_4bit=use_4bit)
    if not use_4bit:
        model = model.to(device)

    tr_loader = DataLoader(CausalPRMDataset(mc_train, model.tokenizer, is_mock, max_length), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(CausalPRMDataset(mc_val_ds_recs, model.tokenizer, is_mock, max_length), batch_size=batch_size, shuffle=False)
    opt = _build_optimizer(model, lr)

    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbl = batch["labels"].to(device).view(-1)
            preds = model(ids, attention_mask=mask)["scores"].view(-1)
            loss = F.huber_loss(preds, lbl, delta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()

    preds, targets = _eval_scores(model, va_loader, device)
    return model, _summarize_metrics(preds, targets), preds


def train_step_dpo_baseline(
    train_records: List[Dict],
    val_records: List[Dict],
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 4,
    lr: float = 1e-4,
    max_length: int = 320,
    beta: float = 2.0,
    is_mock: bool = False,
) -> Tuple[CausalPRM, Dict[str, float], np.ndarray]:
    """Pairwise Step-DPO / PRIME-style preference baseline contrasting passing vs failing trajectories."""
    device = torch.device("cuda" if torch.cuda.is_available() and not is_mock else "cpu")
    use_4bit = not is_mock and torch.cuda.is_available()

    model = CausalPRM(base_model_name=model_name, is_mock=is_mock, load_in_4bit=use_4bit)
    if not use_4bit:
        model = model.to(device)

    pos_recs = [r for r in train_records if r.get("terminal_outcome", 0) == 1]
    neg_recs = [r for r in train_records if r.get("terminal_outcome", 0) == 0]
    if not pos_recs:
        pos_recs = train_records[: max(1, len(train_records) // 2)]
    if not neg_recs:
        neg_recs = train_records[max(1, len(train_records) // 2) :]

    pos_ds = CausalPRMDataset(pos_recs, model.tokenizer, is_mock, max_length)
    neg_ds = CausalPRMDataset(neg_recs, model.tokenizer, is_mock, max_length)
    opt = _build_optimizer(model, lr)

    n_pairs = min(len(pos_ds), len(neg_ds))
    for _ in range(epochs):
        model.train()
        for idx in range(n_pairs):
            p_item = pos_ds[idx]
            n_item = neg_ds[idx % len(neg_ds)]
            p_score = model(p_item["input_ids"].unsqueeze(0).to(device), attention_mask=p_item["attention_mask"].unsqueeze(0).to(device))["scores"].view(-1)
            n_score = model(n_item["input_ids"].unsqueeze(0).to(device), attention_mask=n_item["attention_mask"].unsqueeze(0).to(device))["scores"].view(-1)
            loss = -F.logsigmoid(beta * (p_score - n_score)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    va_loader = DataLoader(CausalPRMDataset(val_records, model.tokenizer, is_mock, max_length), batch_size=2, shuffle=False)
    preds, targets = _eval_scores(model, va_loader, device)
    return model, _summarize_metrics(preds, targets), preds


class ZeroShotLLMCritic:
    """Untrained zero-shot LLM verifier prompting a pretrained LM for a causal score in [0, 1]."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit: bool = True, is_mock: bool = False):
        self.is_mock = is_mock
        self.model = None
        self.tokenizer = None
        if not is_mock:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if load_in_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto", trust_remote_code=True, use_kernels=False)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, trust_remote_code=True, use_kernels=False)
            self.model.eval()

    def predict_score(self, state_history: str, candidate_action: str) -> float:
        if self.is_mock or self.model is None:
            return 0.7 if ("EDIT" in candidate_action or "fix" in candidate_action) else 0.3

        prompt = (
            format_prm_prompt(state_history, candidate_action)
            + " Output ONLY a single decimal number between 0.0 and 1.0."
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        dev = next(self.model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        txt = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"([01](?:\.\d+)?)", txt)
        return float(np.clip(float(m.group(1)), 0.0, 1.0)) if m else 0.5

    def evaluate_records(self, val_records: List[Dict]) -> Tuple[Dict[str, float], np.ndarray]:
        preds = np.array([self.predict_score(r["state_history"], r["candidate_action"]) for r in val_records], dtype=np.float64)
        targets = np.array([float(r["causal_score"]) for r in val_records], dtype=np.float64)
        return _summarize_metrics(preds, targets), preds


def _eval_scores(model: CausalPRM, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbl = batch["labels"].view(-1).cpu().numpy()
            p = model(ids, attention_mask=mask)["scores"].view(-1).cpu().numpy()
            all_p.extend(p.tolist())
            all_t.extend(lbl.tolist())
    return np.array(all_p), np.array(all_t)


def _summarize_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    ece, _, _ = compute_ece(preds, targets)
    yb = (np.abs(targets) > 0.05).astype(int)
    auc = roc_auc_score(yb, preds) if len(np.unique(yb)) >= 2 else 0.50
    tau, f1 = find_best_threshold(preds, targets)
    return {"ece": round(ece, 4), "auc": round(float(auc), 4), "f1": round(f1, 4), "tau": tau}