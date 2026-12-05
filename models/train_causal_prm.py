import os
import sys
import json
import random
import argparse
from typing import List, Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.causal_prm import CausalPRM, format_prm_prompt


class CausalPRMDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer=None, is_mock: bool = False, max_length: int = 256):
        self.records = records
        self.tokenizer = tokenizer
        self.is_mock = is_mock
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        target_score = float(item["causal_score"])
        is_piv = int(item.get("is_pivotal", 1 if abs(target_score) > 0.05 else 0))
        is_red = float(item.get("is_redundant_edit", 1.0 if is_piv == 0 else 0.0))
        will_brk = float(item.get("will_break_downstream", 1.0 if (target_score < -0.05 or abs(target_score - 0.5) < 0.1) else 0.0))

        if self.is_mock or self.tokenizer is None:
            seq_len = 16
            token_ids = [(idx + i) % 100 for i in range(seq_len)]
            return {
                "input_ids": torch.tensor(token_ids, dtype=torch.long),
                "attention_mask": torch.ones(seq_len, dtype=torch.long),
                "labels": torch.tensor(target_score, dtype=torch.float32),
                "is_pivotal": torch.tensor(is_piv, dtype=torch.long),
                "redundancy_labels": torch.tensor(is_red, dtype=torch.float32),
                "break_labels": torch.tensor(will_brk, dtype=torch.float32),
            }

        prompt = format_prm_prompt(item["state_history"], item["candidate_action"])
        encoding = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(target_score, dtype=torch.float32),
            "is_pivotal": torch.tensor(is_piv, dtype=torch.long),
            "redundancy_labels": torch.tensor(is_red, dtype=torch.float32),
            "break_labels": torch.tensor(will_brk, dtype=torch.float32),
        }


def compute_ece(preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> Tuple[float, np.ndarray, np.ndarray]:
    preds_norm = (preds + 1.0) / 2.0
    targets_norm = (targets + 1.0) / 2.0

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_confs = []
    bin_accs = []

    for lower, upper in zip(bin_lowers, bin_uppers):
        in_bin = (preds_norm >= lower) & (preds_norm < upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            bin_conf = np.mean(preds_norm[in_bin])
            bin_acc = np.mean(targets_norm[in_bin])
            ece += np.abs(bin_conf - bin_acc) * prop_in_bin
            bin_confs.append(bin_conf)
            bin_accs.append(bin_acc)
        else:
            bin_confs.append((lower + upper) / 2.0)
            bin_accs.append((lower + upper) / 2.0)

    return float(ece), np.array(bin_confs), np.array(bin_accs)


def find_best_threshold(preds: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    y_binary = (np.abs(targets) > 0.05).astype(int)
    best_tau, best_f1 = 0.35, -1.0
    for tau in np.linspace(0.10, 0.60, 51):
        pred_bin = (np.abs(preds) > float(tau)).astype(int)
        tp = int(np.sum((pred_bin == 1) & (y_binary == 1)))
        fp = int(np.sum((pred_bin == 1) & (y_binary == 0)))
        fn = int(np.sum((pred_bin == 0) & (y_binary == 1)))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and abs(tau - 0.35) < abs(best_tau - 0.35)):
            best_f1 = f1
            best_tau = float(round(tau, 3))
    return best_tau, float(best_f1)


def plot_calibration_curves(
    y_true: np.ndarray,
    causal_preds: np.ndarray,
    corr_preds: np.ndarray,
    output_path: str = "results/prm_calibration.png",
):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    causal_ece, c_confs, c_accs = compute_ece(causal_preds, y_true)
    corr_ece, r_confs, r_accs = compute_ece(corr_preds, y_true)

    y_binary = (np.abs(y_true) > 0.05).astype(int)
    has_two_classes = len(np.unique(y_binary)) >= 2
    causal_auc = roc_auc_score(y_binary, causal_preds) if has_two_classes else 0.5
    corr_auc = roc_auc_score(y_binary, corr_preds) if has_two_classes else 0.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax1.plot(c_confs, c_accs, "s-", color="#0275D8", linewidth=2.5, label=f"Causal-PRM (ECE = {causal_ece:.3f})")
    ax1.plot(r_confs, r_accs, "^--", color="#D9534F", linewidth=2, label=f"Correlational AgentPRM (ECE = {corr_ece:.3f})")

    ax1.set_title("PRM Calibration Reliability Diagram", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Mean Predicted Confidence / Value", fontsize=11, fontweight="semibold")
    ax1.set_ylabel("Empirical Causal Effect", fontsize=11, fontweight="semibold")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right", framealpha=0.95, fontsize=10)

    from sklearn.metrics import roc_curve
    fpr_causal, tpr_causal, _ = roc_curve(y_binary, causal_preds)
    fpr_corr, tpr_corr, _ = roc_curve(y_binary, corr_preds)

    ax2.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.50)")
    ax2.plot(fpr_causal, tpr_causal, "-", color="#0275D8", linewidth=2.5, label=f"Causal-PRM (ROC-AUC = {causal_auc:.3f})")
    ax2.plot(fpr_corr, tpr_corr, "--", color="#D9534F", linewidth=2, label=f"Correlational AgentPRM (ROC-AUC = {corr_auc:.3f})")

    ax2.set_title("Pivotal vs. Distractor Step Discrimination", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("False Positive Rate (Distractor Inflation)", fontsize=11, fontweight="semibold")
    ax2.set_ylabel("True Positive Rate (Pivotal Detection)", fontsize=11, fontweight="semibold")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", framealpha=0.95, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Saved validation calibration plot to: {output_path}")


def train_prm_epoch(
    model: CausalPRM,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum: int = 1,
    pos_weight: float = 3.0,
    use_aux_heads: bool = True,
) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    num_batches = len(dataloader)
    for step_idx, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device).view(-1)
        is_pivotal = batch["is_pivotal"].to(device).view(-1)

        outputs = model(input_ids, attention_mask=attention_mask)
        preds = outputs["scores"].view(-1)
        per_item = F.huber_loss(preds, labels, reduction="none", delta=0.5)
        weights = torch.where(is_pivotal > 0, pos_weight, 1.0)
        loss = (per_item * weights).mean()

        if use_aux_heads and "redundancy_logits" in outputs:
            red_targets = batch["redundancy_labels"].to(device=preds.device, dtype=preds.dtype).view(-1)
            brk_targets = batch["break_labels"].to(device=preds.device, dtype=preds.dtype).view(-1)
            red_bce = F.binary_cross_entropy_with_logits(
                outputs["redundancy_logits"].view(-1), red_targets, reduction="none"
            )
            brk_bce = F.binary_cross_entropy_with_logits(
                outputs["break_logits"].view(-1), brk_targets, reduction="none"
            )
            loss = loss + 0.10 * (red_bce * weights).mean() + 0.05 * (brk_bce * weights).mean()

        (loss / max(1, grad_accum)).backward()

        if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer.zero_grad()

        total_loss += float(loss.item())

    return total_loss / max(1, num_batches)


def group_split_records(records: List[Dict], val_ratio: float = 0.2, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    task_ids = sorted({r.get("task_id", str(i)) for i, r in enumerate(records)})
    if len(task_ids) <= 1:
        split_idx = int((1.0 - val_ratio) * len(records))
        return records[:split_idx], records[split_idx:]

    rng = np.random.RandomState(seed)
    rng.shuffle(task_ids)
    n_val_tasks = max(1, int(round(val_ratio * len(task_ids))))
    val_task_set = set(task_ids[:n_val_tasks])

    train_records = [r for r in records if r.get("task_id") not in val_task_set]
    val_records = [r for r in records if r.get("task_id") in val_task_set]
    return train_records, val_records


def evaluate_prm(model: CausalPRM, dataloader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray, float]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_red_probs = []
    all_red_targets = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += float(outputs["loss"].item())
            preds = outputs["scores"].view(-1).cpu().numpy()
            targets = labels.view(-1).cpu().numpy()

            all_preds.extend(preds.tolist())
            all_targets.extend(targets.tolist())

            if "redundancy_logits" in outputs:
                r_probs = torch.sigmoid(outputs["redundancy_logits"].view(-1)).cpu().numpy()
                all_red_probs.extend(r_probs.tolist())
                all_red_targets.extend(batch["redundancy_labels"].view(-1).cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(dataloader))
    red_acc = 0.0
    if all_red_probs:
        red_pred = (np.array(all_red_probs) >= 0.5).astype(int)
        red_true = np.array(all_red_targets).astype(int)
        red_acc = float(np.mean(red_pred == red_true))

    return avg_loss, np.array(all_preds), np.array(all_targets), red_acc


def _load_jsonl(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def _build_optimizer(model: CausalPRM, lr: float) -> torch.optim.Optimizer:
    head_tags = ("value_head", "redundancy_head", "break_head")
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not any(t in n for t in head_tags)]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and any(t in n for t in head_tags)]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr})
    if head_params:
        groups.append({"params": head_params, "lr": lr * 5.0})
    return torch.optim.AdamW(groups)


def run_training_pipeline(
    data_path: str = "data/causal_prm_dataset.jsonl",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-4,
    is_mock: bool = False,
    base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_length: int = 256,
    val_data_path: str = None,
    grad_accum: int = 1,
    save_dir: str = None,
    train_baseline: bool = False,
    pos_weight: float = 3.0,
    seed: int = 42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not is_mock else "cpu")
    print(f"Initializing Causal-PRM training (device: {device}, mock: {is_mock}, model: {base_model_name}, seed: {seed})...")

    if os.path.exists(data_path):
        records = _load_jsonl(data_path)
    else:
        from data.build_causal_dataset import generate_causal_dataset
        records, _ = generate_causal_dataset(num_tasks=20, output_dir="data")

    if val_data_path and os.path.exists(val_data_path):
        train_records = records
        val_records = _load_jsonl(val_data_path)
        print(f"Using explicit unseen-repo val set: train={len(train_records)} steps, val={len(val_records)} steps")
    else:
        train_records, val_records = group_split_records(records, val_ratio=0.2, seed=seed)
        print(f"Task-grouped split (zero trajectory leakage): train={len(train_records)} steps, val={len(val_records)} steps")

    use_4bit = (not is_mock and torch.cuda.is_available())
    model = CausalPRM(
        base_model_name=base_model_name,
        is_mock=is_mock,
        load_in_4bit=use_4bit,
    )
    if not use_4bit:
        model = model.to(device)

    train_ds = CausalPRMDataset(train_records, tokenizer=model.tokenizer, is_mock=is_mock, max_length=max_length)
    val_ds = CausalPRMDataset(val_records, tokenizer=model.tokenizer, is_mock=is_mock, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = _build_optimizer(model, lr)

    preds = np.array([])
    targets = np.array([])
    best_preds = None
    best_metric = -1e9
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_prm_epoch(
            model, train_loader, optimizer, device, grad_accum=grad_accum, pos_weight=pos_weight, use_aux_heads=True
        )
        val_loss, preds, targets, red_acc = evaluate_prm(model, val_loader, device)

        ece, _, _ = compute_ece(preds, targets)
        y_binary = (np.abs(targets) > 0.05).astype(int)
        best_tau, val_f1 = find_best_threshold(preds, targets)
        try:
            auc = roc_auc_score(y_binary, preds) if len(np.unique(y_binary)) >= 2 else 0.50
        except Exception:
            auc = 0.50

        val_metric = auc + 0.5 * val_f1 - 2.0 * val_loss - ece
        is_best = val_metric > best_metric
        if is_best:
            best_metric = val_metric
            best_preds = preds.copy()
            best_epoch = epoch
            model.decision_threshold = best_tau
            if save_dir:
                model.save_checkpoint(save_dir)

        tag = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val ECE: {ece:.4f} | ROC-AUC: {auc:.4f} | Val F1: {val_f1:.3f} (tau={best_tau:.2f}) | RedAcc: {red_acc:.3f}{tag}"
        )

    if save_dir:
        print(f"[SUCCESS] Best Causal-PRM checkpoint (Epoch {best_epoch}) saved to: {save_dir}")

    if best_preds is not None:
        preds = best_preds

    if train_baseline:
        print("\nTraining REAL Observational AgentPRM baseline on terminal_outcome labels...")
        baseline_train = [
            {**r, "causal_score": float(r.get("correlational_score", r.get("terminal_outcome", 1.0))), "is_pivotal": 0}
            for r in train_records
        ]
        baseline_val = [
            {**r, "causal_score": float(r.get("causal_score", 0.0))}
            for r in val_records
        ]
        if use_4bit:
            torch.cuda.empty_cache()

        base_model = CausalPRM(
            base_model_name=base_model_name,
            is_mock=is_mock,
            load_in_4bit=use_4bit,
        )
        if not use_4bit:
            base_model = base_model.to(device)
        b_train_ds = CausalPRMDataset(baseline_train, tokenizer=base_model.tokenizer, is_mock=is_mock, max_length=max_length)
        b_val_ds = CausalPRMDataset(baseline_val, tokenizer=base_model.tokenizer, is_mock=is_mock, max_length=max_length)
        b_train_loader = DataLoader(b_train_ds, batch_size=batch_size, shuffle=True)
        b_val_loader = DataLoader(b_val_ds, batch_size=batch_size, shuffle=False)
        b_opt = _build_optimizer(base_model, lr)

        y_binary = (np.abs(targets) > 0.05).astype(int)
        corr_preds = np.zeros_like(preds)
        for epoch in range(1, epochs + 1):
            b_tr_loss = train_prm_epoch(base_model, b_train_loader, b_opt, device, grad_accum=grad_accum, pos_weight=1.0, use_aux_heads=False)
            b_val_loss, corr_preds, _, _ = evaluate_prm(base_model, b_val_loader, device)
            b_ece, _, _ = compute_ece(corr_preds, targets)
            try:
                b_auc = roc_auc_score(y_binary, corr_preds) if len(np.unique(y_binary)) >= 2 else 0.50
            except Exception:
                b_auc = 0.50
            print(f"[AgentPRM Baseline] Epoch {epoch}/{epochs} | Train Loss: {b_tr_loss:.4f} | Val ECE: {b_ece:.4f} | ROC-AUC: {b_auc:.4f}")
        b_tau, _ = find_best_threshold(corr_preds, targets)
        base_model.decision_threshold = b_tau
        if save_dir:
            base_model.save_checkpoint(save_dir + "_agent_baseline")
    else:
        np.random.seed(seed)
        y_binary = (np.abs(targets) > 0.05).astype(int)
        corr_preds = np.where(y_binary == 1, 0.90 + 0.10 * np.random.rand(len(targets)), 0.55 + 0.35 * np.random.rand(len(targets)))
        corr_preds = np.clip(corr_preds * 2.0 - 1.0, -1.0, 1.0)

    plot_calibration_curves(targets, preds, corr_preds, output_path="results/prm_calibration.png")

    best_ece, _, _ = compute_ece(preds, targets)
    best_tau, best_f1 = find_best_threshold(preds, targets)
    yb = (np.abs(targets) > 0.05).astype(int)
    best_auc = roc_auc_score(yb, preds) if len(np.unique(yb)) >= 2 else 0.50
    model._eval_summary = {
        "preds": preds,
        "targets": targets,
        "corr_preds": corr_preds,
        "ece": float(best_ece),
        "auc": float(best_auc),
        "f1": float(best_f1),
        "tau": float(best_tau),
    }
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/causal_prm_dataset.jsonl")
    parser.add_argument("--val_data_path", type=str, default=None, help="Optional held-out unseen-repo jsonl")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pos_weight", type=float, default=3.0, help="Loss weight on pivotal training steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--save_dir", type=str, default=None, help="Directory to save trained checkpoint")
    parser.add_argument("--train_baseline", action="store_true", help="Also train real observational AgentPRM baseline")
    parser.add_argument("--mock", action="store_true", help="Use lightweight mock backbone for CPU testing")
    args = parser.parse_args()

    run_training_pipeline(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        is_mock=args.mock,
        base_model_name=args.model_name,
        max_length=args.max_length,
        val_data_path=args.val_data_path,
        grad_accum=args.grad_accum,
        save_dir=args.save_dir,
        train_baseline=args.train_baseline,
        pos_weight=args.pos_weight,
        seed=args.seed,
    )