import os
import sys
import gc
import json
import math
import argparse
from typing import Dict, List
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.train_causal_prm import run_training_pipeline, _load_jsonl
from models.baselines import train_mc_outcome_prm, train_step_dpo_baseline, ZeroShotLLMCritic


def _free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes paired bootstrap 95% CI on ROC-AUC difference (A - B)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, preds_a[idx]) - roc_auc_score(yt, preds_b[idx]))
    if not diffs:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_one_sided": 1.0}
    arr = np.array(diffs)
    return {
        "mean_diff": round(float(arr.mean()), 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "p_one_sided": round(float(np.mean(arr <= 0.0)), 4),
    }


def mcnemar_test(y_true: np.ndarray, bin_a: np.ndarray, bin_b: np.ndarray) -> Dict[str, float]:
    """Exact binomial McNemar test comparing correctness of binary classifiers A vs B."""
    correct_a = (bin_a == y_true)
    correct_b = (bin_b == y_true)
    n01 = int(np.sum(~correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    k = n01 + n10
    if k == 0:
        return {"n10_a_wins": 0, "n01_b_wins": 0, "p_value": 1.0}
    tail = sum(math.comb(k, i) for i in range(0, min(n01, n10) + 1)) * (0.5 ** k)
    p_val = min(1.0, 2.0 * tail)
    return {"n10_a_wins": n10, "n01_b_wins": n01, "p_value": round(float(p_val), 4)}


def run_multiseed_and_baselines(
    data_path: str = "data/real_train.jsonl",
    val_data_path: str = "data/real_val_unseen.jsonl",
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    seeds: List[int] = (42, 123, 999),
    epochs: int = 6,
    pos_weight: float = 10.0,
    is_mock: bool = False,
    out_path: str = "results/p2_multiseed_summary.json",
) -> Dict:
    train_recs = _load_jsonl(data_path)
    val_recs = _load_jsonl(val_data_path)

    causal_metrics = []
    agent_aucs, agent_eces = [], []
    last_causal_preds, last_agent_preds, y_bin = None, None, None

    for s in seeds:
        m = run_training_pipeline(
            data_path=data_path,
            val_data_path=val_data_path,
            epochs=epochs,
            batch_size=2,
            grad_accum=1,
            lr=1.2e-4,
            max_length=320,
            base_model_name=model_name,
            is_mock=is_mock,
            save_dir=None,
            train_baseline=True,
            pos_weight=pos_weight,
            seed=s,
        )
        ev = m._eval_summary
        causal_metrics.append({"seed": s, "auc": ev["auc"], "ece": ev["ece"], "f1": ev["f1"], "tau": ev["tau"]})
        y_bin = (np.abs(ev["targets"]) > 0.05).astype(int)
        last_causal_preds = ev["preds"]
        last_agent_preds = ev["corr_preds"]

        from sklearn.metrics import roc_auc_score
        from models.train_causal_prm import compute_ece
        a_ece, _, _ = compute_ece(ev["corr_preds"], ev["targets"])
        a_auc = roc_auc_score(y_bin, ev["corr_preds"]) if len(np.unique(y_bin)) >= 2 else 0.50
        agent_aucs.append(float(a_auc))
        agent_eces.append(float(a_ece))
        del m
        _free_vram()

    # P2.1 Literature Baselines (released after each run so 4 GB VRAM never OOMs)
    mc_model, mc_m, mc_preds = train_mc_outcome_prm(train_recs, val_recs, model_name=model_name, epochs=epochs, is_mock=is_mock)
    del mc_model
    _free_vram()

    dpo_model, dpo_m, dpo_preds = train_step_dpo_baseline(train_recs, val_recs, model_name=model_name, epochs=epochs, is_mock=is_mock)
    del dpo_model
    _free_vram()

    zs = ZeroShotLLMCritic(model_name=model_name, is_mock=is_mock)
    zs_m, zs_preds = zs.evaluate_records(val_recs)
    del zs
    _free_vram()

    aucs = [c["auc"] for c in causal_metrics]
    eces = [c["ece"] for c in causal_metrics]
    f1s = [c["f1"] for c in causal_metrics]

    summary = {
        "seeds": list(seeds),
        "causal_prm": {
            "auc_mean": round(float(np.mean(aucs)), 4), "auc_std": round(float(np.std(aucs)), 4),
            "ece_mean": round(float(np.mean(eces)), 4), "ece_std": round(float(np.std(eces)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
            "per_seed": causal_metrics,
        },
        "baselines": {
            "agent_prm": {
                "auc_mean": round(float(np.mean(agent_aucs)), 4), "auc_std": round(float(np.std(agent_aucs)), 4),
                "ece_mean": round(float(np.mean(agent_eces)), 4), "ece_std": round(float(np.std(agent_eces)), 4),
            },
            "mc_outcome_prm": mc_m,
            "step_dpo_baseline": dpo_m,
            "zero_shot_llm_critic": zs_m,
        },
        "significance_vs_agent_prm": {
            "bootstrap_auc_diff": paired_bootstrap_auc_diff(y_bin, last_causal_preds, last_agent_preds),
            "mcnemar": mcnemar_test(
                y_bin,
                (np.abs(last_causal_preds) > causal_metrics[-1]["tau"]).astype(int),
                (np.abs(last_agent_preds) > 0.50).astype(int),
            ),
        },
        "significance_vs_step_dpo": {
            "bootstrap_auc_diff": paired_bootstrap_auc_diff(y_bin, last_causal_preds, dpo_preds),
        },
        "significance_vs_zero_shot": {
            "bootstrap_auc_diff": paired_bootstrap_auc_diff(y_bin, last_causal_preds, zs_preds),
        },
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Priority 2 Multi-Seed & Baselines Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/real_train.jsonl")
    parser.add_argument("--val_data_path", type=str, default="data/real_val_unseen.jsonl")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 999])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--pos_weight", type=float, default=10.0)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    run_multiseed_and_baselines(
        data_path=args.data_path,
        val_data_path=args.val_data_path,
        model_name=args.model_name,
        seeds=args.seeds,
        epochs=args.epochs,
        pos_weight=args.pos_weight,
        is_mock=args.mock,
    )