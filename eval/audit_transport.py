import os
import sys
import json
import ast
import argparse
from typing import Dict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from data.build_real_dataset import populate_repo


def audit_dataset_transport(
    jsonl_path: str = "data/real_train.jsonl",
    sheet_path: str = "results/transport_human_audit_sheet.jsonl",
    repo_map: Dict[str, str] = None,
) -> Dict:
    """Tests counterfactual transport syntax validity, break rate, and exports human-audit sheet."""
    repo_map = repo_map or {
        "pallets/itsdangerous": "repos/itsdangerous",
        "pallets/click": "repos/click",
        "pytest-dev/iniconfig": "repos/iniconfig",
    }
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    edit_recs = [r for r in records if r.get("candidate_action", "").startswith("JSON_EDIT::")]
    valid_syntax = 0
    ast_rebased = 0
    dep_breaks = 0
    sheet_rows = []

    for rec in edit_recs:
        repo_dir = repo_map.get(rec.get("repo", ""))
        payload = json.loads(rec["candidate_action"][len("JSON_EDIT::"):])
        if not repo_dir or not os.path.isdir(repo_dir):
            continue
        with LocalGitSandbox() as sb:
            populate_repo(sb, repo_dir)
            sb.set_baseline()
            tr = StateTransporter(sb)
            obs, broke = tr.transport_file_edit(payload["path"], payload["old"], payload["new"])
            patched_src = sb.read_file(payload["path"]) or ""
            syntax_ok = True
            try:
                ast.parse(patched_src)
            except SyntaxError:
                syntax_ok = False
            if syntax_ok:
                valid_syntax += 1
            if "AST structural" in obs:
                ast_rebased += 1
            if broke:
                dep_breaks += 1

            sheet_rows.append({
                "task_id": rec["task_id"],
                "repo": rec["repo"],
                "step_idx": rec["step_idx"],
                "filepath": payload["path"],
                "transport_msg": obs,
                "syntax_ok": syntax_ok,
                "flagged_break": broke,
                "human_valid": None,
            })

    os.makedirs(os.path.dirname(sheet_path) or ".", exist_ok=True)
    with open(sheet_path, "w", encoding="utf-8") as f:
        for row in sheet_rows:
            f.write(json.dumps(row) + "\n")

    summary = {
        "total_json_edits_audited": len(sheet_rows),
        "syntax_valid_count": valid_syntax,
        "syntax_valid_rate": round(valid_syntax / max(1, len(sheet_rows)), 4),
        "ast_structural_rebased": ast_rebased,
        "flagged_breaks": dep_breaks,
        "sheet_path": sheet_path,
    }
    print(json.dumps(summary, indent=2))
    return summary


def score_human_audit_sheet(sheet_path: str = "results/transport_human_audit_sheet.jsonl") -> Dict[str, float]:
    with open(sheet_path, "r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    labeled = [r for r in rows if r.get("human_valid") is not None]
    if not labeled:
        return {"labeled_count": 0, "message": "Populate human_valid (true/false) fields first."}
    accepted = [r for r in labeled if not r.get("flagged_break")]
    tp = sum(1 for r in accepted if r["human_valid"] is True)
    fp = sum(1 for r in accepted if r["human_valid"] is False)
    fn = sum(1 for r in labeled if r.get("flagged_break") and r["human_valid"] is True)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"labeled_count": len(labeled), "transport_precision": round(prec, 4), "transport_recall": round(rec, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl_path", type=str, default="data/real_train.jsonl")
    parser.add_argument("--score_sheet", action="store_true")
    args = parser.parse_args()
    if args.score_sheet:
        print(json.dumps(score_human_audit_sheet(), indent=2))
    else:
        audit_dataset_transport(jsonl_path=args.jsonl_path)