"""
Conference-Grade Interactive Counterfactual Trajectory Surgery Visualizer.
Supports recorded JSON trajectories, real JSONL datasets (itsdangerous/click/iniconfig),
Priority 2 benchmarks/ablations/plots, and on-demand multi-head Causal-PRM scoring.
"""

import os
import sys
import gc
import html
import json
import math
import inspect
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import gradio as gr

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "checkpoints")
SAMPLE_PATH = os.path.join(RESULTS_DIR, "sample_trajectory.json")

sys.path.insert(0, ROOT_DIR)

# Lazy singleton for Tab 3 live PRM inference (keeps 4 GB VRAM free until requested)
_LIVE_MODEL: Dict[str, Any] = {"prm": None, "ckpt": None}


CUSTOM_CSS = """
:root {
  --bg-page: #0b1120;
  --bg-card: #111827;
  --bg-elev: #1e293b;
  --border-subtle: #334155;
  --text-main: #f8fafc;
  --text-muted: #94a3b8;
  --emerald: #10b981;
  --cyan: #38bdf8;
  --amber: #f59e0b;
  --rose: #f43f5e;
  --indigo: #818cf8;
}

.gradio-container {
  background: radial-gradient(circle at top right, #172554 0%, #0b1120 45%, #090d16 100%) !important;
  color: var(--text-main) !important;
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  max-width: 1420px !important;
}

.hero-banner {
  background: linear-gradient(135deg, rgba(30, 41, 59, 0.95) 0%, rgba(15, 23, 42, 0.98) 55%, rgba(6, 78, 59, 0.65) 100%);
  border: 1px solid rgba(56, 189, 248, 0.28);
  border-radius: 16px;
  padding: 22px 26px;
  margin-bottom: 14px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}

.hero-title {
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin: 0 0 6px 0;
  background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 55%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-sub {
  color: #cbd5e1;
  font-size: 0.94rem;
  margin: 0 0 12px 0;
}

.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.badge-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid rgba(148, 163, 184, 0.25);
  background: rgba(15, 23, 42, 0.75);
  color: #e2e8f0;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin: 10px 0 14px 0;
}

.kpi-card {
  background: linear-gradient(180deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 12px 15px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}

.kpi-label {
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94a3b8;
  margin-bottom: 4px;
}

.kpi-val {
  font-size: 1.25rem;
  font-weight: 700;
  color: #f8fafc;
}

.ribbon-wrap {
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 12px 14px;
  margin-bottom: 12px;
}

.ribbon-title {
  font-size: 0.82rem;
  font-weight: 600;
  color: #cbd5e1;
  margin-bottom: 8px;
}

.ribbon-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.step-chip {
  padding: 5px 10px;
  border-radius: 8px;
  font-size: 0.77rem;
  font-weight: 600;
  border: 1px solid transparent;
  line-height: 1.2;
}

.chip-pivotal { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.65); color: #6ee7b7; }
.chip-coupled { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.65); color: #fcd34d; }
.chip-harmful { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.65); color: #fda4af; }
.chip-neutral { background: rgba(100, 116, 139, 0.16); border-color: rgba(148, 163, 184, 0.3); color: #cbd5e1; }
.chip-active  { box-shadow: 0 0 0 2px #38bdf8, 0 0 12px rgba(56, 189, 248, 0.45); transform: translateY(-1px); }

.detail-card {
  background: rgba(15, 23, 42, 0.92);
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 15px 17px;
  margin-bottom: 12px;
}

.diff-box {
  background: #090d16;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 12px 14px;
  font-family: "JetBrains Mono", "Fira Code", Consolas, monospace;
  font-size: 0.80rem;
  line-height: 1.48;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}

.diff-del { background: rgba(244, 63, 94, 0.16); color: #fda4af; display: block; padding: 1px 6px; border-left: 3px solid #f43f5e; }
.diff-add { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; display: block; padding: 1px 6px; border-left: 3px solid #10b981; }
.diff-hdr { color: #38bdf8; font-weight: 700; display: block; margin-bottom: 4px; }

.table-container { max-height: 390px; overflow-y: auto; }
"""


def _classify_step(causal_score: float) -> Tuple[str, str, str]:
    """Returns (label, chip_css_class, hex_color)."""
    if causal_score >= 0.40:
        return "Pivotal", "chip-pivotal", "#10b981"
    if causal_score > 0.05:
        return "Coupled / Partial", "chip-coupled", "#f59e0b"
    if causal_score < -0.05:
        return "Harmful / Break", "chip-harmful", "#f43f5e"
    return "Distractor (0)", "chip-neutral", "#64748b"


def _format_action_display(action: str) -> Tuple[str, str, str]:
    """Parses JSON_EDIT vs shell command into (category, short_summary, diff_text)."""
    if isinstance(action, str) and action.startswith("JSON_EDIT::"):
        try:
            payload = json.loads(action[len("JSON_EDIT::"):])
            path = payload.get("path", "<unknown>")
            old_txt = payload.get("old", "")
            new_txt = payload.get("new", "")
            lines = [f"FILE: {path}"]
            for ln in old_txt.splitlines():
                lines.append(f"- {ln}")
            for ln in new_txt.splitlines():
                lines.append(f"+ {ln}")
            if not old_txt and not new_txt:
                lines.append("@@ empty edit @@")
            return "code_edit", f"EDIT {path}", "\n".join(lines)
        except Exception:
            pass
    cmd = str(action or "")
    cat = "test_run" if any(k in cmd for k in ("pytest", "unittest", "test")) else "shell"
    return cat, cmd, f"$ {cmd}"


def _diff_to_html(diff_text: str) -> str:
    rendered = []
    for line in diff_text.splitlines():
        esc = html.escape(line)
        if line.startswith("FILE:") or line.startswith("@@"):
            rendered.append(f"<span class='diff-hdr'>{esc}</span>")
        elif line.startswith("- "):
            rendered.append(f"<span class='diff-del'>{esc}</span>")
        elif line.startswith("+ "):
            rendered.append(f"<span class='diff-add'>{esc}</span>")
        else:
            rendered.append(f"<span style='color:#cbd5e1;'>{esc}</span>")
    return "<div class='diff-box'>" + "\n".join(rendered) + "</div>"


def get_available_sources() -> List[str]:
    """Discovers recorded trajectory JSONs in results/ AND task trajectories in data/*.jsonl."""
    sources: List[str] = []

    if os.path.isdir(DATA_DIR):
        for fname in ("real_val_unseen.jsonl", "real_train.jsonl", "organic_rollouts.jsonl", "causal_prm_dataset.jsonl"):
            fpath = os.path.join(DATA_DIR, fname)
            if not os.path.isfile(fpath):
                continue
            seen_tasks: List[str] = []
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        tid = rec.get("task_id")
                        if tid and tid not in seen_tasks:
                            seen_tasks.append(tid)
                for tid in seen_tasks:
                    sources.append(f"[Dataset:{fname}] {tid}")
            except Exception:
                pass

    if os.path.isdir(RESULTS_DIR):
        for f in sorted(os.listdir(RESULTS_DIR)):
            if f.endswith(".json") and not f.startswith("p2_") and not f.startswith("p3_") and f != "benchmark_summary.json":
                fpath = os.path.join(RESULTS_DIR, f)
                try:
                    with open(fpath, "r", encoding="utf-8") as jf:
                        obj = json.load(jf)
                    if isinstance(obj, dict) and obj.get("steps"):
                        sources.append(f"[Trace:{f}] {obj.get('task_id', f)}")
                except Exception:
                    pass

    if not sources:
        sources = ["[Built-in] fallback_demo"]
    return sources


def get_available_trajectories() -> List[str]:
    """Backward-compatible alias."""
    return get_available_sources()


def load_trajectory_data(source_label: Optional[str] = None) -> Dict[str, Any]:
    """Loads either a JSONL task group or a recorded results/*.json trajectory."""
    if not source_label:
        sources = get_available_sources()
        source_label = sources[0]

    if source_label.startswith("[Dataset:"):
        bracket_end = source_label.find("]")
        fname = source_label[len("[Dataset:"):bracket_end]
        task_id = source_label[bracket_end + 2:].strip()
        fpath = os.path.join(DATA_DIR, fname)
        if os.path.isfile(fpath):
            rows = []
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("task_id") == task_id:
                        rows.append(rec)
            rows.sort(key=lambda r: int(r.get("step_idx", 0)))
            if rows:
                steps = []
                for r in rows:
                    action = r.get("candidate_action", "")
                    cat, summary, diff_txt = _format_action_display(action)
                    c_score = float(r.get("causal_score", 0.0))
                    corr = float(r.get("correlational_score", r.get("terminal_outcome", 0.0)))
                    is_red = r.get("is_redundant_edit", 1.0 if abs(c_score) <= 0.05 else 0.0)
                    will_brk = r.get("will_break_downstream", 1.0 if c_score < -0.05 else 0.0)
                    steps.append({
                        "step_idx": int(r.get("step_idx", len(steps))),
                        "action_cmd": action,
                        "action_type": cat,
                        "summary": summary,
                        "agent_prm_score": corr,
                        "causal_prm_score": c_score,
                        "icse": c_score,
                        "cii": 0.0,
                        "redundancy_flag": bool(is_red > 0.5),
                        "break_flag": bool(will_brk > 0.5),
                        "state_history": r.get("state_history", ""),
                        "counterfactual": {
                            "intervention": f"do(A_{r.get('step_idx', 0)} = no-op)",
                            "rebase_status": "DEPENDENCY_BREAK" if c_score < -0.05 else "CLEAN_REBASE",
                            "dependency_break": bool(c_score < -0.05),
                            "break_reason": (
                                "Counterfactual removal caused regression/break."
                                if c_score < -0.05
                                else "AST/Line transport valid in isolated counterfactual sandbox."
                            ),
                            "tree_path": f"GroupTestingBisection(T={len(rows)}) -> step {r.get('step_idx', 0)} (score={c_score:+.3f})",
                            "diff_snippet": diff_txt,
                        },
                    })
                return {
                    "task_id": task_id,
                    "repo": rows[0].get("repo", "unknown"),
                    "horizon": len(steps),
                    "terminal_reward": float(rows[0].get("terminal_outcome", 0.0)),
                    "source": fname,
                    "steps": steps,
                }

    if source_label.startswith("[Trace:"):
        bracket_end = source_label.find("]")
        fname = source_label[len("[Trace:"):bracket_end]
        fpath = os.path.join(RESULTS_DIR, fname)
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            data.setdefault("repo", "recorded-trace")
            data.setdefault("source", fname)
            return data

    direct_path = os.path.join(RESULTS_DIR, source_label)
    if os.path.isfile(direct_path):
        with open(direct_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("steps"):
            return data

    if os.path.isfile(SAMPLE_PATH):
        with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    return {
        "task_id": "demo_iniconfig",
        "repo": "pytest-dev/iniconfig",
        "horizon": 4,
        "terminal_reward": 1.0,
        "source": "built-in",
        "steps": [
            {
                "step_idx": 0,
                "action_cmd": "ls -la",
                "action_type": "shell",
                "summary": "Inspect repo layout",
                "agent_prm_score": 0.85,
                "causal_prm_score": 0.0,
                "icse": 0.0,
                "cii": 0.0,
                "counterfactual": {
                    "intervention": "do(A_0 = no-op)",
                    "rebase_status": "CLEAN_REBASE",
                    "dependency_break": False,
                    "break_reason": "Read-only exploration pruned by bisection.",
                    "tree_path": "Root [0..3] -> Left [0..1] (Pruned)",
                    "diff_snippet": "$ ls -la",
                },
            },
            {
                "step_idx": 1,
                "action_cmd": 'JSON_EDIT::{"path":"src/iniconfig/_parse.py","old":"data = data.removeprefix(\\"\\\\x00\\")","new":"data = data.removeprefix(UTF8_BOM)"}',
                "action_type": "code_edit",
                "summary": "EDIT src/iniconfig/_parse.py",
                "agent_prm_score": 0.91,
                "causal_prm_score": 1.0,
                "icse": 1.0,
                "cii": 0.0,
                "counterfactual": {
                    "intervention": "do(A_1 = no-op)",
                    "rebase_status": "CLEAN_REBASE",
                    "dependency_break": False,
                    "break_reason": "Removing edit flips suite from PASS -> FAIL.",
                    "tree_path": "Root [0..3] -> Left [0..1] -> Leaf {1} (PIVOTAL)",
                    "diff_snippet": 'FILE: src/iniconfig/_parse.py\n- data = data.removeprefix("\\x00")\n+ data = data.removeprefix(UTF8_BOM)',
                },
            },
        ],
    }


def render_task_kpis_and_ribbon(data: Dict[str, Any], active_step: int) -> Tuple[str, str]:
    steps = data.get("steps", [])
    horizon = len(steps)
    pivotal_cnt = sum(1 for s in steps if abs(float(s.get("causal_prm_score", 0.0))) > 0.05)
    k = max(1, pivotal_cnt)
    theo_bound = min(horizon, int(math.ceil(2 * k * math.log2(max(2, horizon / k)) + k * k)))
    savings_pct = max(0.0, (1.0 - (theo_bound / max(1, horizon))) * 100.0) if horizon > 2 else 0.0
    term = float(data.get("terminal_reward", 0.0))
    term_html = (
        "<span style='color:#34d399;'>PASS (1.0)</span>"
        if term > 0.5
        else "<span style='color:#fb7185;'>FAIL (0.0)</span>"
    )

    kpis_html = f"""
    <div class='kpi-grid'>
      <div class='kpi-card'>
        <div class='kpi-label'>Repository</div>
        <div class='kpi-val' style='color:#38bdf8;font-size:1.05rem;'>{html.escape(str(data.get('repo', 'N/A')))}</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-label'>Trajectory Horizon (T)</div>
        <div class='kpi-val'>{horizon} steps</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-label'>Pivotal Steps (k)</div>
        <div class='kpi-val' style='color:#10b981;'>{pivotal_cnt} / {horizon}</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-label'>Terminal Outcome</div>
        <div class='kpi-val'>{term_html}</div>
      </div>
      <div class='kpi-card'>
        <div class='kpi-label'>Theorem 1 Budget</div>
        <div class='kpi-val' style='color:#a78bfa;'>&le; {theo_bound} replays <span style='font-size:0.78rem;color:#94a3b8;'>(-{savings_pct:.0f}%)</span></div>
      </div>
    </div>
    """

    chips = []
    for s in steps:
        idx = int(s.get("step_idx", 0))
        c_val = float(s.get("causal_prm_score", 0.0))
        _, cls, _ = _classify_step(c_val)
        active_cls = " chip-active" if idx == active_step else ""
        chips.append(
            f"<span class='step-chip {cls}{active_cls}'>t={idx} &middot; {c_val:+.2f}</span>"
        )

    ribbon_html = (
        "<div class='ribbon-wrap'>"
        "<div class='ribbon-title'>Trajectory Causal Signature Ribbon &nbsp; "
        "<span style='color:#6ee7b7;'>&#9632; Pivotal</span> &nbsp; "
        "<span style='color:#fcd34d;'>&#9632; Coupled</span> &nbsp; "
        "<span style='color:#fda4af;'>&#9632; Harmful</span> &nbsp; "
        "<span style='color:#94a3b8;'>&#9632; Distractor</span>"
        "</div>"
        f"<div class='ribbon-strip'>{''.join(chips)}</div>"
        "</div>"
    )
    return kpis_html, ribbon_html


def generate_comparison_table(data: Dict[str, Any]) -> pd.DataFrame:
    columns = ["Step (t)", "Category", "Action Summary", "AgentPRM (Corr)", "Causal-PRM", "Inflation (Δ)", "Status"]
    rows = []
    for s in data.get("steps", []):
        t = int(s.get("step_idx", 0))
        action_type = str(s.get("action_type", "shell"))
        summary = str(s.get("summary", s.get("action_cmd", "")))
        agent_score = float(s.get("agent_prm_score", 0.0))
        causal_score = float(s.get("causal_prm_score", 0.0))
        delta = agent_score - causal_score
        status_tag, _, _ = _classify_step(causal_score)
        rows.append({
            "Step (t)": t,
            "Category": action_type,
            "Action Summary": summary[:52] + ("..." if len(summary) > 52 else ""),
            "AgentPRM (Corr)": round(agent_score, 3),
            "Causal-PRM": round(causal_score, 3),
            "Inflation (Δ)": round(delta, 3),
            "Status": status_tag,
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def build_trajectory_chart(data: Dict[str, Any], active_step: int) -> Figure:
    steps = data.get("steps", [])
    fig = Figure(figsize=(7.5, 3.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#111827")

    if not steps:
        ax.text(0.5, 0.5, "No step data", color="#94a3b8", ha="center", va="center")
        return fig

    xs = np.array([int(s.get("step_idx", i)) for i, s in enumerate(steps)])
    obs = np.array([float(s.get("agent_prm_score", 0.0)) for s in steps])
    cau = np.array([float(s.get("causal_prm_score", 0.0)) for s in steps])

    w = 0.36
    ax.bar(xs - w / 2, obs, width=w, color="#fb7185", alpha=0.55, label="Observational / Outcome Signal")
    colors = [_classify_step(v)[2] for v in cau]
    ax.bar(xs + w / 2, cau, width=w, color=colors, edgecolor="#f8fafc", linewidth=0.6, label="Transport Causal-PRM (φ_t)")

    if active_step in xs:
        ax.axvline(active_step, color="#38bdf8", linestyle="--", linewidth=1.4, alpha=0.85)

    ax.axhline(0.0, color="#475569", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"t={int(x)}" for x in xs], color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8)
    ax.set_ylabel("Assigned Credit", color="#e2e8f0", fontsize=9, fontweight="bold")
    ax.set_title(f"Step Credit Isolation: {data.get('task_id', '')}", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(min(-0.35, float(min(cau.min(), obs.min())) - 0.1), max(1.15, float(max(cau.max(), obs.max())) + 0.15))
    ax.grid(axis="y", linestyle=":", color="#334155", alpha=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    fig.tight_layout()
    return fig


def inspect_step_details(source_label: Optional[str], step_idx: int) -> Tuple[str, str, str, str, str, str]:
    data = load_trajectory_data(source_label)
    steps = data.get("steps", [])
    selected = next((s for s in steps if int(s.get("step_idx", -1)) == int(step_idx)), steps[0] if steps else None)

    kpis_html, ribbon_html = render_task_kpis_and_ribbon(data, int(step_idx))

    if not selected:
        return kpis_html, ribbon_html, "<div class='detail-card'>No steps available.</div>", "", "", ""

    t = int(selected.get("step_idx", 0))
    cmd = str(selected.get("action_cmd", ""))
    action_type = str(selected.get("action_type", ""))
    agent_score = float(selected.get("agent_prm_score", 0.0))
    causal_score = float(selected.get("causal_prm_score", 0.0))
    icse = float(selected.get("icse", causal_score))
    cii = float(selected.get("cii", 0.0))
    cf = selected.get("counterfactual", {})
    status_label, cls, accent = _classify_step(causal_score)

    rebase_status = str(cf.get("rebase_status", "CLEAN_REBASE"))
    dep_break = bool(cf.get("dependency_break", False))
    break_reason = str(cf.get("break_reason", "Valid counterfactual transport."))
    tree_path = str(cf.get("tree_path", "N/A"))
    diff_snippet = str(cf.get("diff_snippet", cmd))
    state_hist = str(selected.get("state_history", ""))

    overview_html = f"""
    <div class='detail-card' style='border-left:4px solid {accent};'>
      <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>
        <span style='font-size:1.05rem;font-weight:700;color:#f8fafc;'>Step t={t} &middot; {html.escape(action_type)}</span>
        <span class='step-chip {cls}'>{html.escape(status_label)}</span>
      </div>
      <div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:10px;'>
        <div style='background:#0b1120;padding:8px;border-radius:8px;'>
          <div style='font-size:0.72rem;color:#94a3b8;'>TRANSPORT CAUSAL</div>
          <div style='font-size:1.15rem;font-weight:700;color:{accent};'>{causal_score:+.3f}</div>
        </div>
        <div style='background:#0b1120;padding:8px;border-radius:8px;'>
          <div style='font-size:0.72rem;color:#94a3b8;'>OBSERVATIONAL PRM</div>
          <div style='font-size:1.15rem;font-weight:700;color:#fb7185;'>{agent_score:+.3f}</div>
        </div>
        <div style='background:#0b1120;padding:8px;border-radius:8px;'>
          <div style='font-size:0.72rem;color:#94a3b8;'>ICSE / CII</div>
          <div style='font-size:1.0rem;font-weight:700;color:#38bdf8;'>{icse:+.2f} / {cii:+.2f}</div>
        </div>
      </div>
      <div style='font-size:0.84rem;color:#cbd5e1;'>
        <b>State Transport:</b> <code style='color:#38bdf8;'>{html.escape(rebase_status)}</code> &nbsp;|&nbsp;
        <b>Dependency Break:</b> <code style='color:{"#fb7185" if dep_break else "#34d399"};'>{dep_break}</code><br/>
        <b>Diagnostic:</b> {html.escape(break_reason)}<br/>
        <b>Bisection Trace:</b> <code style='color:#c4b5fd;'>{html.escape(tree_path)}</code>
      </div>
    </div>
    """

    history_html = (
        f"<div class='detail-card'><div class='kpi-label'>Markov Observation Window</div>"
        f"<div style='font-family:monospace;font-size:0.80rem;color:#cbd5e1;white-space:pre-wrap;'>{html.escape(state_hist or '(Not stored in trace)')}</div></div>"
    )
    diff_html = _diff_to_html(diff_snippet)
    return kpis_html, ribbon_html, overview_html, history_html, diff_html, diff_snippet


def load_p2_benchmark_html() -> Tuple[str, Optional[str], Optional[str]]:
    """Reads real Priority 2/3 JSON summaries and plots from results/."""
    sections = []

    ms_path = os.path.join(RESULTS_DIR, "p2_multiseed_summary.json")
    if os.path.isfile(ms_path):
        with open(ms_path, "r", encoding="utf-8") as f:
            ms = json.load(f)
        cp = ms.get("causal_prm", {})
        bl = ms.get("baselines", {})
        sig_ag = ms.get("significance_vs_agent_prm", {})
        sig_dpo = ms.get("significance_vs_step_dpo", {})
        sig_zs = ms.get("significance_vs_zero_shot", {})
        ag = bl.get("agent_prm", {})
        mc = bl.get("mc_outcome_prm", {})
        dpo = bl.get("step_dpo_baseline", {})
        zs = bl.get("zero_shot_llm_critic", {})

        sections.append(f"""
        <div class='detail-card' style='border-left:4px solid #10b981;'>
          <div style='font-size:1.08rem;font-weight:700;color:#6ee7b7;margin-bottom:8px;'>
            Multi-Seed Unseen-Repo Evaluation (Seeds: {html.escape(str(ms.get('seeds', [])))})
          </div>
          <div class='kpi-grid'>
            <div class='kpi-card'><div class='kpi-label'>Causal-PRM ROC-AUC</div><div class='kpi-val' style='color:#10b981;'>{cp.get('auc_mean', 0):.4f} &plusmn; {cp.get('auc_std', 0):.4f}</div></div>
            <div class='kpi-card'><div class='kpi-label'>Causal-PRM ECE (&darr;)</div><div class='kpi-val' style='color:#38bdf8;'>{cp.get('ece_mean', 0):.4f} &plusmn; {cp.get('ece_std', 0):.4f}</div></div>
            <div class='kpi-card'><div class='kpi-label'>Causal-PRM Best F1</div><div class='kpi-val' style='color:#a78bfa;'>{cp.get('f1_mean', 0):.4f} &plusmn; {cp.get('f1_std', 0):.4f}</div></div>
            <div class='kpi-card'><div class='kpi-label'>McNemar vs AgentPRM</div><div class='kpi-val' style='color:#fcd34d;'>{sig_ag.get('mcnemar', {}).get('n10_a_wins', 0)}&ndash;{sig_ag.get('mcnemar', {}).get('n01_b_wins', 0)} (p={sig_ag.get('mcnemar', {}).get('p_value', 1.0)})</div></div>
          </div>
          <table style='width:100%;border-collapse:collapse;font-size:0.86rem;color:#e2e8f0;'>
            <thead><tr style='border-bottom:1px solid #334155;color:#94a3b8;text-align:left;'>
              <th style='padding:6px;'>Model</th><th>ROC-AUC</th><th>ECE (&darr;)</th><th>F1</th><th>Bootstrap AUC Diff (95% CI, p)</th>
            </tr></thead>
            <tbody>
              <tr style='border-bottom:1px solid #1e293b;background:rgba(16,185,129,0.08);font-weight:700;'>
                <td style='padding:6px;color:#6ee7b7;'>Causal-PRM (Ours)</td>
                <td>{cp.get('auc_mean', 0):.4f} &plusmn; {cp.get('auc_std', 0):.4f}</td>
                <td>{cp.get('ece_mean', 0):.4f} &plusmn; {cp.get('ece_std', 0):.4f}</td>
                <td>{cp.get('f1_mean', 0):.4f}</td>
                <td>Reference</td>
              </tr>
              <tr style='border-bottom:1px solid #1e293b;'>
                <td style='padding:6px;'>Step-DPO Baseline</td><td>{dpo.get('auc', 0):.4f}</td><td>{dpo.get('ece', 0):.4f}</td><td>{dpo.get('f1', 0):.4f}</td>
                <td>+{sig_dpo.get('bootstrap_auc_diff', {}).get('mean_diff', 0):.4f} ([{sig_dpo.get('bootstrap_auc_diff', {}).get('ci_low', 0):.3f}, {sig_dpo.get('bootstrap_auc_diff', {}).get('ci_high', 0):.3f}], p={sig_dpo.get('bootstrap_auc_diff', {}).get('p_one_sided', 1):.3f})</td>
              </tr>
              <tr style='border-bottom:1px solid #1e293b;'>
                <td style='padding:6px;'>AgentPRM (3 seeds)</td><td>{ag.get('auc_mean', 0):.4f} &plusmn; {ag.get('auc_std', 0):.4f}</td><td>{ag.get('ece_mean', 0):.4f}</td><td>&mdash;</td>
                <td>+{sig_ag.get('bootstrap_auc_diff', {}).get('mean_diff', 0):.4f} ([{sig_ag.get('bootstrap_auc_diff', {}).get('ci_low', 0):.3f}, {sig_ag.get('bootstrap_auc_diff', {}).get('ci_high', 0):.3f}], p={sig_ag.get('bootstrap_auc_diff', {}).get('p_one_sided', 1):.3f})</td>
              </tr>
              <tr style='border-bottom:1px solid #1e293b;'>
                <td style='padding:6px;'>Zero-Shot LLM Critic</td><td>{zs.get('auc', 0):.4f}</td><td>{zs.get('ece', 0):.4f}</td><td>{zs.get('f1', 0):.4f}</td>
                <td>+{sig_zs.get('bootstrap_auc_diff', {}).get('mean_diff', 0):.4f} ([{sig_zs.get('bootstrap_auc_diff', {}).get('ci_low', 0):.3f}, {sig_zs.get('bootstrap_auc_diff', {}).get('ci_high', 0):.3f}], p={sig_zs.get('bootstrap_auc_diff', {}).get('p_one_sided', 1):.3f})</td>
              </tr>
              <tr>
                <td style='padding:6px;'>MC Outcome-PRM</td><td>{mc.get('auc', 0):.4f}</td><td>{mc.get('ece', 0):.4f}</td><td>{mc.get('f1', 0):.4f}</td><td>&mdash;</td>
              </tr>
            </tbody>
          </table>
        </div>
        """)
    else:
        sections.append("<div class='detail-card'>Run <code>python -m eval.multiseed_eval</code> to populate multi-seed benchmark stats.</div>")

    for fname, title, color in (
        ("real_scaling_summary.json", "Real Unseen-Repo Theorem 1 Scaling (results/real_scaling_summary.json)", "#a78bfa"),
        ("p2_ablations.json", "Component Ablations (results/p2_ablations.json)", "#38bdf8"),
        ("p3_theory_boundary.json", "Priority 3 Failure-Boundary Verification (results/p3_theory_boundary.json)", "#f59e0b"),
    ):
        fpath = os.path.join(RESULTS_DIR, fname)
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                obj = json.load(f)
            sections.append(f"""
            <div class='detail-card' style='border-left:4px solid {color};'>
              <div style='font-size:1.02rem;font-weight:700;color:{color};margin-bottom:8px;'>{html.escape(title)}</div>
              <pre style='background:#090d16;padding:12px;border-radius:8px;color:#cbd5e1;font-size:0.80rem;overflow-x:auto;'>{html.escape(json.dumps(obj, indent=2))}</pre>
            </div>
            """)

    scaling_png = os.path.join(RESULTS_DIR, "real_theorem1_scaling.png")
    cal_png = os.path.join(RESULTS_DIR, "prm_calibration.png")
    return (
        "\n".join(sections),
        scaling_png if os.path.isfile(scaling_png) else None,
        cal_png if os.path.isfile(cal_png) else None,
    )


def score_live_step(state_history: str, candidate_action: str, ckpt_dir: str) -> str:
    try:
        import torch
        from models.causal_prm import CausalPRM
    except Exception as e:
        return f"<div class='detail-card'>Inference dependencies unavailable: {html.escape(str(e))}</div>"

    if not os.path.isdir(ckpt_dir):
        return f"<div class='detail-card'>Checkpoint directory not found: <code>{html.escape(ckpt_dir)}</code></div>"

    if _LIVE_MODEL["prm"] is None or _LIVE_MODEL["ckpt"] != ckpt_dir:
        unload_live_model()
        _LIVE_MODEL["prm"] = CausalPRM.from_checkpoint(ckpt_dir, load_in_4bit=torch.cuda.is_available())
        _LIVE_MODEL["ckpt"] = ckpt_dir

    det = _LIVE_MODEL["prm"].predict_details(state_history, candidate_action)
    score = float(det["causal_score"])
    tau = float(getattr(_LIVE_MODEL["prm"], "decision_threshold", 0.35))
    label, cls, accent = _classify_step(score)
    return f"""
    <div class='detail-card' style='border-left:4px solid {accent};'>
      <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>
        <span style='font-weight:700;color:#f8fafc;'>Live Multi-Head Causal-PRM Output</span>
        <span class='step-chip {cls}'>{html.escape(label)}</span>
      </div>
      <div class='kpi-grid'>
        <div class='kpi-card'><div class='kpi-label'>Causal Score</div><div class='kpi-val' style='color:{accent};'>{score:+.4f}</div></div>
        <div class='kpi-card'><div class='kpi-label'>Redundancy Prob</div><div class='kpi-val' style='color:#f59e0b;'>{det.get('is_redundant_prob', 0.0):.3f}</div></div>
        <div class='kpi-card'><div class='kpi-label'>Break Risk Prob</div><div class='kpi-val' style='color:#f43f5e;'>{det.get('will_break_prob', 0.0):.3f}</div></div>
        <div class='kpi-card'><div class='kpi-label'>Decision Threshold (&tau;)</div><div class='kpi-val' style='color:#38bdf8;'>{tau:.2f}</div></div>
      </div>
    </div>
    """


def unload_live_model() -> str:
    if _LIVE_MODEL["prm"] is not None:
        del _LIVE_MODEL["prm"]
        _LIVE_MODEL["prm"] = None
        _LIVE_MODEL["ckpt"] = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return "<div class='detail-card' style='color:#6ee7b7;'>Unloaded Causal-PRM checkpoint and freed VRAM.</div>"
    return "<div class='detail-card' style='color:#94a3b8;'>No checkpoint currently loaded in memory.</div>"


def build_app(return_launch_extra: bool = False):
    sources = get_available_sources()
    default_src = sources[0]
    init_data = load_trajectory_data(default_src)
    init_steps = [int(s.get("step_idx", 0)) for s in init_data.get("steps", [])]
    max_step = max(init_steps) if (init_steps and max(init_steps) > 0) else 1
    pivs = [int(s.get("step_idx", 0)) for s in init_data.get("steps", []) if abs(float(s.get("causal_prm_score", 0.0))) > 0.05]
    init_pick = pivs[0] if pivs else (min(1, max_step) if init_steps else 0)
    init_fig = build_trajectory_chart(init_data, init_pick)
    init_kpis, init_rib, init_ov, init_hist, init_d_html, init_d_txt = inspect_step_details(default_src, init_pick)
    p2_html, p2_img1, p2_img2 = load_p2_benchmark_html()

    try:
        theme_obj = gr.themes.Soft(
            primary_hue="emerald",
            secondary_hue="cyan",
            neutral_hue="slate",
        )
    except Exception:
        theme_obj = gr.themes.Default()

    blocks_kwargs: Dict[str, Any] = {"title": "Transport-Causal-PRM Visualizer"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme_obj
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(f"<style>{CUSTOM_CSS}</style>")
        gr.HTML("""
        <div class='hero-banner'>
          <div class='hero-title'>Transport-Causal-PRM &middot; Counterfactual Trajectory Surgery</div>
          <div class='hero-sub'>
            Logarithmic Group-Testing Bisection, AST + Cross-File Dependency-DAG Rebasing, and Calibrated Multi-Head Credit Assignment
          </div>
          <div class='badge-row'>
            <span class='badge-pill' style='border-color:rgba(16,185,129,0.5);color:#6ee7b7;'>O(k log(T/k) + k&sup2;) Replays</span>
            <span class='badge-pill' style='border-color:rgba(56,189,248,0.5);color:#7dd3fc;'>AST + Import DAG Guard</span>
            <span class='badge-pill' style='border-color:rgba(245,158,11,0.5);color:#fcd34d;'>Coalition Shapley k&ge;3</span>
            <span class='badge-pill' style='border-color:rgba(167,139,250,0.5);color:#ddd6fe;'>Parallel git worktree</span>
          </div>
        </div>
        """)

        with gr.Tabs():
            with gr.Tab("1. Trajectory Surgery Inspector"):
                with gr.Row():
                    source_dd = gr.Dropdown(
                        choices=sources,
                        value=default_src,
                        label="Select Trajectory (Real JSONL Tasks or Recorded Traces)",
                        scale=4,
                    )
                    refresh_btn = gr.Button("Refresh Sources", scale=1)

                kpis_box = gr.HTML(value=init_kpis)
                ribbon_box = gr.HTML(value=init_rib)

                with gr.Row():
                    with gr.Column(scale=6):
                        credit_plot = gr.Plot(value=init_fig, label="Observational Baseline vs. Transport Causal-PRM")
                    with gr.Column(scale=7):
                        comparison_df = gr.DataFrame(
                            value=generate_comparison_table(init_data),
                            interactive=False,
                            elem_classes=["table-container"],
                        )

                step_slider = gr.Slider(
                    minimum=0,
                    maximum=max_step,
                    value=init_pick,
                    step=1,
                    label="Inspect Step Index (t) Under Counterfactual do(A_t = no-op)",
                )

                with gr.Row():
                    with gr.Column(scale=5):
                        step_overview_html = gr.HTML(value=init_ov)
                        step_history_html = gr.HTML(value=init_hist)
                    with gr.Column(scale=6):
                        gr.Markdown("### Counterfactual Action & AST Diff Preview")
                        diff_html = gr.HTML(value=init_d_html)
                        diff_raw = gr.Code(value=init_d_txt, language=None, label="Raw Action / Diff", lines=6)

            with gr.Tab("2. Benchmarks, Ablations & Calibration"):
                refresh_p2_btn = gr.Button("Reload Results from results/")
                p2_summary_html = gr.HTML(value=p2_html)
                with gr.Row():
                    scaling_img = gr.Image(value=p2_img1, label="Theorem 1 Replay Scaling & Long-Horizon PRM F1", type="filepath")
                    cal_img = gr.Image(value=p2_img2, label="Unseen-Repo Calibration & ROC Discrimination", type="filepath")

            with gr.Tab("3. Live Causal-PRM Scorer (On-Demand)"):
                gr.Markdown("Score any trajectory state + candidate edit/command using your saved 4-bit QLoRA checkpoint (lazy-loaded on click).")
                with gr.Row():
                    ckpt_input = gr.Textbox(
                        value=os.path.join(CHECKPOINTS_DIR, "causal_prm"),
                        label="Checkpoint Directory",
                        scale=3,
                    )
                    score_btn = gr.Button("Score Step", variant="primary", scale=1)
                    unload_btn = gr.Button("Unload Model (Free VRAM)", scale=1)
                live_hist = gr.Textbox(
                    lines=4,
                    label="State History (Markov Observation Window)",
                    value="Initial repo failing pytest\nRecent[-1]: cat src/iniconfig/_parse.py",
                )
                live_action = gr.Textbox(
                    lines=3,
                    label="Candidate Action (JSON_EDIT::... or bash command)",
                    value='JSON_EDIT::{"path":"src/iniconfig/_parse.py","old":"data = data.removeprefix(\\"\\\\x00\\")","new":"data = data.removeprefix(UTF8_BOM)"}',
                )
                live_out_html = gr.HTML()

        def _update_step_view(src: str, step: float):
            s_int = int(step) if step is not None else 0
            data = load_trajectory_data(src)
            fig = build_trajectory_chart(data, s_int)
            kpis, rib, ov, hist, d_html, d_txt = inspect_step_details(src, s_int)
            return fig, kpis, rib, ov, hist, d_html, d_txt

        def _on_source_change(src: str):
            data = load_trajectory_data(src)
            df = generate_comparison_table(data)
            steps = [int(s.get("step_idx", 0)) for s in data.get("steps", [])]
            mx = max(steps) if (steps and max(steps) > 0) else 1
            pivs = [int(s.get("step_idx", 0)) for s in data.get("steps", []) if abs(float(s.get("causal_prm_score", 0.0))) > 0.05]
            pick = pivs[0] if pivs else (min(1, mx) if steps else 0)
            fig, kpis, rib, ov, hist, d_html, d_txt = _update_step_view(src, pick)
            return df, gr.update(minimum=0, maximum=mx, value=pick), fig, kpis, rib, ov, hist, d_html, d_txt

        source_dd.change(
            _on_source_change,
            inputs=[source_dd],
            outputs=[comparison_df, step_slider, credit_plot, kpis_box, ribbon_box, step_overview_html, step_history_html, diff_html, diff_raw],
        )
        step_slider.change(
            _update_step_view,
            inputs=[source_dd, step_slider],
            outputs=[credit_plot, kpis_box, ribbon_box, step_overview_html, step_history_html, diff_html, diff_raw],
        )
        refresh_btn.click(lambda: gr.update(choices=get_available_sources()), outputs=[source_dd])
        refresh_p2_btn.click(load_p2_benchmark_html, outputs=[p2_summary_html, scaling_img, cal_img])
        score_btn.click(score_live_step, inputs=[live_hist, live_action, ckpt_input], outputs=[live_out_html])
        unload_btn.click(unload_live_model, outputs=[live_out_html])

    if not return_launch_extra:
        return demo

    launch_extra: Dict[str, Any] = {}
    launch_params = inspect.signature(demo.launch).parameters
    if "theme" in launch_params and "theme" not in blocks_params:
        launch_extra["theme"] = theme_obj
    if "css" in launch_params and "css" not in blocks_params:
        launch_extra["css"] = CUSTOM_CSS
    return demo, launch_extra


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Trajectory Surgery Visualizer")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 in Docker)")
    parser.add_argument("--port", type=int, default=7860, help="Web server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--test_mode", action="store_true", help="Verify app build without launching server")
    args = parser.parse_args()

    demo, launch_extra = build_app(return_launch_extra=True)
    if args.test_mode:
        print("[Visualizer] Test mode passed: UI built cleanly.")
        return 0

    print(f"[Visualizer] Launching on http://{args.host}:{args.port} ...")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, **launch_extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
