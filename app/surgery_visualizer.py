import os
import sys
import json
import argparse
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import gradio as gr

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SAMPLE_PATH = os.path.join(RESULTS_DIR, "sample_trajectory.json")


def get_available_trajectories() -> List[str]:
    """Scans results/ for valid trajectory JSON files (filtering out non-trajectory summaries)."""
    trajectories = []
    if os.path.exists(RESULTS_DIR):
        for f in os.listdir(RESULTS_DIR):
            if f.endswith(".json") and f != "benchmark_summary.json":
                fpath = os.path.join(RESULTS_DIR, f)
                try:
                    with open(fpath, "r", encoding="utf-8") as jf:
                        obj = json.load(jf)
                        if isinstance(obj, dict) and "steps" in obj and len(obj["steps"]) > 0:
                            trajectories.append(f)
                except Exception:
                    pass
    if "sample_trajectory.json" in trajectories:
        trajectories.remove("sample_trajectory.json")
        trajectories.insert(0, "sample_trajectory.json")
    elif not trajectories:
        trajectories = ["sample_trajectory.json"]
    return trajectories


def load_trajectory_data(filename: Optional[str] = None) -> Dict[str, Any]:
    """Loads a trajectory JSON file from results/ with safe fallback."""
    if not filename or not isinstance(filename, str):
        filename = "sample_trajectory.json"

    filepath = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "steps" in data and len(data["steps"]) > 0:
                    return data
                print(f"[Warning] {filepath} is not a step trajectory. Falling back to sample.")
        except Exception as e:
            print(f"[Warning] Failed to load {filepath}: {e}, using sample fallback.")

    if os.path.exists(SAMPLE_PATH):
        with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)


    return {
        "task_id": "fallback_task",
        "horizon": 4,
        "terminal_reward": 1.0,
        "steps": [
            {
                "step_idx": 0,
                "action_cmd": "ls",
                "action_type": "distractor",
                "summary": "List directory",
                "agent_prm_score": 0.88,
                "causal_prm_score": 0.00,
                "icse": 0.0,
                "cii": 0.0,
                "counterfactual": {
                    "intervention": "do(A_0 = no-op)",
                    "rebase_status": "CLEAN_REBASE",
                    "dependency_break": False,
                    "tree_path": "Root [0..3] -> Leaf {0} (Pruned)",
                    "diff_snippet": "@@ No file changes @@"
                }
            }
        ]
    }


def generate_comparison_table(data: Dict[str, Any]) -> pd.DataFrame:
    """Creates a Pandas DataFrame comparing Correlational PRM vs Causal-PRM."""
    columns = ["Step (t)", "Category", "Summary", "AgentPRM (Corr)", "Causal-PRM", "Inflation (Δ)", "Status"]
    steps = data.get("steps", []) if isinstance(data, dict) else []
    rows = []
    for s in steps:
        t = s.get("step_idx", 0)
        action_type = s.get("action_type", "unknown")
        summary = s.get("summary", s.get("action_cmd", ""))
        agent_score = float(s.get("agent_prm_score", 0.0))
        causal_score = float(s.get("causal_prm_score", 0.0))
        delta = agent_score - causal_score
        
        # Highlight category
        status_tag = "Pivotal" if causal_score > 0.4 else ("Distractor" if causal_score == 0.0 else "Coupled")

        rows.append({
            "Step (t)": t,
            "Category": action_type,
            "Summary": summary[:40] + ("..." if len(summary) > 40 else ""),
            "AgentPRM (Corr)": round(agent_score, 3),
            "Causal-PRM": round(causal_score, 3),
            "Inflation (Δ)": round(delta, 3),
            "Status": status_tag
        })
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)


def inspect_step_details(filename: Optional[str], step_idx: int) -> Tuple[str, str, str, str, str]:
    """Returns detailed counterfactual surgery metrics for step t."""
    if not filename or not isinstance(filename, str):
        filename = "sample_trajectory.json"
    data = load_trajectory_data(filename)
    steps = data.get("steps", [])
    
    selected_step = None
    for s in steps:
        if s.get("step_idx") == step_idx:
            selected_step = s
            break
            
    if not selected_step and steps:
        selected_step = steps[0]

    if not selected_step:
        return "No step found", "", "", "", ""

    cmd = selected_step.get("action_cmd", "")
    action_type = selected_step.get("action_type", "")
    agent_score = selected_step.get("agent_prm_score", 0.0)
    causal_score = selected_step.get("causal_prm_score", 0.0)
    icse = selected_step.get("icse", 0.0)
    cii = selected_step.get("cii", 0.0)
    cf = selected_step.get("counterfactual", {})

    rebase_status = cf.get("rebase_status", "CLEAN_REBASE")
    dep_break = cf.get("dependency_break", False)
    break_reason = cf.get("break_reason", "None (Valid rebase across line offsets)")
    tree_path = cf.get("tree_path", "N/A")
    diff_snippet = cf.get("diff_snippet", "No diff available")

    overview_md = f"""### Step {selected_step.get('step_idx')}: `{cmd}`
- **Action Category:** `{action_type}`
- **Observational AgentPRM:** `{agent_score:.3f}` *(Notice spurious inflation on distractors!)*
- **Transport Causal-PRM:** `{causal_score:.3f}` (ICSE: `{icse:.2f}`, CII: `{cii:.2f}`)
- **Spurious Inflation Filtered:** `{agent_score - causal_score:+.3f}`
"""

    dep_status_md = f"""### State-Transport Rebasing Status: `{rebase_status}`
- **Dependency Break Flagged:** `{dep_break}`
- **Diagnostic Detail:** {break_reason}
"""

    tree_path_md = rf"""### Combinatorial Bisection Search Path $\mathcal{{O}}(k \log(T/k))$:
```text
{tree_path}
```
"""

    return overview_md, dep_status_md, tree_path_md, diff_snippet, f"Step {selected_step.get('step_idx')} ({action_type})"


def build_app() -> gr.Blocks:
    """Builds the Gradio user interface."""
    available_files = get_available_trajectories()
    default_file = available_files[0] if available_files else "sample_trajectory.json"
    initial_data = load_trajectory_data(default_file)
    initial_steps = [s.get("step_idx", 0) for s in initial_data.get("steps", [])]
    max_step = max(initial_steps) if initial_steps else 15

    custom_css = """
    .gradio-container { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    .table-container { max-height: 400px; overflow-y: auto; }
    """

    with gr.Blocks(title="Transport-Causal-PRM Visualizer") as demo:
        gr.Markdown("""# Transport-Causal-PRM: Counterfactual Trajectory Surgery
**Logarithmic Group-Testing Surgery & State-Transported Counterfactuals for Agent Credit Assignment**
*Compare Observational AgentPRM (Correlational) vs. Transport-Causal-PRM (do-Calculus), inspect counterfactual rebasing, and explore bisection paths.*
""")

        with gr.Row():
            file_dropdown = gr.Dropdown(
                choices=available_files,
                value=default_file,
                label="Select Recorded Trajectory",
                scale=2
            )
            refresh_btn = gr.Button("🔄 Refresh Files", scale=1)

        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### Step-by-Step Credit Assignment Comparison")
                comparison_df = gr.DataFrame(
                    value=generate_comparison_table(initial_data),
                    headers=["Step (t)", "Category", "Summary", "AgentPRM (Corr)", "Causal-PRM", "Inflation (Δ)", "Status"],
                    datatype=["number", "str", "str", "number", "number", "number", "str"],
                    interactive=False,
                    elem_classes=["table-container"]
                )

        gr.Markdown("---")
        gr.Markdown("## Interactive Counterfactual Step Inspector: `do(A_t = no-op)`")

        with gr.Row():
            step_slider = gr.Slider(
                minimum=0,
                maximum=max_step,
                value=2,
                step=1,
                label="Select Step Index (t) to Perform Counterfactual Surgery"
            )

        with gr.Row():
            with gr.Column(scale=1):
                step_overview = gr.Markdown()
                dep_status = gr.Markdown()
                bisection_tree = gr.Markdown()
            with gr.Column(scale=1):
                gr.Markdown("### State-Transporter Rebased Diff Snippet")
                diff_viewer = gr.Code(language=None, label="Git Diff Under do(A_t = no-op)")

        # Callbacks
        def on_file_change(filename):
            if not filename:
                filename = default_file
            data = load_trajectory_data(filename)
            df = generate_comparison_table(data)
            steps = [s.get("step_idx", 0) for s in data.get("steps", [])]
            max_s = max(steps) if (steps and max(steps) > 0) else 1
            # Default to step 2 or 0, bounded by max_s
            pick_s = min(2, max_s) if steps else 0
            ov, dep, tree, diff, _ = inspect_step_details(filename, pick_s)
            return df, gr.update(minimum=0, maximum=max_s, value=pick_s), ov, dep, tree, diff

        def on_step_change(filename, step):
            if not filename:
                filename = default_file
            ov, dep, tree, diff, _ = inspect_step_details(filename, int(step) if step is not None else 0)
            return ov, dep, tree, diff

        file_dropdown.change(
            on_file_change,
            inputs=[file_dropdown],
            outputs=[comparison_df, step_slider, step_overview, dep_status, bisection_tree, diff_viewer]
        )

        step_slider.change(
            on_step_change,
            inputs=[file_dropdown, step_slider],
            outputs=[step_overview, dep_status, bisection_tree, diff_viewer]
        )

        refresh_btn.click(
            lambda: gr.update(choices=get_available_trajectories()),
            outputs=[file_dropdown]
        )

        # Initialize step 2 details
        init_ov, init_dep, init_tree, init_diff, _ = inspect_step_details(default_file, 2)
        step_overview.value = init_ov
        dep_status.value = init_dep
        bisection_tree.value = init_tree
        diff_viewer.value = init_diff

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch Trajectory Surgery Visualizer")
    parser.add_argument("--port", type=int, default=7860, help="Web server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--test_mode", action="store_true", help="Verify build and components without launching server")
    args = parser.parse_args()

    demo = build_app()
    if args.test_mode:
        print("[Visualizer] Test mode enabled: app built and components verified successfully.")
        return 0

    print(f"[Visualizer] Launching Transport-Causal-PRM Surgery UI on http://localhost:{args.port} ...")
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
