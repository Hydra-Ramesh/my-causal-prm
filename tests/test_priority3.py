import os
from eval.verify_theory_boundary import (
    verify_monotonic_regime,
    verify_epistatic_shapley_regime,
    verify_non_monotonic_masking_boundary,
)
from app.surgery_visualizer import (
    get_available_sources,
    load_trajectory_data,
    generate_comparison_table,
    inspect_step_details,
    build_app,
)


def test_p3_theorem1_and_failure_boundaries():
    r1 = verify_monotonic_regime(T=16)
    assert r1["within_bound"] is True
    assert r1["credit_sum"] == 1.0
    assert r1["pivotal_steps"] == [3, 11]

    r2 = verify_epistatic_shapley_regime()
    assert r2["shapley_efficiency_error"] < 0.02
    assert r2["node_credits"] == [0.3333, 0.3333, 0.3333]

    r3 = verify_non_monotonic_masking_boundary()
    assert r3["regression_0_to_1_to_0"]["break_detected"] is True
    assert r3["within_block_cancellation_A1_violation"]["pruned_due_to_zero_net_delta"] is True


def test_p3_conference_visualizer_and_repo_hygiene():
    sources = get_available_sources()
    assert len(sources) >= 1
    data = load_trajectory_data(sources[0])
    assert "steps" in data and len(data["steps"]) >= 1

    df = generate_comparison_table(data)
    assert "Causal-PRM" in df.columns
    assert "AgentPRM (Corr)" in df.columns

    kpis, rib, ov, hist, d_html, d_txt = inspect_step_details(sources[0], 0)
    assert "kpi-grid" in kpis and "step-chip" in rib and len(ov) > 0

    demo = build_app()
    assert demo is not None

    # Double-blind artifact hygiene: ensure no personal Windows user paths in Python source modules
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("env", "causal", "models", "rl", "search", "eval", "app", "agents"):
        sub_dir = os.path.join(root, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fname in os.listdir(sub_dir):
            if fname.endswith(".py"):
                with open(os.path.join(sub_dir, fname), "r", encoding="utf-8") as f:
                    src = f.read()
                assert "C:\\Users\\" not in src, f"Hardcoded local path in {sub}/{fname}"
                assert "c:/users/" not in src.lower(), f"Hardcoded local path in {sub}/{fname}"
