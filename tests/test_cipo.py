import torch
from rl.cipo_trainer import compute_cipo_advantages, compute_standard_grpo_advantages


def test_cipo_advantage_bloat_penalty():
    outcomes = torch.tensor([1.0, 1.0, 0.0, 0.0])
    causal_scores = torch.tensor([
        [1.0, 0.0, 0.5, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    adv = compute_cipo_advantages(outcomes, causal_scores, alpha=0.5, lam=0.25, eps_threshold=0.08)
    assert adv.shape == (4, 4)
    assert abs((adv[0, 0] - adv[0, 1]).item() - 0.75) < 1e-4
    std = compute_standard_grpo_advantages(outcomes, seq_len=4)
    assert torch.allclose(std[0, 0], std[0, 1])