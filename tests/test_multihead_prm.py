import tempfile
import torch
from models.causal_prm import CausalPRM


def test_multihead_causal_prm_forward_and_roundtrip():
    model = CausalPRM(is_mock=True, vocab_size=128, mock_hidden_size=32)
    ids = torch.randint(0, 128, (2, 8))
    mask = torch.ones_like(ids)
    labels = torch.tensor([1.0, 0.0])
    red = torch.tensor([0.0, 1.0])
    brk = torch.tensor([1.0, 0.0])

    out = model(ids, attention_mask=mask, labels=labels, redundancy_labels=red, break_labels=brk)
    assert "loss" in out and torch.isfinite(out["loss"])
    assert out["scores"].shape == (2, 1)
    assert out["redundancy_logits"].shape == (2, 1)
    assert out["break_logits"].shape == (2, 1)

    details = model.predict_details("Step 0: ls", "echo ok")
    assert -1.0 <= details["causal_score"] <= 1.0
    assert 0.0 <= details["is_redundant_prob"] <= 1.0
    assert 0.0 <= details["will_break_prob"] <= 1.0

    with tempfile.TemporaryDirectory() as tmp:
        model.save_checkpoint(tmp)
        reloaded = CausalPRM.from_checkpoint(tmp)
        d_orig = model.predict_details("Step 0: ls", "echo ok")
        d_load = reloaded.predict_details("Step 0: ls", "echo ok")
        assert abs(d_orig["causal_score"] - d_load["causal_score"]) < 1e-5
        assert abs(d_orig["is_redundant_prob"] - d_load["is_redundant_prob"]) < 1e-5
        assert abs(d_orig["will_break_prob"] - d_load["will_break_prob"]) < 1e-5