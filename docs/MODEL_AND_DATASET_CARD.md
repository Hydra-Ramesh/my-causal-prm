# Model & Dataset Card: Transport-Causal-PRM

## Dataset Summary (`data/real_train.jsonl`, `data/real_val_unseen.jsonl`)
- **Train Split (`real_train.jsonl`):** `90` counterfactual step records across `pallets/itsdangerous` and `pallets/click` (cue-free bug-fix & failure trajectories attributed with `GroupTestingCausalSurgeon`).
- **Unseen-Repository Validation Split (`real_val_unseen.jsonl`):** `34` counterfactual step records on completely held-out `pytest-dev/iniconfig`.
- **Schema Fields:**
  - `task_id` (`str`): Repository task identifier
  - `repo` (`str`): GitHub repository slug (`owner/name`)
  - `step_idx` (`int`): Trajectory step index $t$
  - `state_history` (`str`): Markov observation window (`Recent[-6..-1]`)
  - `candidate_action` (`str`): `JSON_EDIT::{"path", "old", "new"}` or shell command
  - `causal_score` (`float`): Counterfactual causal credit in $[-1.0, 1.0]$
  - `is_pivotal` (`int`): Binary indicator ($|\text{causal\_score}| > 0.05$)
  - `is_redundant_edit` (`float`): Binary redundancy auxiliary label
  - `will_break_downstream` (`float`): Binary downstream regression / break label
  - `terminal_outcome` (`int`): Trajectory pass/fail (`1` or `0`)

---

## Model Summary (`checkpoints/causal_prm`)
- **Base Backbone:** `Qwen/Qwen2.5-0.5B-Instruct` (4-bit NF4 QLoRA, `q_proj/k_proj/v_proj/o_proj`, gradient checkpointing).
- **Heads:**
  1. `value_head`: Continuous causal credit prediction via `pos_weight`-weighted Huber loss ($\delta = 0.5$).
  2. `redundancy_head` (detached aux): Binary redundant-step logit.
  3. `break_head` (detached aux): Binary downstream dependency-break / regression logit.
- **Loading & Inference:**
```python
from models.causal_prm import CausalPRM

prm = CausalPRM.from_checkpoint("checkpoints/causal_prm", load_in_4bit=False)
details = prm.predict_details(
    state_history="Initial repo failing pytest\nRecent[-1]: cat src/iniconfig/_parse.py",
    candidate_action='JSON_EDIT::{"path":"src/iniconfig/_parse.py","old":"data = data.removeprefix(\\"\\\\x00\\")","new":"data = data.removeprefix(UTF8_BOM)"}',
)
print(details)  # {'causal_score': ..., 'is_redundant_prob': ..., 'will_break_prob': ...}
```
