import os
import sys
import json
import argparse
from typing import Callable, Dict, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon
from search.causal_mcts import CausalMCTS
from rl.cipo_trainer import CIPOTrainer, MockPolicyModel, load_lora_policy
from models.causal_prm import CausalPRM, format_prm_prompt
from models.train_causal_prm import CausalPRMDataset, train_prm_epoch, _build_optimizer
from data.build_real_dataset import format_state_history, populate_repo, json_edit


class ClosedLoopTrainer:
    """Self-improving CausalMCTS + Active Surgeon Auditing + CIPO + Online Causal-PRM loop."""

    def __init__(
        self,
        prm_model: CausalPRM,
        policy_model: torch.nn.Module,
        tokenizer=None,
        is_mock: bool = True,
        max_workers: int = 2,
        uncertainty_band: Tuple[float, float] = (0.15, 0.45),
        max_length: int = 320,
    ):
        self.prm = prm_model
        self.cipo = CIPOTrainer(policy_model, mode="cipo_grpo", lr=5e-5, alpha=0.5, lam=0.25)
        self.tokenizer = tokenizer
        self.is_mock = is_mock
        self.max_workers = max_workers
        self.uncertainty_band = uncertainty_band
        self.max_length = max_length
        self.replay_buffer: List[Dict] = []

    def _should_audit(self, prm_preds: List[float], terminal_outcome: float) -> bool:
        if terminal_outcome > 0.0:
            return True
        lo, hi = self.uncertainty_band
        return any(lo <= abs(p) <= hi for p in prm_preds)

    def _encode_trajectories(self, rollouts: List[Tuple[List[Dict], List[float], float]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        max_t = max(len(traj) for traj, _, _ in rollouts)
        device = next(self.cipo.policy.parameters()).device

        if self.is_mock or self.tokenizer is None:
            ids = torch.zeros((len(rollouts), max_t), dtype=torch.long, device=device)
            mask = torch.zeros((len(rollouts), max_t), dtype=torch.float32, device=device)
            causal_t = torch.zeros((len(rollouts), max_t), dtype=torch.float32, device=device)
            outcomes = torch.tensor([r for _, _, r in rollouts], dtype=torch.float32, device=device)
            for g, (traj, scores, _) in enumerate(rollouts):
                for t, (st, sc) in enumerate(zip(traj, scores)):
                    ids[g, t] = (sum(ord(c) for c in st["action"]) % 900) + 1
                    mask[g, t] = 1.0
                    causal_t[g, t] = float(sc)
            return ids, mask, causal_t, outcomes

        # Encode real token sequences per step for Qwen LoRA CIPO update
        seq_rows = []
        causal_rows = []
        mask_rows = []
        outcomes = torch.tensor([r for _, _, r in rollouts], dtype=torch.float32, device=device)
        for traj, scores, _ in rollouts:
            prompt = format_prm_prompt(format_state_history(traj[:-1]), traj[-1]["action"])
            enc = self.tokenizer(prompt, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
            seq_ids = enc["input_ids"].squeeze(0)
            attn = enc["attention_mask"].squeeze(0).float()
            L = seq_ids.shape[0]
            mean_causal = float(sum(scores) / max(1, len(scores)))
            seq_rows.append(seq_ids)
            mask_rows.append(attn)
            causal_rows.append(torch.full((L,), mean_causal, dtype=torch.float32))

        return (
            torch.stack(seq_rows).to(device),
            torch.stack(mask_rows).to(device),
            torch.stack(causal_rows).to(device),
            outcomes,
        )

    def run_round(
        self,
        env_factory: Callable[[], LocalGitSandbox],
        test_cmd: str,
        action_generator: Callable[[int], List[str]],
        task_id: str = "closed_loop_task",
        repo_name: str = "sandbox",
        num_rollouts: int = 3,
        num_simulations: int = 6,
    ) -> Dict[str, float]:
        audited_rollouts: List[Tuple[List[Dict], List[float], float]] = []
        total_replays = 0
        solved = 0

        for g in range(num_rollouts):
            with env_factory() as sb:
                tr = StateTransporter(sb)
                mcts = CausalMCTS(
                    sandbox=sb,
                    transporter=tr,
                    prm_scorer=self.prm.predict_score,
                    test_cmd=test_cmd,
                    max_depth=10,
                )
                # Alternate MCTS search and exploratory noisy path for group diversity
                path, outcome = mcts.run_search(
                    sb.initial_commit,
                    action_generator=action_generator,
                    num_simulations=num_simulations if g % 2 == 0 else max(2, num_simulations // 2),
                )
                traj = [{"action": act} for act in path]
                if not traj:
                    traj = [{"action": "ls"}]
                solved += int(outcome == 1)

                prm_preds = [self.prm.predict_score(format_state_history(traj[:t]), st["action"]) for t, st in enumerate(traj)]
                if self._should_audit(prm_preds, float(outcome)):
                    surgeon = GroupTestingCausalSurgeon(
                        sb, tr, test_cmd, reward_mode="graded", max_workers=self.max_workers
                    )
                    causal_scores = surgeon.attribute_trajectory(traj)
                    total_replays += surgeon.replay_count
                else:
                    causal_scores = [0.0] * len(traj)

                audited_rollouts.append((traj, causal_scores, float(outcome)))
                for t, (st, sc) in enumerate(zip(traj, causal_scores)):
                    is_piv = 1 if abs(sc) > 0.05 else 0
                    self.replay_buffer.append({
                        "task_id": f"{task_id}_g{g}",
                        "repo": repo_name,
                        "step_idx": t,
                        "state_history": format_state_history(traj[:t]),
                        "candidate_action": st["action"],
                        "causal_score": float(sc),
                        "is_pivotal": is_piv,
                        "is_redundant_edit": 1.0 - float(is_piv),
                        "will_break_downstream": 0.0,
                        "terminal_outcome": int(outcome == 1),
                    })

        # 1. CIPO Policy Update
        ids, mask, causal_t, outcomes = self._encode_trajectories(audited_rollouts)
        cipo_stats = self.cipo.train_step(ids, outcomes, causal_t, action_mask=mask)

        # 2. Online Causal-PRM Distillation
        device = torch.device("cuda" if torch.cuda.is_available() and not self.is_mock else "cpu")
        ds = CausalPRMDataset(self.replay_buffer[-64:], tokenizer=self.prm.tokenizer, is_mock=self.is_mock, max_length=self.max_length)
        loader = DataLoader(ds, batch_size=2 if not self.is_mock else 4, shuffle=True)
        opt = _build_optimizer(self.prm, lr=5e-5 if not self.is_mock else 1e-3)
        prm_loss = train_prm_epoch(self.prm, loader, opt, device, pos_weight=4.0, use_aux_heads=True)

        return {
            "solved_rollouts": solved,
            "num_rollouts": num_rollouts,
            "audit_replays": total_replays,
            "cipo_loss": cipo_stats["total_loss"],
            "cipo_mean_adv": cipo_stats["mean_advantage"],
            "prm_distill_loss": prm_loss,
            "buffer_size": len(self.replay_buffer),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Closed-Loop CausalMCTS + CIPO + Active Auditing")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prm_ckpt", type=str, default="checkpoints/causal_prm")
    parser.add_argument("--save_dir", type=str, default="checkpoints/causal_prm_closed_loop")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        prm = CausalPRM(is_mock=True)
        policy = MockPolicyModel()
        tok = None
        test_cmd = "python test_app.py"

        def make_env():
            sb = LocalGitSandbox()
            sb.write_file("app.py", "def fix(x):\n    return 0\n")
            sb.write_file("test_app.py", "import app\nassert app.fix(3) == 6\n")
            sb.set_baseline()
            return sb

        pool = [
            "ls",
            "cat app.py",
            json_edit("app.py", "def fix(x):\n    return 0", "def fix(x):\n    return x * 2"),
        ]
        action_gen = lambda depth: pool
        repo_name, task_id = "mock_repo", "mock_fix"
    else:
        prm = CausalPRM.from_checkpoint(args.prm_ckpt, load_in_4bit=torch.cuda.is_available())
        policy, tok = load_lora_policy("Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit=torch.cuda.is_available())
        test_cmd = "python _run_tests.py"
        s_path = "src/itsdangerous/signer.py"

        def make_env():
            sb = LocalGitSandbox()
            populate_repo(sb, "repos/itsdangerous")
            txt = sb.read_file(s_path)
            sb.write_file(s_path, txt.replace("for secret_key in reversed(self.secret_keys):", "for secret_key in self.secret_keys[-1:]:", 1))
            sb.write_file("_run_tests.py", "import sys\nsys.path.insert(0, 'src')\nimport pytest\nsys.exit(pytest.main(['tests/test_itsdangerous/test_signer.py', '-q']))\n")
            sb.set_baseline()
            return sb

        pool = [
            "ls",
            f"cat {s_path}",
            json_edit(s_path, "from .exc import BadSignature", "from .exc import BadSignature\n_AUDIT = True"),
            json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in self.secret_keys[1:]:"),
            json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in reversed(self.secret_keys):"),
        ]
        action_gen = lambda depth: [pool[depth % len(pool)], pool[-1], "ls"]
        repo_name, task_id = "pallets/itsdangerous", "closed_loop_itsdangerous"

    trainer = ClosedLoopTrainer(prm, policy, tokenizer=tok, is_mock=args.mock, max_workers=2)
    for r in range(1, args.rounds + 1):
        stats = trainer.run_round(make_env, test_cmd, action_gen, task_id=task_id, repo_name=repo_name, num_rollouts=2, num_simulations=4)
        print(f"Round {r}/{args.rounds} | {stats}")

    if args.save_dir and not args.mock:
        prm.save_checkpoint(args.save_dir)
        print(f"[SUCCESS] Saved online-distilled Causal-PRM to {args.save_dir}")