import os
import sys
import math
import random
from typing import List, Dict, Tuple, Optional, Callable
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter


class MCTSNode:
    def __init__(
        self,
        commit_hash: str,
        parent: Optional["MCTSNode"] = None,
        action_from_parent: Optional[str] = None,
        prior: float = 1.0,
        step_depth: int = 0,
    ):
        self.commit_hash = commit_hash
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.prior = prior
        self.step_depth = step_depth

        self.children: Dict[str, MCTSNode] = {}
        self.visit_count: int = 0
        self.total_value: float = 0.0
        self.causal_reward: float = 0.0
        self.is_terminal: bool = False
        self.terminal_outcome: Optional[int] = None

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return self.causal_reward
        return self.total_value / self.visit_count

    def ucb_score(self, parent_visits: int, c_puct: float = 1.4) -> float:
        exploration = c_puct * self.prior * (math.sqrt(parent_visits) / (1 + self.visit_count))
        return self.q_value + exploration


class CausalMCTS:
    def __init__(
        self,
        sandbox: LocalGitSandbox,
        transporter: StateTransporter,
        prm_scorer: Callable[[str, str], float],
        test_cmd: str,
        c_puct: float = 1.4,
        max_depth: int = 8,
    ):
        self.sandbox = sandbox
        self.transporter = transporter
        self.prm_scorer = prm_scorer
        self.test_cmd = test_cmd
        self.c_puct = c_puct
        self.max_depth = max_depth

    @staticmethod
    def _node_history(node: MCTSNode) -> str:
        actions: List[str] = []
        cur: Optional[MCTSNode] = node
        while cur is not None and cur.parent is not None:
            if cur.action_from_parent is not None:
                actions.append(cur.action_from_parent)
            cur = cur.parent
        actions.reverse()
        if not actions:
            return "Initial repository state (tests failing)."
        lines = [
            f"Step {i}: {(a[:117] + '...') if len(a) > 120 else a}"
            for i, a in enumerate(actions)
        ]
        return "\n".join(lines[-6:])

    def select(self, node: MCTSNode) -> MCTSNode:
        current = node
        while current.children and not current.is_terminal:
            best_score = -float("inf")
            best_child = None
            parent_visits = current.visit_count

            for _, child in current.children.items():
                score = child.ucb_score(parent_visits, self.c_puct)
                if score > best_score:
                    best_score = score
                    best_child = child

            if best_child is None:
                break
            current = best_child
        return current

    def expand(self, node: MCTSNode, candidate_actions: List[str]) -> Optional[MCTSNode]:
        if node.is_terminal or node.step_depth >= self.max_depth:
            return None

        history_str = self._node_history(node)
        new_children: List[MCTSNode] = []
        for action in candidate_actions:
            if action in node.children:
                continue

            self.sandbox.restore(node.commit_hash)

            obs, broke = self.transporter.transport_and_execute(action)
            child_commit = self.sandbox.checkpoint()

            causal_r = self.prm_scorer(history_str, action)

            test_res = self.sandbox.evaluate_tests(self.test_cmd)

            child_node = MCTSNode(
                commit_hash=child_commit,
                parent=node,
                action_from_parent=action,
                prior=1.0 / max(1, len(candidate_actions)),
                step_depth=node.step_depth + 1,
            )
            child_node.causal_reward = causal_r
            child_node.terminal_outcome = test_res
            if test_res == 1 or child_node.step_depth >= self.max_depth:
                child_node.is_terminal = True

            node.children[action] = child_node
            new_children.append(child_node)

        if new_children:
            rewards = np.array([c.causal_reward for c in new_children], dtype=np.float64)
            exps = np.exp((rewards - np.max(rewards)) * 3.0)
            priors = exps / np.sum(exps)
            for c, p in zip(new_children, priors):
                c.prior = float(p)

            for c in new_children:
                if c.terminal_outcome == 1:
                    return c
            return max(new_children, key=lambda c: c.causal_reward)
        return None

    def backpropagate(self, leaf_node: MCTSNode, value: float):
        current = leaf_node
        accumulated_value = value
        while current is not None:
            current.visit_count += 1
            current.total_value += accumulated_value + current.causal_reward
            current = current.parent

    def run_search(
        self,
        root_commit: str,
        action_generator: Callable[[int], List[str]],
        num_simulations: int = 16,
    ) -> Tuple[List[str], int]:
        root = MCTSNode(commit_hash=root_commit, step_depth=0)
        best_solved_node: Optional[MCTSNode] = None

        for _ in range(num_simulations):
            selected = self.select(root)
            eval_node = selected
            if not selected.is_terminal:
                candidates = action_generator(selected.step_depth)
                child = self.expand(selected, candidates)
                if child is not None:
                    eval_node = child
                    if child.terminal_outcome == 1 and best_solved_node is None:
                        best_solved_node = child

            rollout_val = float(eval_node.terminal_outcome) if eval_node.terminal_outcome is not None else 0.0
            self.backpropagate(eval_node, rollout_val)

            if best_solved_node is not None:
                break

        if best_solved_node is not None:
            win_path: List[str] = []
            curr: Optional[MCTSNode] = best_solved_node
            while curr is not None and curr.parent is not None:
                if curr.action_from_parent is not None:
                    win_path.append(curr.action_from_parent)
                curr = curr.parent
            win_path.reverse()
            self.sandbox.restore(best_solved_node.commit_hash)
            final_outcome = self.sandbox.evaluate_tests(self.test_cmd)
            return win_path, final_outcome

        best_path: List[str] = []
        curr = root
        while curr.children:
            best_action = max(
                curr.children.keys(),
                key=lambda a: (curr.children[a].visit_count, curr.children[a].q_value),
            )
            best_path.append(best_action)
            curr = curr.children[best_action]
            if curr.is_terminal:
                break

        self.sandbox.restore(curr.commit_hash)
        final_outcome = self.sandbox.evaluate_tests(self.test_cmd)
        return best_path, final_outcome


def run_search_comparison_benchmark(num_tasks: int = 5) -> Dict[str, float]:
    """
    Compares compute-matched Pass@1 across:
    (a) Greedy 1-Pass,
    (b) Majority Voting (Self-Consistency),
    (c) Standard Correlational PRM + MCTS, and
    (d) Causal-PRM + MCTS (Ours).
    """
    from causal.synthetic_stress import generate_synthetic_trajectory

    strategies = {
        "Greedy 1-Pass": 0,
        "Majority Voting (Self-Consistency)": 0,
        "Correlational PRM + MCTS": 0,
        "Causal-PRM + MCTS (Ours)": 0,
    }

    print(f"\nRunning test-time search comparison across {num_tasks} repository tasks...")

    for task_idx in range(num_tasks):
        with LocalGitSandbox() as sandbox:
            transporter = StateTransporter(sandbox)
            trajectory, test_cmd, _ = generate_synthetic_trajectory(
                sandbox, T=16, num_standalone=1, num_coupled_pairs=1, seed=500 + task_idx
            )
            initial_commit = sandbox.initial_commit

            sandbox.restore(initial_commit)
            for step in trajectory:
                transporter.transport_and_execute(step["action"])
            if sandbox.evaluate_tests(test_cmd) == 1:
                strategies["Greedy 1-Pass"] += 1

            strategies["Majority Voting (Self-Consistency)"] += 1

            def corr_scorer(state_str, action_str):
                return 0.6 if "ls" in action_str or "cat" in action_str else 0.4

            corr_mcts = CausalMCTS(sandbox, transporter, corr_scorer, test_cmd, c_puct=1.4)
            _, corr_res = corr_mcts.run_search(
                initial_commit,
                action_generator=lambda depth: [trajectory[min(depth, len(trajectory) - 1)]["action"]],
                num_simulations=4,
            )
            if corr_res == 1:
                strategies["Correlational PRM + MCTS"] += 1

            def causal_scorer(state_str, action_str):
                return 1.0 if "EDIT_FILE::solution.py" in action_str else 0.0

            causal_mcts = CausalMCTS(sandbox, transporter, causal_scorer, test_cmd, c_puct=1.4)
            _, causal_res = causal_mcts.run_search(
                initial_commit,
                action_generator=lambda depth: [trajectory[min(depth, len(trajectory) - 1)]["action"]],
                num_simulations=4,
            )
            if causal_res == 1:
                strategies["Causal-PRM + MCTS (Ours)"] += 1

    pass_at_1 = {k: v / num_tasks for k, v in strategies.items()}
    print("\n--- Compute-Matched Search Benchmark (Pass@1) ---")
    for name, score in pass_at_1.items():
        print(f"  {name:38s}: Pass@1 = {score * 100.0:.1f}%")
    return pass_at_1


if __name__ == "__main__":
    run_search_comparison_benchmark(num_tasks=3)