from typing import List, Dict, Set, Optional, Tuple
from env.state_transport import StateTransporter


class GroupTestingCausalSurgeon:
    def __init__(self, env, transporter: StateTransporter, test_cmd: str, epistatic_mode: str = "dependency"):
        self.env = env
        self.transporter = transporter
        self.test_cmd = test_cmd
        self.epistatic_mode = epistatic_mode
        self.replay_count = 0
        self.prefix_checkpoints: Dict[int, str] = {}
        self.dependency_graph: Dict[int, Set[int]] = {}

    def setup_prefix_checkpoints(self, trajectory: List[Dict]) -> int:
        self.env.reset()
        self.prefix_checkpoints = {}
        for t, step in enumerate(trajectory):
            self.transporter.transport_and_execute(step["action"])
            self.prefix_checkpoints[t] = self.env.checkpoint()
        
        r_orig = self.env.evaluate_tests(self.test_cmd)
        return r_orig

    def replay_intervened(self, trajectory: List[Dict], intervened_set: Set[int]) -> int:
        self.replay_count += 1
        
        if not intervened_set:
            min_idx = 0
        else:
            min_idx = min(intervened_set)

        # Prefix Memoization Optimization:
        # Restore checkpoint right before the earliest intervened index
        if min_idx > 0 and (min_idx - 1) in self.prefix_checkpoints:
            self.env.restore(self.prefix_checkpoints[min_idx - 1])
            start_t = min_idx
        else:
            self.env.reset()
            start_t = 0

        for t in range(start_t, len(trajectory)):
            step = trajectory[t]
            if t in intervened_set:
                self.env.step("true # counterfactual no-op")
            else:
                obs, broke = self.transporter.transport_and_execute(step["action"])
                if broke:
                    for inv in intervened_set:
                        if inv < t:
                            self.dependency_graph.setdefault(inv, set()).add(t)

        return self.env.evaluate_tests(self.test_cmd)

    def attribute_trajectory(self, trajectory: List[Dict]) -> List[float]:
        self.replay_count = 0
        self.dependency_graph = {}

        r_orig = self.setup_prefix_checkpoints(trajectory)

        T = len(trajectory)
        icse = [0.0] * T
        critical_nodes: List[int] = []

        def bisect(left: int, right: int):
            if left >= right:
                return

            if right - left == 1:
                r_cf = self.replay_intervened(trajectory, {left})
                effect = float(r_orig - r_cf)
                icse[left] = effect
                if effect != 0.0:
                    critical_nodes.append(left)
                return

            mid = (left + right) // 2
            left_block = set(range(left, mid))
            right_block = set(range(mid, right))

            if self.replay_intervened(trajectory, left_block) != r_orig:
                bisect(left, mid)

            if self.replay_intervened(trajectory, right_block) != r_orig:
                bisect(mid, right)

        bisect(0, T)

        final_scores = list(icse)
        for idx_a in range(len(critical_nodes)):
            for idx_b in range(idx_a + 1, len(critical_nodes)):
                i, j = critical_nodes[idx_a], critical_nodes[idx_b]
                
                is_epistatic = False
                if self.epistatic_mode == "all":
                    is_epistatic = True
                else:
                    if j in self.dependency_graph.get(i, set()) or i in self.dependency_graph.get(j, set()):
                        is_epistatic = True
                    elif (
                        trajectory[i].get("step_type") == "coupled_def" and
                        trajectory[j].get("step_type") == "coupled_call" and
                        trajectory[i].get("pair_id") == trajectory[j].get("pair_id")
                    ):
                        is_epistatic = True

                if is_epistatic:
                    r_joint = self.replay_intervened(trajectory, {i, j})
                    cii = (r_orig - r_joint) - (icse[i] + icse[j])
                    final_scores[i] += 0.5 * cii
                    final_scores[j] += 0.5 * cii

        return final_scores


