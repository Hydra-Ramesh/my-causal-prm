import math
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Dict, FrozenSet, List, Optional, Set, Tuple
from env.state_transport import StateTransporter


class GroupTestingCausalSurgeon:
    def __init__(
        self,
        env,
        transporter: StateTransporter,
        test_cmd: str,
        epistatic_mode: str = "dependency",
        reward_mode: str = "binary",
        max_coalition_size: int = 5,
        max_workers: int = 1,
    ):
        self.env = env
        self.transporter = transporter
        self.test_cmd = test_cmd
        self.epistatic_mode = epistatic_mode
        self.reward_mode = reward_mode
        self.max_coalition_size = max_coalition_size
        self.max_workers = max(1, int(max_workers))
        self.replay_count = 0
        self.prefix_checkpoints: Dict[int, str] = {}
        self.dependency_graph: Dict[int, Set[int]] = {}
        self._replay_cache: Dict[FrozenSet[int], float] = {}
        self._lock = threading.Lock()

    def _eval_outcome(self, env_obj=None) -> float:
        target = env_obj if env_obj is not None else self.env
        if self.reward_mode == "graded" and hasattr(target, "evaluate_test_progress"):
            return float(target.evaluate_test_progress(self.test_cmd))
        return float(target.evaluate_tests(self.test_cmd))

    def setup_prefix_checkpoints(self, trajectory: List[Dict]) -> float:
        self.env.reset()
        self.prefix_checkpoints = {}
        for t, step in enumerate(trajectory):
            self.transporter.transport_and_execute(step["action"])
            self.prefix_checkpoints[t] = self.env.checkpoint()

        r_orig = self._eval_outcome()
        self._replay_cache[frozenset()] = r_orig
        return r_orig

    def _run_intervened_on_env(
        self, env_obj, transporter_obj: StateTransporter, trajectory: List[Dict], intervened_set: Set[int]
    ) -> float:
        min_idx = 0 if not intervened_set else min(intervened_set)
        if min_idx > 0 and (min_idx - 1) in self.prefix_checkpoints:
            env_obj.restore(self.prefix_checkpoints[min_idx - 1])
            start_t = min_idx
        else:
            env_obj.reset()
            start_t = 0

        local_deps: List[Tuple[int, int]] = []
        for t in range(start_t, len(trajectory)):
            step = trajectory[t]
            if t in intervened_set:
                env_obj.step("true # counterfactual no-op")
            else:
                _, broke = transporter_obj.transport_and_execute(step["action"])
                if broke:
                    for inv in intervened_set:
                        if inv < t:
                            local_deps.append((inv, t))

        r_val = self._eval_outcome(env_obj)
        if local_deps:
            with self._lock:
                for inv, tgt in local_deps:
                    self.dependency_graph.setdefault(inv, set()).add(tgt)
        return r_val

    def replay_intervened(self, trajectory: List[Dict], intervened_set: Set[int]) -> float:
        key = frozenset(intervened_set)
        with self._lock:
            if key in self._replay_cache:
                return self._replay_cache[key]
            self.replay_count += 1

        r_val = self._run_intervened_on_env(self.env, self.transporter, trajectory, intervened_set)
        with self._lock:
            self._replay_cache[key] = r_val
        return r_val

    def _batch_replay(
        self,
        trajectory: List[Dict],
        intervened_sets: List[Set[int]],
        worker_queue: Optional[queue.Queue],
        executor: Optional[ThreadPoolExecutor],
    ) -> List[float]:
        """Evaluates independent intervened subsets sequentially or in parallel across worktrees."""
        if not intervened_sets:
            return []
        if executor is None or worker_queue is None or len(intervened_sets) == 1:
            return [self.replay_intervened(trajectory, s) for s in intervened_sets]

        def task(s: Set[int]) -> float:
            key = frozenset(s)
            with self._lock:
                if key in self._replay_cache:
                    return self._replay_cache[key]
                self.replay_count += 1

            wt_env, wt_tr = worker_queue.get()
            try:
                r_val = self._run_intervened_on_env(wt_env, wt_tr, trajectory, s)
            finally:
                worker_queue.put((wt_env, wt_tr))

            with self._lock:
                self._replay_cache[key] = r_val
            return r_val

        return list(executor.map(task, intervened_sets))

    def _coupling_components(self, critical_nodes: List[int], trajectory: List[Dict]) -> List[List[int]]:
        """Groups critical steps into connected epistatic coalitions (size >= 2)."""
        adj: Dict[int, Set[int]] = {n: set() for n in critical_nodes}
        for idx_a in range(len(critical_nodes)):
            for idx_b in range(idx_a + 1, len(critical_nodes)):
                i, j = critical_nodes[idx_a], critical_nodes[idx_b]
                linked = False
                if self.epistatic_mode == "all":
                    linked = True
                elif j in self.dependency_graph.get(i, set()) or i in self.dependency_graph.get(j, set()):
                    linked = True
                else:
                    pi, pj = trajectory[i].get("pair_id"), trajectory[j].get("pair_id")
                    gi, gj = trajectory[i].get("group_id"), trajectory[j].get("group_id")
                    if (pi is not None and pi == pj) or (gi is not None and gi == gj):
                        linked = True
                if linked:
                    adj[i].add(j)
                    adj[j].add(i)

        visited: Set[int] = set()
        components: List[List[int]] = []
        for node in critical_nodes:
            if node in visited:
                continue
            comp = []
            stack = [node]
            visited.add(node)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) >= 2:
                components.append(sorted(comp))
        return components

    def _coalition_shapley(
        self,
        trajectory: List[Dict],
        comp: List[int],
        r_orig: float,
        worker_queue: Optional[queue.Queue] = None,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> Dict[int, float]:
        """Exact Shapley credit allocation across k >= 2 coupled steps."""
        m = len(comp)
        comp_set = set(comp)

        if m > self.max_coalition_size:
            r_all_out = self.replay_intervened(trajectory, comp_set)
            total = r_orig - r_all_out
            return {node: total / m for node in comp}

        sub_list: List[FrozenSet[int]] = []
        omitted_list: List[Set[int]] = []
        for r_size in range(m + 1):
            for sub in combinations(comp, r_size):
                sub_fs = frozenset(sub)
                sub_list.append(sub_fs)
                omitted_list.append(comp_set - sub_fs)

        rewards = self._batch_replay(trajectory, omitted_list, worker_queue, executor)
        subset_values = dict(zip(sub_list, rewards))

        fact_m = math.factorial(m)
        shapley: Dict[int, float] = {node: 0.0 for node in comp}
        for node in comp:
            others = [x for x in comp if x != node]
            phi = 0.0
            for s_size in range(m):
                weight = (math.factorial(s_size) * math.factorial(m - s_size - 1)) / fact_m
                for s_tuple in combinations(others, s_size):
                    s_fs = frozenset(s_tuple)
                    phi += weight * (subset_values[s_fs | {node}] - subset_values[s_fs])
            shapley[node] = round(phi, 4)
        return shapley

    def attribute_trajectory(self, trajectory: List[Dict]) -> List[float]:
        self.replay_count = 0
        self.dependency_graph = {}
        self._replay_cache = {}

        r_orig = self.setup_prefix_checkpoints(trajectory)
        T = len(trajectory)
        if T == 0:
            return []

        icse = [0.0] * T
        critical_nodes: List[int] = []

        use_parallel = self.max_workers > 1 and hasattr(self.env, "create_worktree_pool")
        pool = self.env.create_worktree_pool(self.max_workers) if use_parallel else []
        worker_queue: Optional[queue.Queue] = None
        executor: Optional[ThreadPoolExecutor] = None

        try:
            if use_parallel:
                worker_queue = queue.Queue()
                for wt in pool:
                    worker_queue.put((wt, StateTransporter(wt)))
                executor = ThreadPoolExecutor(max_workers=self.max_workers)

                # Deadlock-free breadth-first parallel bisection across tree levels
                frontier: List[Tuple[int, int]] = [(0, T)]
                while frontier:
                    leaves = [iv for iv in frontier if iv[1] - iv[0] == 1]
                    internals = [iv for iv in frontier if iv[1] - iv[0] > 1]

                    if leaves:
                        leaf_sets = [{left} for left, _ in leaves]
                        leaf_rewards = self._batch_replay(trajectory, leaf_sets, worker_queue, executor)
                        for (left, _), r_cf in zip(leaves, leaf_rewards):
                            effect = round(float(r_orig - r_cf), 4)
                            icse[left] = effect
                            if abs(effect) > 1e-6:
                                critical_nodes.append(left)

                    if not internals:
                        break

                    half_pairs = []
                    block_sets: List[Set[int]] = []
                    for left, right in internals:
                        mid = (left + right) // 2
                        half_pairs.append(((left, mid), (mid, right)))
                        block_sets.append(set(range(left, mid)))
                        block_sets.append(set(range(mid, right)))

                    block_rewards = self._batch_replay(trajectory, block_sets, worker_queue, executor)
                    next_frontier: List[Tuple[int, int]] = []
                    for idx, (left_iv, right_iv) in enumerate(half_pairs):
                        if abs(block_rewards[2 * idx] - r_orig) > 1e-6:
                            next_frontier.append(left_iv)
                        if abs(block_rewards[2 * idx + 1] - r_orig) > 1e-6:
                            next_frontier.append(right_iv)
                    frontier = next_frontier
            else:
                def bisect(left: int, right: int):
                    if left >= right:
                        return
                    if right - left == 1:
                        r_cf = self.replay_intervened(trajectory, {left})
                        effect = round(float(r_orig - r_cf), 4)
                        icse[left] = effect
                        if abs(effect) > 1e-6:
                            critical_nodes.append(left)
                        return

                    mid = (left + right) // 2
                    if abs(self.replay_intervened(trajectory, set(range(left, mid))) - r_orig) > 1e-6:
                        bisect(left, mid)
                    if abs(self.replay_intervened(trajectory, set(range(mid, right))) - r_orig) > 1e-6:
                        bisect(mid, right)

                bisect(0, T)

            critical_nodes = sorted(set(critical_nodes))
            final_scores = list(icse)
            for comp in self._coupling_components(critical_nodes, trajectory):
                shapley_map = self._coalition_shapley(trajectory, comp, r_orig, worker_queue, executor)
                for node, val in shapley_map.items():
                    final_scores[node] = val
            return final_scores
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            if pool:
                self.env.cleanup_worktree_pool(pool)