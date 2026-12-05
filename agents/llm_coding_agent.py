import re
import json
from typing import Callable, Dict, List, Optional, Tuple
import torch

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from data.build_real_dataset import format_state_history, json_edit


_EDIT_BLOCK_RE = re.compile(
    r"(?:EDIT:\s*([^\n\r`]+)\s*[\r\n]+)?<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
_BASH_RE = re.compile(r"BASH:\s*(.+)", re.IGNORECASE)


def parse_agent_action(raw_text: str, default_file: Optional[str] = None) -> str:
    """Converts unconstrained LLM output (SEARCH/REPLACE or BASH) into sandbox actions."""
    m_edit = _EDIT_BLOCK_RE.search(raw_text)
    if m_edit:
        filepath = (m_edit.group(1) or default_file or "").strip().strip("`").strip('"').strip("'")
        old_blk = m_edit.group(2)
        new_blk = m_edit.group(3)
        if filepath:
            return json_edit(filepath, old_blk, new_blk)

    m_bash = _BASH_RE.search(raw_text)
    if m_bash:
        return m_bash.group(1).strip().strip("`")

    first_line = raw_text.strip().splitlines()[0] if raw_text.strip() else "ls"
    return first_line.strip("`")[:160]


def compute_patch_bloat(trajectory: List[Dict]) -> Dict[str, float]:
    """Measures trajectory verbosity and code edit LOC churn."""
    edit_steps = 0
    loc_changed = 0
    for st in trajectory:
        act = st.get("action", "")
        if act.startswith("JSON_EDIT::"):
            edit_steps += 1
            try:
                p = json.loads(act[len("JSON_EDIT::"):])
                old_lines = len(p.get("old", "").splitlines())
                new_lines = len(p.get("new", "").splitlines())
                loc_changed += abs(new_lines - old_lines) + max(old_lines, new_lines)
            except Exception:
                loc_changed += 1
    return {
        "total_steps": float(len(trajectory)),
        "edit_steps": float(edit_steps),
        "loc_churn": float(loc_changed),
    }


def _smart_obs_window(obs: str, problem_statement: str, max_chars: int = 3200) -> str:
    if len(obs) <= max_chars:
        return obs
    stop = {"with", "from", "when", "that", "fails", "instead", "only", "file", "lines", "input"}
    tokens = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", problem_statement) if t.lower() not in stop]
    best_pos = 0
    for tok in sorted(tokens, key=len, reverse=True):
        idx = obs.find(tok)
        if idx != -1:
            best_pos = max(0, idx - max_chars // 3)
            break
    end_pos = min(len(obs), best_pos + max_chars)
    prefix = "...[truncated above]...\n" if best_pos > 0 else ""
    suffix = "\n...[truncated below]..." if end_pos < len(obs) else ""
    return prefix + obs[best_pos:end_pos] + suffix


class LLMCodingAgent:
    """Unconstrained ReAct coding agent generating free-form BASH or SEARCH/REPLACE edits."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        load_in_4bit: bool = True,
        temperature: float = 0.7,
        max_new_tokens: int = 240,
        custom_generator: Optional[Callable[[str, int], str]] = None,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.custom_generator = custom_generator
        self.model = None
        self.tokenizer = None

        if custom_generator is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if load_in_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb,
                    device_map="auto",
                    trust_remote_code=True,
                    use_kernels=False,
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    dtype=torch.float32,
                    trust_remote_code=True,
                    use_kernels=False,
                )
            self.model.eval()

    def build_prompt(self, problem_statement: str, history: str, last_obs: str, hint_files: List[str]) -> str:
        files_str = ", ".join(hint_files[:6]) if hint_files else "Use BASH: ls"
        obs_trim = _smart_obs_window(last_obs, problem_statement, max_chars=3200)
        return (
            "<|im_start|>system\n"
            "You are an autonomous software engineer fixing a Python repository bug.\n"
            "At each turn output EITHER a shell command OR a SEARCH/REPLACE edit.\n"
            "Format for shell: BASH: cat src/file.py\n"
            "Format for edit:\n"
            "EDIT: path/to/file.py\n"
            "<<<<<<< SEARCH\n"
            "exact buggy code line(s)\n"
            "=======\n"
            "fixed code line(s)\n"
            ">>>>>>> REPLACE<|im_end|>\n"
            "<|im_start|>user\n"
            f"[ISSUE]\n{problem_statement}\n\n"
            f"[TARGET FILES]\n{files_str}\n\n"
            f"[RECENT ACTIONS]\n{history}\n\n"
            f"[LAST OBSERVATION]\n{obs_trim}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def propose_raw_action(self, prompt: str, rollout_idx: int = 0) -> str:
        if self.custom_generator is not None:
            return self.custom_generator(prompt, rollout_idx)

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536)
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(0.05, self.temperature),
                top_p=0.95,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def run_rollout(
        self,
        sandbox: LocalGitSandbox,
        problem_statement: str,
        test_cmd: str,
        hint_files: Optional[List[str]] = None,
        max_steps: int = 8,
        rollout_idx: int = 0,
    ) -> Tuple[List[Dict], float, int]:
        """Executes one unconstrained coding rollout in sandbox and returns (traj, progress, binary_pass)."""
        sandbox.reset()
        tr = StateTransporter(sandbox)
        trajectory: List[Dict] = []
        default_file = hint_files[0] if hint_files else None
        last_obs = "Repository initialized at buggy base commit."

        for _ in range(max_steps):
            hist = format_state_history(trajectory)
            prompt = self.build_prompt(problem_statement, hist, last_obs, hint_files or [])
            raw = self.propose_raw_action(prompt, rollout_idx=rollout_idx)
            action_cmd = parse_agent_action(raw, default_file=default_file)
            obs, broke = tr.transport_and_execute(action_cmd)
            last_obs = obs if not broke else f"[DEPENDENCY_BREAK] {obs}"
            trajectory.append({"action": action_cmd, "obs": last_obs[:300]})

            if sandbox.evaluate_tests(test_cmd) == 1:
                return trajectory, 1.0, 1

        prog = sandbox.evaluate_test_progress(test_cmd)
        binary = 1 if prog >= 1.0 - 1e-6 else 0
        return trajectory, float(prog), binary

    def release(self):
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()