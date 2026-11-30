"""Unit and integration tests for Strategy 2 physical overload accounting and eval metrics."""

from __future__ import annotations

import os
import sys
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch as th

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.utils import str2bool  # noqa: E402
from env.cmdp import ConstrainedOverloadGridOp, compute_physical_overload_cost  # noqa: E402
from env.config import get_env_args  # noqa: E402
from env.eval import EvalPool, _is_switching_action  # noqa: E402
from env.heuristic import RHO_SAFETY_THRESHOLD  # noqa: E402
from env.utils import auxiliary_make_env  # noqa: E402


def _make_base_args(
    *,
    use_heuristic: bool,
    constraints_type: int = 2,
    seed: int = 123,
    norm_obs: bool = False,
) -> Namespace:
    args = get_env_args()
    args.env_id = "bus14"
    args.difficulty = 0
    args.action_type = "topology"
    args.seed = seed
    args.optimize_mem = False
    args.chronics_split = "test"
    args.eval_chronics_split = "test"
    args.use_heuristic = use_heuristic
    args.heuristic_type = "idle"
    args.constraints_type = constraints_type
    args.keep_disc_penalty = True
    args.norm_obs = norm_obs
    return args


def _find_line_disconnect_actions(env) -> list[int]:
    """Find discrete actions that toggle or set a line status without bus changes."""
    out = []
    for idx in range(env.action_space.n):
        d = env.action_space.from_gym(idx).as_dict()
        if ("change_line_status" in d or "set_line_status" in d) and "change_bus_vect" not in d and "set_bus_vect" not in d:
            out.append(idx)
    return out


def test_heuristic_physical_overload_matches_manual_step_by_step() -> None:
    """Wrapped Idle+C2 cost (including reset & idle fast-forward) must match physical step sum."""
    seed = 2000
    h_args = _make_base_args(use_heuristic=True, constraints_type=2, seed=seed, norm_obs=False)
    r_args = _make_base_args(use_heuristic=False, constraints_type=0, seed=seed, norm_obs=False)

    wrapped_env, _ = auxiliary_make_env(h_args, eval_env=True, idx=0)
    raw_env, _ = auxiliary_make_env(r_args, eval_env=False, idx=0)
    try:
        wrapped_env.set_n_rewards(4)
        line_acts = _find_line_disconnect_actions(wrapped_env)
        assert line_acts, "Expected line status actions in bus14 action space"
        disc_act = line_acts[1] if len(line_acts) > 1 else line_acts[0]

        saw_multi_phys_with_cost = False
        wrapped_total_all = 0.0
        manual_total_all = 0.0

        for ep in range(7):
            _, w_info = wrapped_env.reset()
            target_chronic = wrapped_env.init_env.chronics_handler.get_name()
            raw_env.reset()
            while raw_env.init_env.chronics_handler.get_name() != target_chronic:
                raw_env.reset()

            manual_ep = 0.0
            while raw_env.init_env.nb_time_step < wrapped_env.init_env.nb_time_step:
                _, _, term_r, trunc_r, r_info = raw_env.step(0)
                manual_ep += compute_physical_overload_cost(raw_env.init_env, bool(term_r or trunc_r), r_info)

            wrapped_ep = float(w_info["reset_raw_cost"])
            assert abs(wrapped_ep - manual_ep) < 1e-9, f"ep={ep} reset mismatch: {wrapped_ep} vs {manual_ep}"

            for step in range(200):
                act = disc_act if step == 0 else 0
                _, _, term_w, trunc_w, w_info = wrapped_env.step(act)
                wrapped_ep += float(w_info["raw_cost"])

                _, _, term_r, trunc_r, r_info = raw_env.step(act)
                done_r = bool(term_r or trunc_r)
                step_manual = compute_physical_overload_cost(raw_env.init_env, done_r, r_info)
                while not done_r and raw_env.init_env.current_obs.rho.max() < RHO_SAFETY_THRESHOLD:
                    _, _, term_r, trunc_r, r_info = raw_env.step(0)
                    done_r = bool(term_r or trunc_r)
                    step_manual += compute_physical_overload_cost(raw_env.init_env, done_r, r_info)
                    if raw_env.init_env.nb_time_step >= wrapped_env.init_env.nb_time_step:
                        break

                assert wrapped_env.init_env.nb_time_step == raw_env.init_env.nb_time_step
                assert abs(float(w_info["raw_cost"]) - step_manual) < 1e-9, (
                    f"ep={ep} step={step} raw_cost mismatch: {w_info['raw_cost']} vs {step_manual}"
                )
                manual_ep += step_manual
                if w_info.get("heuristic_phys_steps", 1) > 1 and w_info["raw_cost"] > 1.0:
                    saw_multi_phys_with_cost = True
                if term_w or trunc_w:
                    break

            assert abs(wrapped_ep - manual_ep) < 1e-9
            wrapped_total_all += wrapped_ep
            manual_total_all += manual_ep

        assert saw_multi_phys_with_cost, (
            f"Expected multi-step fast-forward with physical violations; total={wrapped_total_all}"
        )
        print(
            f"[PASS] heuristic_physical_equivalence (7 eps): wrapped_total={wrapped_total_all:.1f}, "
            f"manual_total={manual_total_all:.1f}"
        )
    finally:
        wrapped_env.close()
        raw_env.close()


def test_vanilla_backward_compat_and_switch_detection() -> None:
    """Verify Vanilla C2 reset_raw_cost==0 and switching detection distinguishes do-nothing from switches."""
    v_args = _make_base_args(use_heuristic=False, constraints_type=2, seed=42, norm_obs=False)
    env, _ = auxiliary_make_env(v_args, eval_env=True, idx=0)
    try:
        _, info = env.reset()
        assert info.get("reset_raw_cost") == 0.0
        assert not _is_switching_action(env, 0), "Action 0 (do-nothing) should not count as a switch"
        assert _is_switching_action(env, np.array(1)), "Non-zero discrete topology action should count as a switch"
        _, _, term, trunc, step_info = env.step(1)
        expected = compute_physical_overload_cost(env.init_env, bool(term or trunc), step_info)
        assert abs(step_info["raw_cost"] - expected) < 1e-9
        print("[PASS] vanilla_compat_and_switch_detection")
    finally:
        env.close()


class _DummyPolicy(th.nn.Module):
    def __init__(self, action_idx: int):
        super().__init__()
        self.action_idx = action_idx
        self.dummy = th.nn.Parameter(th.zeros(1))

    def get_eval_action(self, obs: th.Tensor) -> th.Tensor:
        return th.tensor(self.action_idx, dtype=th.int64)


def test_eval_pool_extra_metrics() -> None:
    """Verify EvalPool return_extra=False (3-tuple) and return_extra=True (4-tuple with switching & latency)."""
    for use_heur in (False, True):
        args = _make_base_args(use_heuristic=use_heur, constraints_type=2, seed=2000, norm_obs=True)
        sample_env, _ = auxiliary_make_env(args, eval_env=True, idx=0)
        obs_rms = deepcopy(sample_env.obs_rms)
        sample_env.close()

        n_tags = 4
        pool = EvalPool(args, n_workers=1, n_tags=n_tags, base_idx=2000)
        try:
            idle_policy = _DummyPolicy(0)
            res_basic = pool.run(idle_policy, obs_rms, n_episodes=1, cmdp=True, return_extra=False)
            assert len(res_basic) == 1 and len(res_basic[0]) == 3

            switch_policy = _DummyPolicy(1)
            res_extra = pool.run(switch_policy, obs_rms, n_episodes=2, cmdp=True, return_extra=True)
            assert len(res_extra) == 2 and len(res_extra[0]) == 4
            for _, _, _, extra in res_extra:
                assert extra["n_agent_steps"] > 0
                assert extra["n_switches"] == extra["n_agent_steps"]
                assert extra["phys_steps"] >= extra["n_agent_steps"]
                assert extra["infer_time_s"] > 0.0
            print(
                f"[PASS] eval_pool_extra (use_heuristic={use_heur}): "
                f"agent_steps={res_extra[0][3]['n_agent_steps']}, phys_steps={res_extra[0][3]['phys_steps']}"
            )
        finally:
            pool.close()


def test_jobs_strategy2_a_tsv_valid() -> None:
    """Verify every job in tools/queue/jobs_strategy2_a.tsv parses cleanly and matches 50-env divisibility."""
    tsv = REPO_ROOT / "tools" / "queue" / "jobs_strategy2_a.tsv"
    lines = [ln.strip() for ln in tsv.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert len(lines) == 4, f"Expected 4 Batch A jobs, found {len(lines)}"
    for ln in lines:
        parts = ln.split("\t")
        assert len(parts) == 3, f"Bad TSV row: {ln}"
        name, slots, arg_str = parts
        assert int(slots) == 2
        toks = arg_str.split()
        assert "--chronics-split" in toks and toks[toks.index("--chronics-split") + 1] == "train"
        assert "--eval-chronics-split" in toks and toks[toks.index("--eval-chronics-split") + 1] == "val"
        if "--n-steps" in toks:
            assert int(toks[toks.index("--n-steps") + 1]) % 50 == 0
        eval_freq = int(toks[toks.index("--eval-freq") + 1])
        assert eval_freq % 50 == 0
        assert str2bool("True") is True
    print(f"[PASS] jobs_strategy2_a_tsv_valid: {len(lines)} jobs")


if __name__ == "__main__":
    test_heuristic_physical_overload_matches_manual_step_by_step()
    test_vanilla_backward_compat_and_switch_detection()
    test_eval_pool_extra_metrics()
    test_jobs_strategy2_a_tsv_valid()
    print("ALL_STRATEGY2_UNIT_TESTS_PASSED")
