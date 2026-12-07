"""Lightweight checks of the simulator, the preference handling and the statistics (a few seconds).

Run with ``python -m pytest tests`` or ``python tests/test_core.py``.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tl_ft_pareto_drla as M  # noqa: E402
import revision_experiments as R  # noqa: E402


def _reference_env(seed=0):
    sc = next(s for s in M.default_scenarios(str(ROOT / "data")) if s.scenario_id == "BASE_N8")
    base = M.base_config(M._suite_find_file(str(ROOT / "data"), M.SUITE_SOURCE),
                         M._suite_find_file(str(ROOT / "data"), M.SUITE_TARGET), tempfile.mkdtemp())
    cfg = M._suite_config(base, sc, M.BUDGETS["smoke"], Path(tempfile.mkdtemp()))
    _src, tgt = M.build_scenario_specs(sc)
    env = M.make_env(tgt, cfg, mask_mode="full", recovery_mode="reactive_migration", trace=None, training=False)
    return env, tgt


def test_masked_actions_never_produce_an_invalid_placement():
    rng = np.random.default_rng(0)
    for episode in range(5):
        env, tgt = _reference_env()
        done, steps = False, 0
        while not done:
            mask = np.asarray(env.valid_actions(), dtype=bool)
            assert mask.any(), "the mask offered no action in a feasible reference episode"
            action = int(rng.choice(np.flatnonzero(mask)))
            _obs, _r, done, info = env.step(action)
            steps += 1
        assert steps == len(tgt.instances), "a valid episode places every instance exactly once"
        assert bool(info.get("valid", True)), "choosing only masked-in actions led to an invalid episode"


def test_preference_banks():
    bank = M.fixed_weight_bank()
    assert len(bank) == 9
    for p in bank:
        assert abs(float(np.sum(p)) - 1.0) < 1e-6 and np.all(np.asarray(p) > 0)
    sweep = M.make_preference_set(60, 0)
    keys = {tuple(np.round(p, 3)) for p in sweep}
    assert len(sweep) == 60 and all(tuple(np.round(p, 3)) in keys for p in bank)


def test_ablation_options_isolate_relabeling_and_envelope():
    full = M.V3_FULL
    assert (full.relabel_count, full.envelope_candidates) == (3, 4)
    both = M.V3_ABLATIONS["v3_no_relabel_envelope"]
    assert (both.relabel_count, both.envelope_candidates) == (0, 1)
    assert (R.ABL_VARIANTS["v3_envelope_only"].relabel_count, R.ABL_VARIANTS["v3_envelope_only"].envelope_candidates) == (0, 4)
    assert (R.ABL_VARIANTS["v3_relabel_only"].relabel_count, R.ABL_VARIANTS["v3_relabel_only"].envelope_candidates) == (3, 1)


def test_hypervolume_of_a_single_point():
    pt = np.array([[0.2, 0.3, 0.1, 0.5]])
    assert abs(M.hypervolume_exact(pt, np.full(4, 1.2)) - np.prod(1.2 - pt[0])) < 1e-12


def test_crossed_test_accounts_for_the_seed_effect():
    rng = np.random.default_rng(1)
    seed_effect = rng.normal(0.0, 0.05, size=(5, 1))
    D = 0.01 + seed_effect + rng.normal(0.0, 0.01, size=(5, 40))
    crossed = R.crossed_test(D)["p_crossed"]
    naive = R.pair_flip_p(D, n=4000)
    assert crossed > naive, "treating seed-trace pairs as independent must not be more conservative"
    assert R.seed_flip_p(D.mean(axis=1)) >= 2 / 2**5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
