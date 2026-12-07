"""Experiments and re-analyses requested in the first review round.

All parts read the finished paper run (``run_experiments.py``) and, where needed, the
results of ``extra_experiments.py``.  Nothing in the main results is modified: new
results are written to ``<output>/results_<budget>/revision/``.

Parts that run simulations (each can be stopped and restarted; finished units are skipped):

    A  separate ablations of the two training components (scenario BASE_N8):
           v3_envelope_only  envelope target (K = 4), no preference relabeling (M = 0)
           v3_relabel_only   preference relabeling (M = 3), exact-preference target (K = 1)
       (v3_no_relabel_envelope, i.e. K = 1 and M = 0, already exists in the main run)
       -> training: source pre-training + target training, 5 seeds x 2 variants
    B  the eight fixed-preference specialists of BASE_N8 re-evaluated WITH the value-guided
       lookahead (identical inference mechanism as the proposed controller)
       -> evaluation only, uses the stored checkpoints
    C  unclipped delay / energy ratios of every evaluated test trace (all 13 scenarios)
       -> evaluation only, uses the stored checkpoints; also checks that the re-evaluation
          reproduces the stored results exactly
    D  sensitivity of the fault model (BASE_N8): checkpoint bandwidth x restart overhead,
       k = 1, 2, 3 simultaneously failed nodes, event-level downtime
       -> evaluation only, uses the stored checkpoints
    E  (optional) five additional training seeds for the main comparison in BASE_N8
       (and, with --scenarios, in further scenarios) on the SAME test traces
       -> training of the proposed controller, No-TL, the uniform fixed-weight DQN,
          Xu-MODRL (adapted) and evaluation of the heuristics

Analysis (no simulation):

    S  statistics with the trained policy as the unit of replication (crossed seed x trace
       random-effects test, two-way cluster bootstrap, exact seed-level test, effect
       sizes), specialist comparison with matched inference, hypervolume against the
       union of the nine specialists, seen versus interpolated preferences, ranking under
       other preference weights, hypervolume reference-point sensitivity, clipping
       fractions, fault-model sensitivity, training cost including source pre-training.
       Writes <output>/results_<budget>/revision/report/revision_results.xlsx

Usage::

    python revision_experiments.py --output results --part A
    python revision_experiments.py --output results --part B
    python revision_experiments.py --output results --part C            # all 13 scenarios
    python revision_experiments.py --output results --part C --scenarios SC_N32_HOM
    python revision_experiments.py --output results --part D
    python revision_experiments.py --output results --part E            # optional
    python revision_experiments.py --output results --status
    python revision_experiments.py --output results --analyze
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
import warnings
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # Spyder, cell-by-cell
    HERE = Path(os.getcwd())
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("TLFT_TORCH_THREADS", "1")

# -----------------------------------------------------------------------------
# SETTINGS (Spyder users: edit these three lines; the command line overrides them)
# -----------------------------------------------------------------------------
# Folder that CONTAINS the results folder of the paper run ("reviewer_paper" or "results_paper").
MAIN_RESULTS_ROOT = str(HERE / "results")
INPUT_DIR = str(HERE / "data")  # the five .xlsx workload files
BUDGET = "paper"
# -----------------------------------------------------------------------------

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats as sps  # noqa: E402

import extra_experiments as X  # noqa: E402
import tl_ft_pareto_drla as M  # noqa: E402

REVISION_VERSION = "revision-1.0"
ALL_SCENARIOS = (
    "BASE_N8",
    "WL_BOOKINFO",
    "WL_SPARSE30",
    "WL_TOPOLOGY",
    "WL_HEAVY",
    "SC_N16_HOM",
    "SC_N16_HET",
    "SC_N32_HOM",
    "SC_N32_HET",
    "CP_0p05",
    "CP_0p10",
    "CP_0p15",
    "CP_1p00",
)
REF = "full_v3"
MAIN_OTHERS = ["no_tl_v3", "fixed_weight_uniform_v3", "xu_modrl", "k8s", "greedy_latency", "greedy_load", "random"]
OBJ = ["latency_obj", "energy_obj", "load_obj", "availability_loss_obj"]
TEST_METRICS = ["mean_objective"] + OBJ
LABEL = {
    "full_v3": "FT-Pareto-DRLA",
    "no_tl_v3": "No-TL",
    "fixed_weight_uniform_v3": "Fixed-weight DQN (uniform)",
    "xu_modrl": "Xu-MODRL-2026 (adapted)",
    "k8s": "K8s+mask",
    "greedy_latency": "Greedy min-latency",
    "greedy_load": "Greedy least-loaded",
    "random": "Random feasible",
    "v3_no_lookahead": "w/o lookahead",
    "v3_no_relabel_envelope": "w/o relabeling and envelope (K=1, M=0)",
    "v3_envelope_only": "envelope only (K=4, M=0)",
    "v3_relabel_only": "relabeling only (K=1, M=3)",
    "v3_no_nodewise": "HyperNetwork head",
    "v3_early_tl_only": "early-layer transfer only",
    "v3_plus_guided_exploration": "+ guided exploration",
    "v3_plus_marginal_norm": "+ marginal features / objective norm.",
    "v3_strict_selection": "strict checkpoint selection",
    "zs_v3": "Zero-shot from 8 nodes",
    "zs_v3_no_lookahead": "Zero-shot, no lookahead",
}
# ---- part A
ABL_VARIANTS = {
    "v3_envelope_only": dataclasses.replace(M.V3_FULL, relabel_count=0, envelope_candidates=4),
    "v3_relabel_only": dataclasses.replace(M.V3_FULL, relabel_count=3, envelope_candidates=1),
}
# ---- part C
CLIP_LEARNED = {"full_v3": 4, "no_tl_v3": 4, "fixed_weight_uniform_v3": 0}  # method -> eval lookahead
# ---- part D
FAULT_BW_FACTORS = (0.25, 1.0, 4.0)  # x default checkpoint bandwidth (smaller = slower restore)
FAULT_RESTART = (0.02, 0.10, 0.50)  # restart overhead (0.02 = paper)
FAULT_LEARNED = {"full_v3": 4, "no_tl_v3": 4}
FAULT_HEUR = ("k8s", "greedy_latency", "greedy_load")
# ---- part E
EXTRA_SEEDS = (3, 11, 55, 77, 123)
HV_REFS = (1.1, 1.2, 1.5, 2.0)
BOOT = 5000


# =============================================================================
# paths
# =============================================================================
def _main_root() -> Path:
    """Results folder of the paper run: <root>/reviewer_<budget> (Spyder package) or
    <root>/results_<budget> (command-line package); the root itself is accepted as well."""
    base = Path(X.MAIN_RESULTS_ROOT)
    for name in (f"reviewer_{X.BUDGET}", f"results_{X.BUDGET}"):
        if (base / name / "traces").is_dir():
            return base / name
    if (base / "traces").is_dir():
        return base
    return base / f"reviewer_{X.BUDGET}"


def _configure(root: str, data_dir: str, budget: str) -> None:
    X.MAIN_RESULTS_ROOT, X.INPUT_DIR, X.BUDGET = str(Path(root)), str(Path(data_dir)), budget
    # make the helpers of extra_experiments.py use the detected results folder
    X.main_paths = lambda: M._suite_paths(_main_root())

    def _xp():
        root_ = _main_root() / "extra_experiments"
        p = {k: root_ / k for k in ("raw", "markers", "checkpoints", "plots", "report")}
        p.update({"root": root_, "traces": _main_root() / "traces"})
        for k, v in p.items():
            if k != "traces":
                v.mkdir(parents=True, exist_ok=True)
        return p

    X.extra_paths = _xp


def rev_paths() -> Dict[str, Path]:
    root = _main_root() / "revision"
    p = {
        "root": root,
        "raw": root / "raw",
        "markers": root / "markers",
        "checkpoints": root / "checkpoints",
        "plots": root / "plots",
        "report": root / "report",
        "traces": _main_root() / "traces",  # SAME locked trace banks as the main run
    }
    for k, v in p.items():
        if k != "traces":
            v.mkdir(parents=True, exist_ok=True)
    return p


def _append(paths, stem: str, rows: List[Dict]) -> None:
    M._suite_append(paths, f"{stem}.csv", rows)


def _need(files: Sequence[Path]) -> List[str]:
    return [str(f) for f in files if not Path(f).exists()]


def _ckpt(sid: str, method: str, seed: int) -> Path:
    return _main_root() / "checkpoints" / f"{sid}__{method}__seed{seed}_best.pt"


def _load_learned(tgt, cfg, sid, method, seed, fixed_pref=None):
    ck = _ckpt(sid, method, seed)
    if not ck.exists():
        raise FileNotFoundError(f"checkpoint not found: {ck}")
    with M.v2_method(M.V3_FULL):
        return M._agent_from_best_checkpoint(tgt, cfg, ck, use_gnn=True, fixed_preference=fixed_pref)


# =============================================================================
# A. separate ablations of relabeling and envelope target
# =============================================================================
def run_part_a(seeds=None) -> None:
    rp = rev_paths()
    sc, cfg, b, src, tgt, traces = X._setup("BASE_N8")
    for seed in seeds or X._seeds():
        for method, opts in ABL_VARIANTS.items():
            if M._suite_done(rp, f"BASE_N8__{method}__seed{seed}__eval") is not None:
                print(f"  [SKIP] {method} seed={seed} complete", flush=True)
                continue
            print("-" * 78 + f"\n[A] {method} seed={seed}", flush=True)
            agent, info = X._train_with_source(rp, sc, cfg, src, tgt, traces, seed, opts, method)
            agent.eval_lookahead = int(M.V3_FULL.lookahead_k)
            with M.v2_method(opts), X.recovery_mode("preference"):
                X._evaluate(
                    rp, sc, cfg, b, tgt, traces, seed, method, LABEL[method], agent, info, pareto=True, fault=False
                )
            del agent
            gc.collect()


# =============================================================================
# B. specialists with the lookahead
# =============================================================================
def run_part_b(seeds=None) -> None:
    rp = rev_paths()
    sc, cfg, b, src, tgt, traces = X._setup("BASE_N8")
    bank = M.fixed_weight_bank()
    for seed in seeds or X._seeds():
        for i in range(1, len(bank)):
            src_m, method = f"specialist_v3_{i}", f"specialist_v3_{i}_la"
            if M._suite_done(rp, f"BASE_N8__{method}__seed{seed}__eval") is not None:
                continue
            print(f"[B] {method} seed={seed}", flush=True)
            pref = np.asarray(bank[i], dtype=np.float32)
            agent = _load_learned(tgt, cfg, "BASE_N8", src_m, seed, fixed_pref=pref)
            agent.eval_lookahead = int(M.V3_FULL.lookahead_k)
            info = M._suite_done(_main_paths(), f"BASE_N8__{src_m}__seed{seed}__train") or {}
            with M.v2_method(M.V3_FULL):
                M._suite_evaluate_learned(
                    rp, sc, cfg, b, tgt, traces, seed, method, f"Specialist #{i} + lookahead", agent, info,
                    pareto=False, fault=False, eval_pref=pref,
                )
            del agent
            gc.collect()


def _main_paths():
    return M._suite_paths(_main_root())


# =============================================================================
# C. unclipped ratios (all scenarios)
# =============================================================================
def _clip_rows(raw, base) -> List[Dict]:
    out = []
    for r in raw:
        ov = np.asarray(r.get("objective_vector", np.ones(4)), dtype=float).reshape(-1)
        out.append(
            {
                **base,
                "trace_id": r.get("trace_id"),
                "valid": bool(r.get("valid", False)),
                "mean_objective": float(np.mean(ov)),
                "latency_obj": ov[0],
                "energy_obj": ov[1],
                "latency_ratio_unclipped": float(r.get("latency_normalized_unclipped", np.nan)),
                "energy_ratio_unclipped": float(r.get("energy_normalized_unclipped", np.nan)),
                "latency_clipped": bool(r.get("latency_normalization_clipped", False)),
                "energy_clipped": bool(r.get("energy_normalization_clipped", False)),
            }
        )
    return out


def run_part_c(scenarios=ALL_SCENARIOS, seeds=None) -> None:
    rp = rev_paths()
    for sid in scenarios:
        sc, cfg, b, src, tgt, traces = X._setup(sid)
        test = traces["test"]
        for seed in seeds or X._seeds():
            for method in list(CLIP_LEARNED) + list(b.heuristics):
                key = f"{sid}__clip__{method}__seed{seed}"
                if M._suite_done(rp, key) is not None:
                    continue
                print(f"[C] {sid} {method} seed={seed}", flush=True)
                base = {"scenario_id": sid, "method": method, "training_seed": seed}
                if method in CLIP_LEARNED:
                    try:
                        agent = _load_learned(tgt, cfg, sid, method, seed)
                    except FileNotFoundError as exc:
                        warnings.warn(str(exc))
                        continue
                    agent.eval_lookahead = CLIP_LEARNED[method]
                    with M.v2_method(M.V3_FULL):
                        _agg, raw = M.evaluate_agent_on_traces(
                            agent, tgt, cfg, test, M.UNIFORM_PREFERENCE, "full", "reactive_migration"
                        )
                    del agent
                else:
                    _agg, raw = M.evaluate_heuristic_on_traces(tgt, cfg, test, method, seed)
                _append(rp, "clip_traces", _clip_rows(raw, base))
                M._suite_mark(rp, key, {"traces": len(raw)})
                gc.collect()


# =============================================================================
# D. fault-model sensitivity
# =============================================================================
def run_part_d(seeds=None, scenario="BASE_N8") -> None:
    rp = rev_paths()
    sc, cfg0, b, src, tgt, traces = X._setup(scenario)
    ks = [k for k in b.fault_cardinalities if k > 0]
    fsets = {
        k: M._suite_fault_traces(tgt, k, b.fault_sets_per_k, 7000 + M._suite_scenario_seed(scenario)) for k in ks
    }
    for seed in seeds or X._seeds():
        agents = {}
        for m, la in FAULT_LEARNED.items():
            try:
                agents[m] = _load_learned(tgt, cfg0, scenario, m, seed)
                agents[m].eval_lookahead = la
            except FileNotFoundError as exc:
                warnings.warn(str(exc))
        for bwf, rs in product(FAULT_BW_FACTORS, FAULT_RESTART):
            cfg = dataclasses.replace(
                cfg0, checkpoint_bandwidth=cfg0.checkpoint_bandwidth * bwf, checkpoint_restart_overhead=rs
            )
            for k in ks:
                for method in list(agents) + list(FAULT_HEUR):
                    key = f"{scenario}__fault__{method}__bw{bwf}__rs{rs}__k{k}__seed{seed}"
                    if M._suite_done(rp, key) is not None:
                        continue
                    print(f"[D] {method} bw x{bwf} restart {rs} k={k} seed={seed}", flush=True)
                    if method in agents:
                        with M.v2_method(M.V3_FULL):
                            _agg, raw = M.evaluate_agent_on_traces(
                                agents[method], tgt, cfg, fsets[k], M.UNIFORM_PREFERENCE, "full", "reactive_migration"
                            )
                    else:
                        _agg, raw = M.evaluate_heuristic_on_traces(tgt, cfg, fsets[k], method, seed)
                    rows = []
                    for r in raw:
                        ov = np.asarray(r.get("objective_vector", np.ones(4)), dtype=float).reshape(-1)
                        ev = int(r.get("failure_events", 0) or 0)
                        rl = float(r.get("recovery_latency", 0.0) or 0.0)
                        rows.append(
                            {
                                "scenario_id": scenario,
                                "method": method,
                                "training_seed": seed,
                                "bw_factor": bwf,
                                "restart_overhead": rs,
                                "failed_nodes": k,
                                "trace_id": r.get("trace_id"),
                                "valid": bool(r.get("valid", False)),
                                "mean_objective": float(np.mean(ov)),
                                "availability_loss_obj": ov[3],
                                "fault_tolerance": float(r.get("fault_tolerance", np.nan)),
                                "failure_events": ev,
                                "migrated_instances": int(r.get("migrated_instances", 0) or 0),
                                "recovery_latency": rl,
                                "downtime_per_event": rl / ev if ev > 0 else np.nan,
                                "recovery_energy": float(r.get("recovery_energy", 0.0) or 0.0),
                                "workflow_recovery_success": bool(r.get("workflow_recovery_success", False)),
                                "post_failure_completion": bool(r.get("post_failure_workflow_completion", False)),
                            }
                        )
                    _append(rp, "fault_sensitivity", rows)
                    M._suite_mark(rp, key, {"traces": len(rows)})
        del agents
        gc.collect()


# =============================================================================
# E. additional training seeds (optional)
# =============================================================================
def run_part_e(scenarios=("BASE_N8",), seeds=EXTRA_SEEDS) -> None:
    root = _main_root() / "revision" / "extra_seeds"
    paths = M._suite_paths(root)
    paths["traces"] = _main_root() / "traces"  # same test traces as the paper
    base = M.base_config(
        M._suite_find_file(X.INPUT_DIR, M.SUITE_SOURCE), M._suite_find_file(X.INPUT_DIR, M.SUITE_TARGET),
        str(_main_root().parent),
    )
    b = X._budget()
    for sid in scenarios:
        M.run_scenario(
            base, X._scenario(sid), b, paths, seeds=[int(s) for s in seeds], method_set="v3",
            ablation_scenarios=(), specialist_scenarios=(),
        )


# =============================================================================
# status
# =============================================================================
def required_files() -> Dict[str, List[Path]]:
    r = _main_root()
    seeds = X._seeds()
    ck = r / "checkpoints"
    need = {
        "A": [r / "traces" / "BASE_N8" / "target_test.csv"],
        "B": [ck / f"BASE_N8__specialist_v3_{i}__seed{s}_best.pt" for i in range(1, 9) for s in seeds],
        "C": [ck / f"{sid}__{m}__seed{s}_best.pt" for sid in ALL_SCENARIOS for m in CLIP_LEARNED for s in seeds]
        + [r / "traces" / sid / "target_test.csv" for sid in ALL_SCENARIOS],
        "D": [ck / f"BASE_N8__{m}__seed{s}_best.pt" for m in FAULT_LEARNED for s in seeds],
        "S": [r / "raw" / "trace_results", r / "raw" / "seed_results", r / "raw" / "pareto_candidates", r / "markers",
              r / "extra_experiments" / "raw"],
    }
    return need


def check_files() -> bool:
    print(f"\nResults folder of the paper run: {_main_root()}")
    ok = True
    for part, files in required_files().items():
        miss = _need(files)
        print(f"  files for part {part}: {len(files) - len(miss)}/{len(files)} found")
        for m in miss[:12]:
            print(f"      MISSING {m}")
        if len(miss) > 12:
            print(f"      ... and {len(miss) - 12} more")
        ok = ok and not miss
    return ok


def status() -> None:
    check_files()
    rp = rev_paths()
    done = {p.stem for p in rp["markers"].glob("*.json")}
    seeds = X._seeds()
    b = X._budget()
    rows = []
    rows.append(("A", sum(f"BASE_N8__{m}__seed{s}__eval" in done for m in ABL_VARIANTS for s in seeds),
                 len(ABL_VARIANTS) * len(seeds)))
    rows.append(("B", sum(f"BASE_N8__specialist_v3_{i}_la__seed{s}__eval" in done for i in range(1, 9) for s in seeds),
                 8 * len(seeds)))
    meths = list(CLIP_LEARNED) + list(b.heuristics)
    rows.append(("C", sum(f"{sid}__clip__{m}__seed{s}" in done for sid in ALL_SCENARIOS for m in meths for s in seeds),
                 len(ALL_SCENARIOS) * len(meths) * len(seeds)))
    ks = [k for k in b.fault_cardinalities if k > 0]
    dm = list(FAULT_LEARNED) + list(FAULT_HEUR)
    n_d = sum(
        f"BASE_N8__fault__{m}__bw{bw}__rs{rs}__k{k}__seed{s}" in done
        for m in dm for bw in FAULT_BW_FACTORS for rs in FAULT_RESTART for k in ks for s in seeds
    )
    rows.append(("D", n_d, len(dm) * len(FAULT_BW_FACTORS) * len(FAULT_RESTART) * len(ks) * len(seeds)))
    em = _main_root() / "revision" / "extra_seeds" / "markers"
    n_e = len(list(em.glob("*__eval.json"))) if em.exists() else 0
    print(f"\nRevision progress ({rp['root']})")
    for part, n, tot in rows:
        print(f"  part {part}: {n:>4d}/{tot:<4d} {'complete' if n >= tot else ''}")
    print(f"  part E (optional): {n_e} evaluations finished\n")


# =============================================================================
# S. analysis
# =============================================================================
def _read(stem: str, dirs: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        dd = Path(d) / stem
        if not dd.is_dir():
            continue
        for f in sorted(dd.glob("*.jsonl")):
            try:
                frames.append(pd.read_json(f, lines=True))
            except ValueError:
                rows = []
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rows.append(json.loads(line))
                        except Exception:
                            pass
                if rows:
                    frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _dedupe(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df
    keys = [k for k in keys if k in df.columns]
    return df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def _raw_dirs() -> List[Path]:
    r = _main_root()
    return [r / "raw", r / "extra_experiments" / "raw", r / "revision" / "raw", r / "revision" / "extra_seeds" / "raw"]


# ---------------------------------------------------------------- statistics core
def crossed_test(D: np.ndarray) -> Dict:
    """Paired differences D[seed, trace] -> inference with crossed random effects.

    Model: d_st = mu + a_s + b_t + e_st with independent seed effects a_s (variation between
    trained policies), trace effects b_t (the same failure trace is reused by every seed and
    method) and residuals.  Balanced method-of-moments estimate:
        Var(mean) = (MS_seed + MS_trace - MS_res) / (S T)
    with a Satterthwaite approximation of the degrees of freedom (two-way clustered inference).
    """
    S, T = D.shape
    m = float(D.mean())
    rs, ct = D.mean(axis=1), D.mean(axis=0)
    ms_s = T * float(((rs - m) ** 2).sum()) / max(S - 1, 1)
    ms_t = S * float(((ct - m) ** 2).sum()) / max(T - 1, 1)
    res = D - rs[:, None] - ct[None, :] + m
    ms_e = float((res**2).sum()) / max((S - 1) * (T - 1), 1)
    num = max(ms_s + ms_t - ms_e, ms_s, 1e-30)  # never below the pure seed-level variance
    var = num / (S * T)
    den = ms_s**2 / max(S - 1, 1) + ms_t**2 / max(T - 1, 1) + ms_e**2 / max((S - 1) * (T - 1), 1)
    df = max(1.0, min(num**2 / max(den, 1e-300), S * T - 1.0))
    se = float(np.sqrt(var))
    tval = m / se if se > 0 else np.inf * np.sign(m)
    p = float(2 * sps.t.sf(abs(tval), df)) if np.isfinite(tval) else 0.0
    q = float(sps.t.ppf(0.975, df))
    var_s = max((ms_s - ms_e) / T, 0.0)
    var_t = max((ms_t - ms_e) / S, 0.0)
    tot = var_s + var_t + ms_e
    return {
        "diff": m,
        "se_crossed": se,
        "df": df,
        "ci_lo": m - q * se,
        "ci_hi": m + q * se,
        "p_crossed": p,
        "share_var_seed": var_s / tot if tot > 0 else np.nan,
        "share_var_trace": var_t / tot if tot > 0 else np.nan,
        "share_var_resid": ms_e / tot if tot > 0 else np.nan,
    }


def seed_flip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip test on the S seed-level mean differences."""
    d = np.asarray(d, float)
    S = len(d)
    obs = abs(d.mean())
    signs = np.array(list(product((-1.0, 1.0), repeat=S)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))


def pair_flip_p(D: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """Original analysis of the paper: sign flips of the S*T pairs treated as exchangeable."""
    x = D.reshape(-1)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    sims = np.abs((rng.choice((-1.0, 1.0), size=(n, x.size)) * x).mean(axis=1))
    return float((1 + np.sum(sims >= obs - 1e-12)) / (n + 1))


def boot_ci(D: np.ndarray, n: int = BOOT, seed: int = 0) -> Tuple[float, float]:
    """Two-way cluster bootstrap: seeds and traces resampled independently."""
    S, T = D.shape
    rng = np.random.default_rng(seed)
    si = rng.integers(0, S, size=(n, S))
    ti = rng.integers(0, T, size=(n, T))
    est = np.empty(n)
    for i in range(n):
        est[i] = D[np.ix_(si[i], ti[i])].mean()
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if not len(idx):
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def _matrix(tr: pd.DataFrame, sid: str, method: str, metric: str) -> pd.DataFrame:
    d = tr[(tr.scenario_id == sid) & (tr.method == method)]
    if d.empty or metric not in d:
        return pd.DataFrame()
    return d.pivot_table(index="training_seed", columns="trace_id", values=metric, aggfunc="mean")


def compare(tr: pd.DataFrame, sid: str, ref: str, other: str, metric: str, family: str) -> Optional[Dict]:
    A, B = _matrix(tr, sid, ref, metric), _matrix(tr, sid, other, metric)
    if A.empty or B.empty:
        return None
    seeds = sorted(set(A.index) & set(B.index))
    cols = sorted(set(A.columns) & set(B.columns))
    if len(seeds) < 2 or len(cols) < 2:
        return None
    A, B = A.loc[seeds, cols], B.loc[seeds, cols]
    keep = A.notna().all(axis=0) & B.notna().all(axis=0)
    A, B = A.loc[:, keep].to_numpy(float), B.loc[:, keep].to_numpy(float)
    D = B - A  # > 0: the reference (proposed) method is better (all metrics lower-is-better)
    ct = crossed_test(D)
    lo, hi = boot_ci(D)
    ds = D.mean(axis=1)
    sd = ds.std(ddof=1)
    ref_mean = float(A.mean())
    return {
        "family": family,
        "scenario_id": sid,
        "metric": metric,
        "reference": ref,
        "method": other,
        "label": LABEL.get(other, other),
        "n_seeds": D.shape[0],
        "n_traces": D.shape[1],
        "ref_mean": ref_mean,
        "method_mean": float(B.mean()),
        "diff_method_minus_ref": ct["diff"],
        "rel_diff_pct_of_ref": 100.0 * ct["diff"] / ref_mean if ref_mean else np.nan,
        "ci95_crossed_lo": ct["ci_lo"],
        "ci95_crossed_hi": ct["ci_hi"],
        "ci95_boot2way_lo": lo,
        "ci95_boot2way_hi": hi,
        "df_satterthwaite": ct["df"],
        "p_crossed": ct["p_crossed"],
        "p_seed_exact": seed_flip_p(ds),
        "p_pairs_original": pair_flip_p(D),
        "effect_dz_seed": float(ds.mean() / sd) if sd > 0 else np.nan,
        "seeds_ref_better": int((ds > 0).sum()),
        "share_var_seed": ct["share_var_seed"],
        "share_var_trace": ct["share_var_trace"],
        "share_var_resid": ct["share_var_resid"],
    }


def _test_table(tr, scenarios, ref, others, family, metrics=TEST_METRICS) -> pd.DataFrame:
    rows = []
    for sid in scenarios:
        for metric in metrics:
            block = [r for r in (compare(tr, sid, ref, o, metric, family) for o in others) if r]
            for col in ("p_crossed", "p_seed_exact", "p_pairs_original"):
                h = holm([r[col] for r in block])
                for r, v in zip(block, h):
                    r[col.replace("p_", "holm_")] = v
            rows += block
    return pd.DataFrame(rows)


def _sig_counts(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    d = t[t.metric == "mean_objective"]
    out = []
    for m, g in d.groupby("method", sort=False):
        out.append(
            {
                "method": m,
                "label": LABEL.get(m, m),
                "scenarios": len(g),
                "proposed_better_original_pairs": int(((g.holm_pairs_original < 0.05) & (g.diff_method_minus_ref > 0)).sum()),
                "proposed_better_crossed": int(((g.holm_crossed < 0.05) & (g.diff_method_minus_ref > 0)).sum()),
                "proposed_better_ci_boot_excludes_0": int((g.ci95_boot2way_lo > 0).sum()),
                "method_better_crossed": int(((g.holm_crossed < 0.05) & (g.diff_method_minus_ref < 0)).sum()),
                "proposed_better_in_all_seeds": int((g.seeds_ref_better == g.n_seeds).sum()),
                "median_rel_diff_pct": float(g.rel_diff_pct_of_ref.median()),
            }
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------- preference analyses
def _wkey(w) -> Tuple:
    return tuple(np.round(np.asarray(w, float) / max(float(np.sum(w)), 1e-12), 3).tolist())


def _bank_keys():
    return [_wkey(p) for p in M.fixed_weight_bank()]


def _cand_vectors(pc: pd.DataFrame, sid: str, method: str) -> pd.DataFrame:
    d = pc[(pc.scenario_id == sid) & (pc.method == method)].copy()
    if d.empty:
        return d
    d["wkey"] = [_wkey(r) for r in d[["w_latency", "w_energy", "w_load", "w_fault_tolerance"]].to_numpy(float)]
    d["complete"] = d["valid_rate"].astype(float) >= 1.0 - 1e-12
    return d


def _point(sr: pd.DataFrame, sid: str, method: str, seed: int) -> Optional[np.ndarray]:
    d = sr[(sr.scenario_id == sid) & (sr.method == method) & (sr.training_seed == seed)]
    if d.empty or float(d.iloc[-1].get("valid_rate", 0)) < 1.0 - 1e-12:
        return None
    return d.iloc[-1][OBJ].to_numpy(float)


def specialist_analysis(sr, pc) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sid = "BASE_N8"
    bank = M.fixed_weight_bank()
    bk = _bank_keys()
    spec_g = ["fixed_weight_uniform_v3"] + [f"specialist_v3_{i}" for i in range(1, 9)]
    spec_l = ["fixed_weight_uniform_v3_la"] + [f"specialist_v3_{i}_la" for i in range(1, 9)]
    prop = {"lookahead": _cand_vectors(pc, sid, REF), "greedy": _cand_vectors(pc, sid, "v3_no_lookahead")}
    seeds = sorted(
        set(sr[(sr.scenario_id == sid) & (sr.method == REF)].training_seed)
        & set(sr[(sr.scenario_id == sid) & (sr.method == "specialist_v3_1")].training_seed)
    )
    rows, hv_rows = [], []
    for seed in seeds:
        pts = {"greedy": [], "lookahead": []}
        for i, w in enumerate(bank):
            for mode, sm in (("greedy", spec_g[i]), ("lookahead", spec_l[i])):
                f_s = _point(sr, sid, sm, seed)
                pv = prop[mode]
                pr = pv[(pv.training_seed == seed) & (pv.wkey == bk[i])] if not pv.empty else pv
                f_p = pr.iloc[-1][OBJ].to_numpy(float) if len(pr) and bool(pr.iloc[-1]["complete"]) else None
                if f_s is not None:
                    pts[mode].append(f_s)
                rows.append(
                    {
                        "seed": seed,
                        "pref_index": i,
                        "preference": " ".join(f"{x:.2f}" for x in w),
                        "inference": mode,
                        "single_policy_cost": float(np.dot(w, f_p)) if f_p is not None else np.nan,
                        "specialist_cost": float(np.dot(w, f_s)) if f_s is not None else np.nan,
                    }
                )
        for mode in ("greedy", "lookahead"):
            pv = prop[mode]
            if pv.empty:
                continue
            ps = pv[(pv.training_seed == seed) & pv.complete]
            sweep = ps[OBJ].to_numpy(float)
            nine = ps[ps.wkey.isin(bk)][OBJ].to_numpy(float)
            sp = np.asarray(pts[mode]).reshape(-1, 4)
            for ref in HV_REFS:
                hv_rows.append(
                    {
                        "seed": seed,
                        "inference": mode,
                        "hv_reference": ref,
                        "single_policy_60_sweep": _hv(sweep, ref),
                        "single_policy_9_bank_prefs": _hv(nine, ref),
                        "union_of_9_specialists": _hv(sp, ref),
                        "specialists_available": len(sp),
                    }
                )
    det = pd.DataFrame(rows)
    if det.empty:
        return det, det, pd.DataFrame(hv_rows)
    det["gap_pct"] = 100.0 * (det.single_policy_cost - det.specialist_cost) / det.specialist_cost
    summ = []
    for (i, mode), g in det.groupby(["pref_index", "inference"]):
        g = g.dropna(subset=["single_policy_cost", "specialist_cost"])
        if g.empty:
            continue
        d = (g.single_policy_cost - g.specialist_cost).to_numpy()
        summ.append(
            {
                "pref_index": i,
                "preference": g.preference.iloc[0],
                "inference": mode,
                "seeds": len(g),
                "single_policy_mean": g.single_policy_cost.mean(),
                "specialist_mean": g.specialist_cost.mean(),
                "gap_pct_of_means": 100.0 * (g.single_policy_cost.mean() / g.specialist_cost.mean() - 1.0),
                "p_seed_exact": seed_flip_p(d) if len(d) > 1 else np.nan,
                "seeds_single_better": int((d < 0).sum()),
            }
        )
    return det, pd.DataFrame(summ), pd.DataFrame(hv_rows)


def _hv(pts, ref) -> float:
    pts = np.asarray(pts, float).reshape(-1, 4)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return 0.0
    pts = np.minimum(pts, ref)  # a point beyond the reference contributes nothing
    nd = pts[M.nondominated_indices(pts)]
    return float(M.hypervolume_exact(nd, np.full(4, float(ref))))


def interpolation_analysis(sr, pc) -> pd.DataFrame:
    """Single policy at the 9 training-core preferences versus the other sweep preferences.

    Reference at every preference w: the best of the nine fixed-preference specialists for that
    w (lower envelope min_j w.f_j), i.e. what a library of nine retrained policies achieves.
    """
    sid = "BASE_N8"
    bank = np.asarray(M.fixed_weight_bank(), float)
    bk = set(_bank_keys())
    out = []
    for mode, pm, specs in (
        ("lookahead", REF, ["fixed_weight_uniform_v3_la"] + [f"specialist_v3_{i}_la" for i in range(1, 9)]),
        ("greedy", "v3_no_lookahead", ["fixed_weight_uniform_v3"] + [f"specialist_v3_{i}" for i in range(1, 9)]),
    ):
        pv = _cand_vectors(pc, sid, pm)
        if pv.empty:
            continue
        for seed, g in pv.groupby("training_seed"):
            F = [p for p in (_point(sr, sid, s, seed) for s in specs) if p is not None]
            if len(F) < 9:
                continue
            F = np.asarray(F)
            for _, r in g[g.complete].iterrows():
                w = r[["w_latency", "w_energy", "w_load", "w_fault_tolerance"]].to_numpy(float)
                w = w / w.sum()
                c = float(np.dot(w, r[OBJ].to_numpy(float)))
                env = float(np.min(F @ w))
                out.append(
                    {
                        "inference": mode,
                        "seed": seed,
                        "preference_id": r["preference_id"],
                        "w": " ".join(f"{x:.3f}" for x in w),
                        "training_core_preference": r["wkey"] in bk,
                        "l1_distance_to_nearest_core": float(np.min(np.abs(bank - w).sum(axis=1))),
                        "single_policy_cost": c,
                        "best_specialist_cost": env,
                        "gap_pct": 100.0 * (c / env - 1.0),
                    }
                )
    return pd.DataFrame(out)


def weight_ranking(sr, pc) -> pd.DataFrame:
    """Rank of every general method when the balanced weights are replaced by each of the nine
    pre-registered preference vectors.  Steerable methods are queried at that preference,
    non-steerable methods keep their (only) operating point."""
    bank = M.fixed_weight_bank()
    bk = _bank_keys()
    methods = [REF] + [m for m in MAIN_OTHERS if m != "fixed_weight_uniform_v3"]
    rows = []
    for sid in ALL_SCENARIOS:
        pvs = {m: _cand_vectors(pc, sid, m) for m in (REF, "no_tl_v3")}
        seeds = sorted(set(sr[(sr.scenario_id == sid) & (sr.method == REF)].training_seed))
        for i, w in enumerate(bank):
            cost = {}
            for m in methods:
                vals = []
                for seed in seeds:
                    if m in pvs and not pvs[m].empty:
                        q = pvs[m][(pvs[m].training_seed == seed) & (pvs[m].wkey == bk[i]) & pvs[m].complete]
                        f = q.iloc[-1][OBJ].to_numpy(float) if len(q) else None
                    else:
                        f = _point(sr, sid, m, seed)
                    if f is not None:
                        vals.append(float(np.dot(w, f)))
                cost[m] = np.mean(vals) if vals else np.nan
            order = pd.Series(cost).rank(method="min")
            for m in methods:
                rows.append(
                    {
                        "scenario_id": sid,
                        "pref_index": i,
                        "preference": " ".join(f"{x:.2f}" for x in w),
                        "method": m,
                        "label": LABEL.get(m, m),
                        "scalarized_cost": cost[m],
                        "rank": order[m],
                    }
                )
    return pd.DataFrame(rows)


def hv_reference_sensitivity(sr, pc) -> pd.DataFrame:
    rows = []
    general = [REF] + [m for m in MAIN_OTHERS if m != "fixed_weight_uniform_v3"]
    for sid in ALL_SCENARIOS:
        for m in general:
            pv = _cand_vectors(pc, sid, m)
            seeds = sorted(set(sr[(sr.scenario_id == sid) & (sr.method == m)].training_seed))
            for ref in HV_REFS:
                hv = []
                for seed in seeds:
                    if not pv.empty:
                        pts = pv[(pv.training_seed == seed) & pv.complete][OBJ].to_numpy(float)
                    else:
                        p = _point(sr, sid, m, seed)
                        pts = np.empty((0, 4)) if p is None else p[None, :]
                    hv.append(_hv(pts, ref))
                if hv:
                    rows.append(
                        {
                            "scenario_id": sid,
                            "method": m,
                            "label": LABEL.get(m, m),
                            "hv_reference": ref,
                            "hv_mean": float(np.mean(hv)),
                            "hv_normalized": float(np.mean(hv)) / ref**4,
                            "seeds": len(hv),
                        }
                    )
    d = pd.DataFrame(rows)
    if not d.empty:
        d["rank"] = d.groupby(["scenario_id", "hv_reference"]).hv_mean.rank(ascending=False, method="min")
    return d


# ---------------------------------------------------------------- other summaries
def clip_summary(ct: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    if ct.empty:
        return ct
    rows = []
    for (sid, m), g in ct.groupby(["scenario_id", "method"], sort=False):
        v = g[g.valid]
        stored = tr[(tr.scenario_id == sid) & (tr.method == m)][["training_seed", "trace_id", "mean_objective"]]
        mg = g.merge(stored, on=["training_seed", "trace_id"], suffixes=("", "_stored"))
        rows.append(
            {
                "scenario_id": sid,
                "method": m,
                "label": LABEL.get(m, m),
                "traces": len(g),
                "valid_traces": len(v),
                "latency_clip_fraction": float(v.latency_clipped.mean()) if len(v) else np.nan,
                "energy_clip_fraction": float(v.energy_clipped.mean()) if len(v) else np.nan,
                "latency_ratio_p50": float(v.latency_ratio_unclipped.median()) if len(v) else np.nan,
                "latency_ratio_p95": float(v.latency_ratio_unclipped.quantile(0.95)) if len(v) else np.nan,
                "latency_ratio_max": float(v.latency_ratio_unclipped.max()) if len(v) else np.nan,
                "energy_ratio_p50": float(v.energy_ratio_unclipped.median()) if len(v) else np.nan,
                "energy_ratio_p95": float(v.energy_ratio_unclipped.quantile(0.95)) if len(v) else np.nan,
                "energy_ratio_max": float(v.energy_ratio_unclipped.max()) if len(v) else np.nan,
                "matched_with_stored": len(mg),
                "max_abs_dev_from_stored": float((mg.mean_objective - mg.mean_objective_stored).abs().max())
                if len(mg) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def fault_summary(fs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if fs.empty:
        return fs, fs
    keys = ["bw_factor", "restart_overhead", "failed_nodes", "method"]
    agg = (
        fs.groupby(keys, sort=False)
        .agg(
            traces=("trace_id", "size"),
            fault_tolerance=("fault_tolerance", "mean"),
            resilience_obj=("availability_loss_obj", "mean"),
            mean_objective=("mean_objective", "mean"),
            workflow_recovery_success=("workflow_recovery_success", "mean"),
            post_failure_completion=("post_failure_completion", "mean"),
            downtime_per_event_mean=("downtime_per_event", "mean"),
            downtime_per_event_p50=("downtime_per_event", "median"),
            downtime_per_event_p95=("downtime_per_event", lambda x: x.quantile(0.95)),
            migrated_instances=("migrated_instances", "mean"),
            recovery_energy=("recovery_energy", "mean"),
        )
        .reset_index()
    )
    agg["label"] = agg.method.map(lambda m: LABEL.get(m, m))
    tests = []
    for (bw, rs, k), g in fs.groupby(["bw_factor", "restart_overhead", "failed_nodes"]):
        g = g.assign(scenario_id="F")
        block = []
        for other in [m for m in g.method.unique() if m != REF]:
            for metric in ("availability_loss_obj", "downtime_per_event"):
                r = compare(g, "F", REF, other, metric, "fault")
                if r:
                    r.update({"bw_factor": bw, "restart_overhead": rs, "failed_nodes": k})
                    block.append(r)
        h = holm([r["p_crossed"] for r in block])
        for r, v in zip(block, h):
            r["holm_crossed"] = v
        tests += block
    t = pd.DataFrame(tests)
    if not t.empty:
        t = t.drop(columns=["scenario_id", "family"])
    return agg, t


def training_cost() -> pd.DataFrame:
    rows = []
    for mk_dir in (_main_root() / "markers", _main_root() / "revision" / "markers"):
        if not mk_dir.is_dir():
            continue
        for f in mk_dir.glob("*__train.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            key = f.stem[: -len("__train")]
            parts = key.split("__")
            rows.append(
                {
                    "run_key": key,
                    "kind": "source" if "source" in key else "target",
                    "scenario_or_source": parts[0],
                    "method_or_tag": parts[1] if len(parts) > 2 else "",
                    "seed": parts[-1].replace("seed", ""),
                    "train_runtime_h": float(d.get("train_runtime_sec", np.nan)) / 3600.0,
                    "best_episode": d.get("best_episode", np.nan),
                }
            )
    return pd.DataFrame(rows)


def _autofit(ws) -> None:
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 48)


def analyze() -> Path:
    rp = rev_paths()
    dirs = _raw_dirs()
    tr = _dedupe(_read("trace_results", dirs), ["scenario_id", "method", "training_seed", "trace_id"])
    sr = _dedupe(_read("seed_results", dirs), ["scenario_id", "method", "training_seed"])
    pc = _dedupe(
        _read("pareto_candidates", dirs), ["scenario_id", "method", "training_seed", "preference_id"]
    )
    ct = _dedupe(_read("clip_traces", dirs), ["scenario_id", "method", "training_seed", "trace_id"])
    fs = _dedupe(
        _read("fault_sensitivity", dirs),
        ["method", "training_seed", "bw_factor", "restart_overhead", "failed_nodes", "trace_id"],
    )
    if tr.empty:
        raise SystemExit(f"No trace results found in {dirs[0]}. Check --output.")
    # zero-shot: same scenario, separate family
    sheets: Dict[str, pd.DataFrame] = {}
    main = _test_table(tr, [s for s in ALL_SCENARIOS if s in set(tr.scenario_id)], REF, MAIN_OTHERS, "main")
    sheets["Main_tests"] = main
    sheets["Significance_counts"] = _sig_counts(main)
    if not main.empty:
        vc = main[main.metric == "mean_objective"][
            ["scenario_id", "method", "share_var_seed", "share_var_trace", "share_var_resid"]
        ]
        sheets["Variance_components"] = vc
    abl_methods = [m for m in sorted(set(tr[tr.scenario_id == "BASE_N8"].method)) if m.startswith("v3_")]
    sheets["Ablation_tests"] = _test_table(tr, ["BASE_N8"], REF, abl_methods, "ablation", ["mean_objective"])
    pref_abl = [m for m in sorted(set(tr.method)) if m.startswith("abl_")]
    if pref_abl:
        sheets["PrefAblation_tests"] = _test_table(
            tr, ["BASE_N8"], "full_v3_ref", pref_abl, "preference ablation", ["mean_objective", "load_obj", "energy_obj"]
        )
    if "zs_v3" in set(tr.method):
        zs = [s for s in X.ZS_SCENARIOS_ALL if s in set(tr.scenario_id)]
        sheets["ZeroShot_tests"] = _test_table(
            tr, zs, "zs_v3", ["full_v3", "no_tl_v3", "xu_modrl", "k8s", "greedy_latency", "greedy_load", "random"],
            "zero-shot", ["mean_objective"],
        )
    det, summ, hv = specialist_analysis(sr, pc)
    sheets["Specialist_matched"] = summ
    sheets["Specialist_detail"] = det
    sheets["HV_vs_specialists"] = (
        hv.groupby(["inference", "hv_reference"]).mean(numeric_only=True).reset_index().drop(columns=["seed"])
        if not hv.empty else hv
    )
    it = interpolation_analysis(sr, pc)
    sheets["Interpolation_detail"] = it
    if not it.empty:
        sheets["Interpolation"] = (
            it.groupby(["inference", "training_core_preference"])
            .agg(
                preferences=("preference_id", "nunique"),
                gap_pct_mean=("gap_pct", "mean"),
                gap_pct_median=("gap_pct", "median"),
                share_within_10pct=("gap_pct", lambda x: float((x <= 10).mean())),
                l1_dist_mean=("l1_distance_to_nearest_core", "mean"),
            )
            .reset_index()
        )
    wr = weight_ranking(sr, pc)
    sheets["Weight_ranking"] = wr
    if not wr.empty:
        sheets["Weight_ranking_summary"] = (
            wr.groupby(["method", "label"])
            .agg(mean_rank=("rank", "mean"), first_places=("rank", lambda x: int((x == 1).sum())), cases=("rank", "size"))
            .reset_index()
            .sort_values("mean_rank")
        )
    sheets["HV_reference_sens"] = hv_reference_sensitivity(sr, pc)
    sheets["Clipping"] = clip_summary(ct, tr)
    fa, ft = fault_summary(fs)
    sheets["Fault_sensitivity"] = fa
    sheets["Fault_tests"] = ft
    sheets["Training_cost"] = training_cost()
    out = rp["report"] / "revision_results.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        info = pd.DataFrame(
            {
                "item": [
                    "version", "results folder", "main tests: unit of replication",
                    "p_crossed", "p_seed_exact", "p_pairs_original", "ci95_boot2way", "effect_dz_seed",
                    "sign convention",
                ],
                "value": [
                    REVISION_VERSION, str(_main_root()),
                    "trained policy (seed); traces are a crossed random factor",
                    "crossed seed x trace random-effects test, Satterthwaite df (two-way clustered)",
                    "exact sign-flip test over the seed-level mean differences (smallest possible p = 2/2^S)",
                    "test of the submitted paper: sign flips of all seed-trace pairs (for comparison only)",
                    "two-way cluster bootstrap, seeds and traces resampled independently, 5000 draws",
                    "mean seed-level difference / its standard deviation",
                    "diff = method - reference; all metrics lower-is-better, positive = reference better",
                ],
            }
        )
        info.to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            if df is None or df.empty:
                pd.DataFrame({"note": ["no data yet (run the corresponding part)"]}).to_excel(
                    xw, sheet_name=name[:31], index=False
                )
            else:
                df.round(6).to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            _autofit(ws)
    print(f"Report written: {out}")
    for name in ("Significance_counts", "Specialist_matched", "Clipping"):
        if name in sheets and not sheets[name].empty:
            print(f"\n{name}\n" + sheets[name].head(20).to_string(index=False))
    return out


# =============================================================================
# CLI
# =============================================================================
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Revision experiments", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--output", default=MAIN_RESULTS_ROOT, help="folder that contains reviewer_paper / results_paper")
    p.add_argument("--data-dir", default=INPUT_DIR if Path(INPUT_DIR).is_dir() else str(HERE / "data"))
    p.add_argument("--budget", default=BUDGET)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--part", choices=list("ABCDE"))
    g.add_argument("--status", action="store_true", help="check the required files and show the progress")
    g.add_argument("--analyze", action="store_true")
    p.add_argument("--scenarios", default="", help="comma-separated scenario ids (parts C and E)")
    p.add_argument("--seeds", default="", help="comma-separated seeds (default: the seeds of the budget)")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    _configure(str(Path(a.output).resolve()), str(Path(a.data_dir).resolve()), a.budget)
    torch.set_num_threads(max(1, a.threads))
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] or None
    scen = [s.strip() for s in a.scenarios.split(",") if s.strip()]
    if not (_main_root() / "traces").is_dir():
        print(f"ERROR: no results of the paper run found under {Path(a.output)}.\n"
              f"       MAIN_RESULTS_ROOT (or --output) must be the folder that contains "
              f"'reviewer_{a.budget}' (with the subfolders traces, checkpoints, raw, markers).")
        return 2
    t0 = time.time()
    if a.status:
        status()
        return 0
    if a.analyze:
        analyze()
        return 0
    if a.part == "A":
        run_part_a(seeds)
    elif a.part == "B":
        run_part_b(seeds)
    elif a.part == "C":
        run_part_c(scen or ALL_SCENARIOS, seeds)
    elif a.part == "D":
        run_part_d(seeds)
    elif a.part == "E":
        run_part_e(scen or ("BASE_N8",), seeds or EXTRA_SEEDS)
    print(f"\nPart {a.part} finished in {(time.time() - t0) / 3600:.2f} h")
    return 0


def run_part(part: str, scenarios: str = "", seeds: str = "") -> None:
    """Entry point for the run_rev_*.py files (Spyder)."""
    args = ["--output", MAIN_RESULTS_ROOT, "--data-dir", INPUT_DIR, "--budget", BUDGET]
    if part == "status":
        args.append("--status")
    elif part == "analyze":
        args.append("--analyze")
    else:
        args += ["--part", part]
    if scenarios:
        args += ["--scenarios", scenarios]
    if seeds:
        args += ["--seeds", seeds]
    main(args)


if __name__ == "__main__":
    raise SystemExit(main())
