"""Two-stage nail-driving optimization: parallel grid sweep + GP Bayesian refinement."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, qmc

from sim import HammerConfig, NailParams, PlankConfig, simulate_nail_drive

# Deterministic RNG seed for reproducibility
DEFAULT_SEED: int = 42

# Stage 1 grid search space (3 * 4 * 5 * 3 * 5 * 4 = 3,600 trials)
GRID_SHANK_TYPES: tuple[str, ...] = ("smooth", "ring-shank", "spiral-shank")
GRID_LENGTH_MM: tuple[float, ...] = (45.0, 50.0, 60.0, 75.0)
GRID_SHANK_DIAMETER_MM: tuple[float, ...] = (2.0, 2.6, 3.2, 3.8, 4.6)
GRID_HEAD_DIAMETER_MM: tuple[float, ...] = (5.5, 7.5, 9.5)
GRID_STRIKE_ANGLE_DEG: tuple[float, ...] = (75.0, 80.0, 85.0, 88.0, 90.0)
GRID_HAMMER_OFFSET_MM: tuple[float, ...] = (0.0, 1.0, 2.0, 3.5)

# Stage 2 continuous refinement bounds (80 evaluations per shank type = 240 trials)
CONTINUOUS_PARAM_NAMES: tuple[str, ...] = (
    "length_mm",
    "shank_diameter_mm",
    "head_diameter_mm",
    "strike_angle_deg",
    "hammer_offset_mm",
)
CONTINUOUS_BOUNDS: np.ndarray = np.array(
    [
        [48.0, 75.0],   # length_mm
        [2.2, 4.6],     # shank_diameter_mm
        [5.0, 10.5],    # head_diameter_mm
        [75.0, 90.0],   # strike_angle_deg
        [0.0, 4.0],     # hammer_offset_mm
    ],
    dtype=float,
)
REFINED_EVALS_PER_SHANK: int = 80

# Exact output CSV column ordering (27 columns)
OUTPUT_COLUMNS: tuple[str, ...] = (
    "trial_id",
    "stage",
    "shank_type",
    "length_mm",
    "shank_diameter_mm",
    "head_diameter_mm",
    "strike_angle_deg",
    "hammer_offset_mm",
    "total_hits",
    "hits_to_full_penetration",
    "final_depth_mm",
    "full_penetration",
    "flush_driven",
    "bent",
    "buckled",
    "wood_split",
    "max_bend_deg",
    "max_buckling_ratio",
    "max_yield_ratio",
    "max_split_index",
    "total_energy_j",
    "failure_reason",
    "penetration_score",
    "integrity_score",
    "efficiency_score",
    "margin_score",
    "score",
)


def _evaluate_param_tuple(
    param_tuple: tuple[str, float, float, float, float, float],
    stage: str,
) -> dict:
    """Evaluate a single parameter tuple and return a flat summary dict."""
    shank_type, length_mm, shank_d_mm, head_d_mm, strike_angle_deg, offset_mm = param_tuple
    params = NailParams(
        shank_type=shank_type,
        length_mm=float(length_mm),
        shank_diameter_mm=float(shank_d_mm),
        head_diameter_mm=float(head_d_mm),
        strike_angle_deg=float(strike_angle_deg),
        hammer_offset_mm=float(offset_mm),
    )
    res = simulate_nail_drive(params, plank=PlankConfig(), hammer=HammerConfig())
    summary = res.to_summary_dict()
    summary["stage"] = stage
    return summary


def evaluate_chunk(
    args: tuple[list[tuple[str, float, float, float, float, float]], str]
) -> list[dict]:
    """Top-level picklable worker function to evaluate a batch of nail parameter tuples."""
    chunk, stage = args
    plank = PlankConfig()
    hammer = HammerConfig()
    results: list[dict] = []
    for shank_type, length_mm, shank_d_mm, head_d_mm, strike_angle_deg, offset_mm in chunk:
        params = NailParams(
            shank_type=shank_type,
            length_mm=float(length_mm),
            shank_diameter_mm=float(shank_d_mm),
            head_diameter_mm=float(head_d_mm),
            strike_angle_deg=float(strike_angle_deg),
            hammer_offset_mm=float(offset_mm),
        )
        summary = simulate_nail_drive(params, plank=plank, hammer=hammer).to_summary_dict()
        summary["stage"] = stage
        results.append(summary)
    return results


def _build_grid_tuples() -> list[tuple[str, float, float, float, float, float]]:
    """Generate the full Stage 1 Cartesian product of parameter tuples (3,600 trials)."""
    return list(
        product(
            GRID_SHANK_TYPES,
            GRID_LENGTH_MM,
            GRID_SHANK_DIAMETER_MM,
            GRID_HEAD_DIAMETER_MM,
            GRID_STRIKE_ANGLE_DEG,
            GRID_HAMMER_OFFSET_MM,
        )
    )


def _chunk_list(
    items: list[tuple[str, float, float, float, float, float]],
    chunk_size: int,
) -> list[list[tuple[str, float, float, float, float, float]]]:
    """Split a list into contiguous chunks of at most chunk_size elements."""
    size = max(1, int(chunk_size))
    return [items[i : i + size] for i in range(0, len(items), size)]


def _run_stage1_grid(max_workers: Optional[int] = None) -> list[dict]:
    """Run Stage 1 parallel grid sweep using ProcessPoolExecutor with safe fallback."""
    grid_tuples = _build_grid_tuples()
    cpu_count = os.cpu_count() or 2
    n_workers = max(1, int(max_workers)) if max_workers is not None else max(1, cpu_count)

    # Batch chunks for low IPC overhead and balanced scheduling
    chunk_size = max(32, math.ceil(len(grid_tuples) / (n_workers * 6)))
    chunks = _chunk_list(grid_tuples, chunk_size)
    tasks = [(chunk, "grid") for chunk in chunks]

    if n_workers == 1:
        rows: list[dict] = []
        for task in tasks:
            rows.extend(evaluate_chunk(task))
        return rows

    try:
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for chunk_results in executor.map(evaluate_chunk, tasks):
                rows.extend(chunk_results)
        return rows
    except (RuntimeError, PermissionError, OSError):
        # Fallback if spawned outside __main__ guard or pool creation is restricted
        rows = []
        for task in tasks:
            rows.extend(evaluate_chunk(task))
        return rows


def _normalize_x(x: np.ndarray, bounds: np.ndarray = CONTINUOUS_BOUNDS) -> np.ndarray:
    """Map continuous parameter matrix (n, d) to [0, 1]^d."""
    low = bounds[:, 0]
    span = bounds[:, 1] - low
    return np.clip((x - low) / span, 0.0, 1.0)


def _denormalize_x(u: np.ndarray, bounds: np.ndarray = CONTINUOUS_BOUNDS) -> np.ndarray:
    """Map normalized matrix (n, d) in [0, 1]^d back to physical parameter bounds."""
    low = bounds[:, 0]
    span = bounds[:, 1] - low
    return low + np.clip(u, 0.0, 1.0) * span


def _rbf_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float, signal_var: float) -> np.ndarray:
    """Compute isotropic RBF (squared-exponential) covariance matrix."""
    x1_scaled = x1 / max(length_scale, 1.0e-3)
    x2_scaled = x2 / max(length_scale, 1.0e-3)
    sq_dist = (
        np.sum(x1_scaled ** 2, axis=1, keepdims=True)
        + np.sum(x2_scaled ** 2, axis=1, keepdims=True).T
        - 2.0 * (x1_scaled @ x2_scaled.T)
    )
    sq_dist = np.maximum(sq_dist, 0.0)
    return signal_var * np.exp(-0.5 * sq_dist)


def _fit_gp_hyperparams(
    u_train: np.ndarray,
    y_std: np.ndarray,
    init_params: tuple[float, float, float] = (0.35, 1.0, 0.05),
) -> tuple[float, float, float]:
    """Fit RBF length_scale, signal_std, and noise_std via negative log marginal likelihood."""
    n = u_train.shape[0]
    eye = np.eye(n, dtype=float)

    def nll(log_theta: np.ndarray) -> float:
        ell = math.exp(float(log_theta[0]))
        sig_f = math.exp(float(log_theta[1]))
        sig_n = math.exp(float(log_theta[2]))
        k_mat = _rbf_kernel(u_train, u_train, ell, sig_f ** 2) + (sig_n ** 2 + 1.0e-6) * eye
        try:
            c_fac = cho_factor(k_mat, lower=True, check_finite=False)
            alpha = cho_solve(c_fac, y_std, check_finite=False)
            log_det = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
            return 0.5 * float(y_std @ alpha) + 0.5 * log_det + 0.5 * n * math.log(2.0 * math.pi)
        except np.linalg.LinAlgError:
            return 1.0e12

    x0 = np.log(np.array(init_params, dtype=float))
    bounds = [
        (math.log(0.05), math.log(2.0)),   # length scale
        (math.log(0.20), math.log(4.0)),   # signal std
        (math.log(0.01), math.log(1.0)),   # noise std
    ]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
    if res.success and np.all(np.isfinite(res.x)):
        return (
            float(math.exp(res.x[0])),
            float(math.exp(res.x[1])),
            float(math.exp(res.x[2])),
        )
    return init_params


def _gp_predict(
    u_train: np.ndarray,
    y_std: np.ndarray,
    u_cand: np.ndarray,
    length_scale: float,
    signal_std: float,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict posterior mean and std at candidate points using Cholesky factorization."""
    n = u_train.shape[0]
    signal_var = signal_std ** 2
    noise_var = noise_std ** 2 + 1.0e-6

    k_mat = _rbf_kernel(u_train, u_train, length_scale, signal_var) + noise_var * np.eye(n)
    try:
        c_fac = cho_factor(k_mat, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        k_mat = k_mat + 1.0e-3 * np.eye(n)
        c_fac = cho_factor(k_mat, lower=True, check_finite=False)

    alpha = cho_solve(c_fac, y_std, check_finite=False)
    k_star = _rbf_kernel(u_train, u_cand, length_scale, signal_var)  # (n_train, n_cand)
    mu = k_star.T @ alpha

    v_mat = cho_solve(c_fac, k_star, check_finite=False)
    var = signal_var - np.sum(k_star * v_mat, axis=0)
    var = np.maximum(var, 1.0e-12)
    return mu, np.sqrt(var)


def _expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_y: float,
    xi: float = 0.05,
) -> np.ndarray:
    """Compute Gaussian Process Expected Improvement (maximization)."""
    imp = mu - best_y - xi
    ei = np.zeros_like(mu, dtype=float)
    mask = sigma > 1.0e-9
    z = np.zeros_like(mu, dtype=float)
    z[mask] = imp[mask] / sigma[mask]
    ei[mask] = imp[mask] * norm.cdf(z[mask]) + sigma[mask] * norm.pdf(z[mask])
    return np.maximum(ei, 0.0)


def _select_initial_training_set(
    stage1_shank_rows: list[dict],
    rng: np.random.Generator,
    n_top: int = 90,
    n_diverse: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a diverse, informative initial GP training subset from Stage 1 rows."""
    sorted_rows = sorted(
        stage1_shank_rows,
        key=lambda r: (-r["score"], r["total_hits"], r["max_buckling_ratio"]),
    )
    in_bounds = [
        r
        for r in sorted_rows
        if all(
            CONTINUOUS_BOUNDS[i, 0] <= float(r[name]) <= CONTINUOUS_BOUNDS[i, 1]
            for i, name in enumerate(CONTINUOUS_PARAM_NAMES)
        )
    ]
    pool = in_bounds if len(in_bounds) >= (n_top + n_diverse) else sorted_rows

    chosen: list[dict] = pool[:n_top]
    remainder = pool[n_top:]
    if remainder:
        take = min(n_diverse, len(remainder))
        idxs = rng.choice(len(remainder), size=take, replace=False)
        chosen.extend(remainder[int(i)] for i in idxs)

    x_init = np.array(
        [[float(r[name]) for name in CONTINUOUS_PARAM_NAMES] for r in chosen],
        dtype=float,
    )
    y_init = np.array([float(r["score"]) for r in chosen], dtype=float)
    return _normalize_x(x_init), y_init


def _generate_candidates(
    u_observed: np.ndarray,
    y_observed: np.ndarray,
    rng: np.random.Generator,
    step: int,
    n_global: int = 1024,
    n_local: int = 512,
) -> np.ndarray:
    """Generate LHS global candidates plus multi-scale local jitter around top points."""
    lhs_sampler = qmc.LatinHypercube(d=CONTINUOUS_BOUNDS.shape[0], seed=int(rng.integers(0, 2**31 - 1)))
    u_global = lhs_sampler.random(n=n_global)

    top_k = min(6, len(y_observed))
    top_indices = np.argsort(y_observed)[::-1][:top_k]
    anchors = u_observed[top_indices]

    # Blend moderate and tight local exploration as optimization progresses
    progress = step / max(REFINED_EVALS_PER_SHANK - 1, 1)
    scale = 0.10 * (1.0 - 0.65 * progress)
    anchor_choices = rng.integers(0, top_k, size=n_local)
    scales = rng.choice(np.array([scale * 0.4, scale, scale * 1.8]), size=(n_local, 1))
    u_local = np.clip(anchors[anchor_choices] + rng.normal(0.0, 1.0, size=(n_local, 5)) * scales, 0.0, 1.0)

    candidates = np.vstack([u_global, u_local])

    # Drop candidates essentially identical to already-evaluated points
    sq_dists = (
        np.sum(candidates ** 2, axis=1, keepdims=True)
        + np.sum(u_observed ** 2, axis=1, keepdims=True).T
        - 2.0 * (candidates @ u_observed.T)
    )
    min_dist = np.sqrt(np.maximum(np.min(sq_dists, axis=1), 0.0))
    keep = min_dist > 1.0e-3
    if np.any(keep):
        return candidates[keep]
    return candidates


def _run_stage2_bo(
    stage1_rows: list[dict],
    seed: int = DEFAULT_SEED,
    evals_per_shank: int = REFINED_EVALS_PER_SHANK,
) -> list[dict]:
    """Run Stage 2 GP Bayesian Optimization independently for each shank type."""
    refined_rows: list[dict] = []

    for shank_idx, shank_type in enumerate(GRID_SHANK_TYPES):
        rng = np.random.default_rng(seed + 1009 * (shank_idx + 1))
        shank_stage1 = [r for r in stage1_rows if r["shank_type"] == shank_type]

        u_train, y_train = _select_initial_training_set(shank_stage1, rng=rng)
        hyperparams = (0.35, 1.0, 0.05)

        for step in range(evals_per_shank):
            y_mean = float(np.mean(y_train))
            y_std_val = float(np.std(y_train))
            if y_std_val < 1.0e-6:
                y_std_val = 1.0
            y_scaled = (y_train - y_mean) / y_std_val

            # Re-fit GP hyperparameters at start and periodically as new points arrive
            if step == 0 or step % 20 == 0:
                hyperparams = _fit_gp_hyperparams(u_train, y_scaled, init_params=hyperparams)

            ell, sig_f, sig_n = hyperparams
            u_cand = _generate_candidates(u_train, y_train, rng=rng, step=step)
            mu, sigma = _gp_predict(u_train, y_scaled, u_cand, ell, sig_f, sig_n)

            best_y_scaled = float(np.max(y_scaled))
            # Mild exploration schedule favoring refinement in later steps
            xi = 0.08 if step < evals_per_shank // 2 else 0.03
            ei = _expected_improvement(mu, sigma, best_y=best_y_scaled, xi=xi)

            best_idx = int(np.argmax(ei))
            u_next = u_cand[best_idx]
            x_next = _denormalize_x(u_next.reshape(1, -1))[0]

            param_tuple = (
                shank_type,
                round(float(x_next[0]), 4),
                round(float(x_next[1]), 4),
                round(float(x_next[2]), 4),
                round(float(x_next[3]), 4),
                round(float(x_next[4]), 4),
            )
            row = _evaluate_param_tuple(param_tuple, stage="refined")
            refined_rows.append(row)

            # Append exact evaluated point back into GP dataset
            u_eval = _normalize_x(np.array([list(param_tuple[1:])], dtype=float))
            u_train = np.vstack([u_train, u_eval])
            y_train = np.append(y_train, float(row["score"]))

    return refined_rows


def _finalize_dataframe(all_rows: list[dict]) -> pd.DataFrame:
    """Combine, sort, assign trial_id, enforce exact columns and clean dtypes."""
    df = pd.DataFrame(all_rows)
    df = df.sort_values(
        by=["score", "total_hits", "max_buckling_ratio"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    df["trial_id"] = np.arange(1, len(df) + 1, dtype=int)
    df["hits_to_full_penetration"] = pd.array(df["hits_to_full_penetration"], dtype="Int64")

    return df.loc[:, list(OUTPUT_COLUMNS)]


def run_optimization(
    output_csv: str = "results.csv",
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Run Stage 1 parallel grid sweep and Stage 2 GP refinement, writing results CSV."""
    stage1_rows = _run_stage1_grid(max_workers=max_workers)
    stage2_rows = _run_stage2_bo(stage1_rows, seed=DEFAULT_SEED, evals_per_shank=REFINED_EVALS_PER_SHANK)

    df = _finalize_dataframe(stage1_rows + stage2_rows)
    df.to_csv(output_csv, index=False)
    return df


def _print_summary(df: pd.DataFrame, elapsed_s: float) -> None:
    """Print terminal summary with failure counts, winner breakdown, and Top 5 table."""
    print("=" * 78)
    print("HAMMER & NAIL OPTIMIZATION SUMMARY")
    print("=" * 78)
    print(f"Total trials    : {len(df)}")
    print(f"Stage 1 (grid)  : {int((df['stage'] == 'grid').sum())}")
    print(f"Stage 2 (refined): {int((df['stage'] == 'refined').sum())}")
    print(f"Runtime         : {elapsed_s:.2f} s")

    print("\nFailure mode counts:")
    counts = df["failure_reason"].value_counts()
    for reason, count in counts.items():
        pct = 100.0 * count / max(len(df), 1)
        print(f"  {reason:<22s} {int(count):>5d} ({pct:5.1f}%)")

    best = df.iloc[0]
    print("\n#1 Winning Configuration:")
    print(f"  trial_id          : {int(best['trial_id'])} (stage={best['stage']})")
    print(f"  shank_type        : {best['shank_type']}")
    print(f"  length_mm         : {best['length_mm']:.4f}")
    print(f"  shank_diameter_mm : {best['shank_diameter_mm']:.4f}")
    print(f"  head_diameter_mm  : {best['head_diameter_mm']:.4f}")
    print(f"  strike_angle_deg  : {best['strike_angle_deg']:.4f}")
    print(f"  hammer_offset_mm  : {best['hammer_offset_mm']:.4f}")
    print(
        f"  total_hits        : {int(best['total_hits'])} "
        f"| final_depth_mm: {best['final_depth_mm']:.2f} "
        f"| full_penetration: {bool(best['full_penetration'])} "
        f"| failure_reason: {best['failure_reason']}"
    )
    print("  Score Breakdown:")
    print(f"    penetration_score : {best['penetration_score']:.4f}")
    print(f"    integrity_score   : {best['integrity_score']:.4f}")
    print(f"    efficiency_score  : {best['efficiency_score']:.4f}")
    print(f"    margin_score      : {best['margin_score']:.4f}")
    print(f"    TOTAL SCORE       : {best['score']:.4f}")

    top5_cols = [
        "trial_id",
        "stage",
        "shank_type",
        "length_mm",
        "shank_diameter_mm",
        "head_diameter_mm",
        "strike_angle_deg",
        "hammer_offset_mm",
        "total_hits",
        "max_buckling_ratio",
        "score",
    ]
    print("\nTop 5 Configurations:")
    print(df.loc[:, top5_cols].head(5).to_string(index=False))
    print("=" * 78)


if __name__ == "__main__":
    t0 = time.perf_counter()
    results_df = run_optimization(output_csv="results.csv")
    runtime_s = time.perf_counter() - t0
    _print_summary(results_df, runtime_s)
