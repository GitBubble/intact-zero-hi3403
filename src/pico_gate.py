#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict PICO / Hi3403 (SS928) numeric & liveness gate library.

Implements the pico-quant gate contract:
  - cosine similarity (shape)
  - lsq_gain = <device, truth> / <truth, truth> (amplitude/rail check)
  - norm_ratio = ||device|| / ||truth||
  - relative_l2 = ||device - truth|| / ||truth||
  - max_abs_err, rmse
  - algebraic cross-check identities (fail-closed)
  - additive direction-changing liveness probe (SHA-256 + directional sensitivity)
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


DEFAULT_THRESHOLDS = {
    "version": 2,
    "cosine_min": 0.98,
    "relative_l2_max": 0.05,
    "norm_ratio_min": 0.95,
    "norm_ratio_max": 1.05,
    "lsq_gain_min": 0.95,
    "lsq_gain_max": 1.05,
    "require_finite": True,
    "require_nonzero": True,
}


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_numeric_metrics(
    device: np.ndarray,
    truth: np.ndarray,
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare device float output against float64-promoted reference truth."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    d = np.asarray(device, dtype=np.float64).reshape(-1)
    t = np.asarray(truth, dtype=np.float64).reshape(-1)
    if d.shape != t.shape:
        raise ValueError(f"Shape mismatch: device {device.shape} vs truth {truth.shape}")

    finite = bool(np.isfinite(d).all() and np.isfinite(t).all())
    norm_d = float(np.linalg.norm(d))
    norm_t = float(np.linalg.norm(t))
    nonzero = bool(norm_d > 0.0)

    if not finite or norm_t == 0.0:
        return {
            "pass": False,
            "finite": finite,
            "nonzero": nonzero,
            "numel": int(d.size),
            "cosine": 0.0,
            "lsq_gain": 0.0,
            "norm_ratio": 0.0,
            "relative_l2": float("inf"),
            "max_abs_err": float("inf"),
            "rmse": float("inf"),
            "device_sha256": array_sha256(np.asarray(device, dtype=np.float32)),
            "truth_sha256": array_sha256(np.asarray(truth, dtype=np.float32)),
        }

    dot = float(np.dot(d, t))
    cosine = dot / (norm_d * norm_t) if norm_d > 0.0 else 0.0
    lsq_gain = dot / (norm_t * norm_t)
    norm_ratio = norm_d / norm_t
    diff = d - t
    rel_l2 = float(np.linalg.norm(diff) / norm_t)
    max_abs_err = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    # Algebraic self-consistency checks (fail-closed)
    id1 = abs(lsq_gain - cosine * norm_ratio)
    id2 = abs(rel_l2 * rel_l2 - (norm_ratio * norm_ratio + 1.0 - 2.0 * lsq_gain))
    assert id1 <= 1e-9 * max(1.0, abs(lsq_gain)), f"Identity 1 failed: {id1}"
    assert id2 <= 1e-8 * max(1.0, rel_l2 * rel_l2), f"Identity 2 failed: {id2}"

    passed = (
        (not th["require_finite"] or finite)
        and (not th["require_nonzero"] or nonzero)
        and (cosine >= th["cosine_min"])
        and (rel_l2 <= th["relative_l2_max"])
        and (th["norm_ratio_min"] <= norm_ratio <= th["norm_ratio_max"])
        and (th["lsq_gain_min"] <= lsq_gain <= th["lsq_gain_max"])
    )

    return {
        "pass": bool(passed),
        "finite": finite,
        "nonzero": nonzero,
        "numel": int(d.size),
        "cosine": cosine,
        "lsq_gain": lsq_gain,
        "norm_ratio": norm_ratio,
        "relative_l2": rel_l2,
        "max_abs_err": max_abs_err,
        "rmse": rmse,
        "truth_absmax": float(np.max(np.abs(t))),
        "device_absmax": float(np.max(np.abs(d))),
        "device_sha256": array_sha256(np.asarray(device, dtype=np.float32)),
        "truth_sha256": array_sha256(np.asarray(truth, dtype=np.float32)),
    }


def evaluate_liveness_probe(
    base_dev: np.ndarray,
    pert_dev: np.ndarray,
    base_ref: np.ndarray,
    pert_ref: np.ndarray,
    input_name: str,
) -> Dict[str, Any]:
    """Verify device output genuinely moved on additive direction-changing input
    perturbation and moved in the same direction as FP32 reference."""
    sha_base = array_sha256(np.asarray(base_dev, dtype=np.float32))
    sha_pert = array_sha256(np.asarray(pert_dev, dtype=np.float32))
    delta_dev = np.asarray(pert_dev, dtype=np.float64).reshape(-1) - np.asarray(
        base_dev, dtype=np.float64
    ).reshape(-1)
    delta_ref = np.asarray(pert_ref, dtype=np.float64).reshape(-1) - np.asarray(
        base_ref, dtype=np.float64
    ).reshape(-1)
    nd = float(np.linalg.norm(delta_dev))
    nr = float(np.linalg.norm(delta_ref))
    delta_cos = float(np.dot(delta_dev, delta_ref) / (nd * nr)) if (nd > 0 and nr > 0) else 0.0
    moved = sha_base != sha_pert and nd > 0.0
    return {
        "input": input_name,
        "moved": bool(moved),
        "pass": bool(moved and delta_cos > 0.85),
        "delta_l2_device": nd,
        "delta_l2_ref": nr,
        "delta_direction_cosine": delta_cos,
        "base_sha256": sha_base,
        "pert_sha256": sha_pert,
    }


def summarize_batch_gates(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Split summary exposing worst-case tail (never hide outliers in mean)."""
    if not rows:
        return {"count": 0, "all_pass": False}
    cosines = [r["cosine"] for r in rows]
    rel_l2s = [r["relative_l2"] for r in rows]
    gains = [r["lsq_gain"] for r in rows]
    ratios = [r["norm_ratio"] for r in rows]
    maxerrs = [r["max_abs_err"] for r in rows]
    rmses = [r["rmse"] for r in rows]
    return {
        "count": len(rows),
        "passed": sum(bool(r["pass"]) for r in rows),
        "all_pass": all(bool(r["pass"]) for r in rows),
        "cosine_min": float(min(cosines)),
        "cosine_mean": float(np.mean(cosines)),
        "lsq_gain_min": float(min(gains)),
        "lsq_gain_max": float(max(gains)),
        "norm_ratio_min": float(min(ratios)),
        "norm_ratio_max": float(max(ratios)),
        "relative_l2_max": float(max(rel_l2s)),
        "relative_l2_mean": float(np.mean(rel_l2s)),
        "max_abs_err_worst": float(max(maxerrs)),
        "rmse_max": float(max(rmses)),
        "rmse_mean": float(np.mean(rmses)),
    }
