"""Frozen candidate profiles and validation guard from V40."""

from __future__ import annotations

import copy
import math

import numpy as np

from .stg_engine import CalibrationTrial, InitialTrial, STGTrialEngine

ARMS = ["control", "score_fix", "gate_fix"]


def chosen_record(r):
    return r.get("selected_checkpoint") or r.get("ranking_checkpoint")


def summary(params, folds):
    records = [chosen_record(r) for r in folds]
    if any(
        r is None or r.get("masked_validation_loss") is None or not math.isfinite(r["masked_validation_loss"])
        for r in records
    ):
        return dict(params=params, valid=False)
    counts = [r["native_count"] for r in records]
    return dict(
        params=params,
        valid=True,
        near_folds=sum(bool(r.get("budget_matched")) for r in records),
        below_folds=sum(c < params["target"] for c in counts),
        counts=counts,
        masked_loss=float(np.mean([r["masked_validation_loss"] for r in records])),
        native_loss=float(np.mean([r["native_validation_loss"] for r in records])),
        mean_excess=float(np.mean([abs(c - params["target"]) for c in counts])),
        epochs=[r["epoch"] for r in records],
    )


def proposals(k):
    profiles = [
        dict(
            optimizer="adam",
            learning_rate=0.003,
            activation="tanh",
            normalization="zscore",
            batch_size=128,
            gate_lr=0.01,
        ),
        dict(
            optimizer="adam",
            learning_rate=0.01,
            activation="leaky_relu",
            normalization="realmlp_numeric",
            batch_size=128,
            gate_lr=0.03,
        ),
        dict(
            optimizer="sgd", learning_rate=0.1, activation="tanh", normalization="zscore", batch_size=128, gate_lr=0.1
        ),
        dict(
            optimizer="sgd",
            learning_rate=0.03,
            activation="leaky_relu",
            normalization="realmlp_numeric",
            batch_size=128,
            gate_lr=0.03,
        ),
    ]
    return [
        dict(p, hidden_dims=[256] * 3, target=k, **{"lambda": lam}, profile=i)
        for i, p in enumerate(profiles)
        for lam in [0.1, 10.0, 100.0]
    ]


def make_selector(k, arm, problem, stage="initial"):
    trial = {"initial": InitialTrial, "calibration": CalibrationTrial, "corrected": STGTrialEngine}[stage]
    obj = trial.wide_three_layer(
        k,
        verbosity=0,
        skip_random_fallback=True,
        device="cuda",
        random_state=0,
        max_epochs=650 if stage == "initial" else 2000,
        record_learning_curves=True,
    )
    obj.problem_type = problem
    obj.audit_arm = arm
    if stage != "initial":
        obj.gate_learning_rate = 0.03
    obj.max_features = k
    return obj


def guarded_choice(rows):
    rows = [r for r in rows if r["below_folds"] == 0]
    if not rows:
        raise RuntimeError(
            "No candidate preserves at least k active gates in all CV folds; selection failure, no padding"
        )
    best = min(rows, key=lambda r: r["masked_loss"])
    se = float(np.std(best["fold_losses"], ddof=1) / math.sqrt(len(best["fold_losses"])))
    limit = best["masked_loss"] + se
    acceptable = [r for r in rows if r["masked_loss"] <= limit + 1e-12]
    chosen = min(
        acceptable, key=lambda r: (r["near_folds"] < 2, r["below_folds"] > 0, r["masked_loss"], r["mean_excess"])
    )
    return chosen, dict(
        best_masked_loss=best["masked_loss"],
        best_standard_error=se,
        acceptable_limit=limit,
        acceptable_candidates=len(acceptable),
    )


def count_summary(params, folds):
    records = [chosen_record(r) for r in folds]
    if any(
        r is None or r.get("masked_validation_loss") is None or not math.isfinite(r["masked_validation_loss"])
        for r in records
    ):
        return dict(params=params, valid=False)
    counts = [r["native_count"] for r in records]
    return dict(
        params=params,
        valid=True,
        near_folds=sum(params["target"] <= n <= params["target"] + math.ceil(0.1 * params["target"]) for n in counts),
        strict_folds=sum(bool(r.get("budget_matched")) for r in records),
        below_folds=sum(c < params["target"] for c in counts),
        counts=counts,
        masked_loss=float(np.mean([r["masked_validation_loss"] for r in records])),
        native_loss=float(np.mean([r["native_validation_loss"] for r in records])),
        mean_excess=float(np.mean([abs(c - params["target"]) for c in counts])),
        epochs=[r["epoch"] for r in records],
    )


def calibration_choice(rows):
    rows = [r for r in rows if r["below_folds"] == 0]
    if not rows:
        raise RuntimeError(
            "No candidate preserves at least k active gates in all CV folds; selection failure, no padding"
        )
    best = min(rows, key=lambda r: r["masked_loss"])
    se = float(np.std(best["fold_losses"], ddof=1) / math.sqrt(len(best["fold_losses"])))
    limit = best["masked_loss"] + se
    acceptable = [r for r in rows if r["masked_loss"] <= limit + 1e-12]
    chosen = min(
        acceptable,
        key=lambda r: (
            r["near_folds"] < 2,
            max(r["counts"]) / r["params"]["target"],
            r["mean_excess"] / r["params"]["target"],
            r["masked_loss"],
        ),
    )
    return chosen, dict(
        best_masked_loss=best["masked_loss"],
        best_standard_error=se,
        acceptable_limit=limit,
        acceptable_candidates=len(acceptable),
    )


def corrected_choice(rows):
    rows = [r for r in rows if r.get("valid") and r.get("below_folds") == 0]
    anchor = next(r for r in rows if r.get("kind") == "incumbent")
    old = np.asarray(anchor["fold_losses"])
    eligible = []
    for r in rows:
        delta = np.asarray(r["fold_losses"]) - old
        if r is anchor or (delta.mean() <= 1e-12 and (delta <= 1e-12).sum() >= 2):
            eligible.append(r)
    best = min(eligible, key=lambda r: r["masked_loss"])
    se = float(np.std(best["fold_losses"], ddof=1) / math.sqrt(3))
    # A noisy fold cannot grant a large loss allowance. Never worsen mean CV
    # versus the anchor, and require two of three paired folds to improve.
    limit = min(anchor["masked_loss"], best["masked_loss"] + min(se, 0.005 * abs(best["masked_loss"])))
    accepted = [r for r in eligible if r["masked_loss"] <= limit + 1e-12]
    result = min(
        accepted,
        key=lambda r: (
            r["near_folds"] < 2,
            max(r["counts"]) / r["params"]["target"],
            r["mean_excess"] / r["params"]["target"],
            r["masked_loss"],
        ),
    )
    return result, dict(
        acceptable_limit=limit,
        best_masked_loss=best["masked_loss"],
        paired_non_degrading=True,
        relative_tie_tolerance=0.005,
        eligible_candidates=len(eligible),
        acceptable_candidates=len(accepted),
    )


def next_lambda(rows, initial, k, predictive_limit):
    if not rows:
        return initial
    if len(rows) >= 5:
        return None
    seen = [r["params"]["lambda"] for r in rows]
    near = [r for r in rows if r.get("valid") and not r["below_folds"] and r["near_folds"] >= 2]
    good = [r for r in near if r["masked_loss"] <= predictive_limit]
    # Test at least one lower neighbor even after a count match.
    if near:
        center = min(near, key=lambda r: r["masked_loss"])["params"]["lambda"]
        for factor in [0.75, 1.25, 0.5, 1.5]:
            value = center * factor
            if not any(math.isclose(value, x, rel_tol=1e-9) for x in seen):
                if good and len(rows) >= 3:
                    return None
                return value
    dense = [r["params"]["lambda"] for r in rows if r.get("valid") and not r["below_folds"]]
    sparse = [r["params"]["lambda"] for r in rows if not r.get("valid") or r.get("below_folds")]
    pairs = [(a, b) for a in dense for b in sparse if a < b]
    if pairs:
        lo, hi = min(pairs, key=lambda x: x[1] / x[0])
        return math.sqrt(lo * hi)
    return max(dense) * 2 if dense else min(sparse) / 2


def calibration_lambda(rows, initial, k):
    """Bracket observed counts per fixed optimizer/gate-rate family, not across families."""
    if not rows:
        return initial
    if len(rows) >= 8:
        return None
    good = [r for r in rows if r.get("valid") and r["below_folds"] == 0 and r["near_folds"] >= 2]
    if good:
        return None
    dense = [r["params"]["lambda"] for r in rows if r.get("valid") and min(r["counts"]) >= k]
    sparse = [r["params"]["lambda"] for r in rows if not r.get("valid") or r.get("below_folds", 0)]
    pairs = [(a, b) for a in dense for b in sparse if a < b]
    if pairs:
        a, b = min(pairs, key=lambda pair: pair[1] / pair[0])
        return math.sqrt(a * b)
    if dense:
        return max(dense) * 2
    return min(sparse) / 2


def repair_proposals(k, original):
    result = []
    # Isolate checkpoint retention from expanding the hyperparameter search.
    valid = [r for r in original if r.get("valid")]
    safe = [r for r in valid if r["below_folds"] == 0]
    if valid:
        chosen = min(safe or valid, key=lambda r: r["masked_loss"])
        result.append((chosen["arm"], dict(chosen["params"], preserve_support=True), "checkpoint_only"))
    profiles = proposals(k)[::3]
    for lam in [0.0032, 0.001, 0.0001]:
        for p in profiles:
            result.append(("score_fix", dict(p, **{"lambda": lam}, preserve_support=True), "lower_lambda"))
    # Numerical stability candidates, distinguished from penalty-only candidates.
    for lr in [0.01, 0.003]:
        p = dict(profiles[3], learning_rate=lr, gradient_clip_norm=1.0, preserve_support=True, **{"lambda": 0.001})
        result.append(("score_fix", p, "stable_sgd"))
    # Prediction gradients can close gates even at small lambda: independently slow gate updates.
    for p in profiles:
        result.append(("gate_fix", dict(p, gate_lr=0.001, preserve_support=True, **{"lambda": 0.0001}), "slow_gates"))
    return result


def profiles(anchor, n):
    base = dict(
        anchor,
        hidden_dims=[256] * 3,
        preserve_support=True,
        max_epochs=2000,
        epoch_limit=2000,
        calibration_extra_steps=750,
        explicit_batch=True,
        batch_size=64 if n < 2000 else 512,
        weight_decay=0.001,
        dropout=0.0,
    )
    result = []
    # Cross activation and scaling at matched optimizer/LR/batch.
    for activation in ["tanh", "leaky_relu"]:
        for norm in ["zscore", "realmlp_numeric"]:
            result.append(
                dict(
                    base,
                    activation=activation,
                    normalization=norm,
                    optimizer="adam",
                    learning_rate=0.001,
                    gate_lr=0.003,
                )
            )
    result.extend(
        [
            dict(base, learning_rate=0.0003, optimizer="adam", gate_lr=0.001, dropout=0.1, weight_decay=0.01),
            dict(base, learning_rate=0.003, optimizer="adam", gate_lr=0.01, dropout=0.2, weight_decay=0.01),
            dict(base, learning_rate=0.03, optimizer="sgd", momentum=0.0, gate_lr=0.03),
            dict(base, learning_rate=0.1, optimizer="sgd", momentum=0.9, gate_lr=0.1),
            dict(base, batch_size=32 if n < 2000 else 2048),
        ]
    )
    return result


def incumbent_row(anchor):
    row = copy.deepcopy(anchor["diagnostics"]["cv"])
    k = anchor["target"]
    upper = k + math.ceil(0.1 * k)
    row["near_folds"] = sum(k <= n <= upper for n in row["counts"])
    row["below_folds"] = sum(n < k for n in row["counts"])
    row["kind"] = "incumbent"
    return row


def already_converged(anchor):
    row = incumbent_row(anchor)
    return bool(anchor["diagnostics"].get("budget_converged") and row["near_folds"] >= 2 and row["below_folds"] == 0)
