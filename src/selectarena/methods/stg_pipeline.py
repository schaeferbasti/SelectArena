"""Three-stage selection from the caller's training partition."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .stg_policy import (
    already_converged,
    calibration_choice,
    calibration_lambda,
    chosen_record,
    corrected_choice,
    incumbent_row,
    next_lambda,
    profiles,
)
from .stg_search import CachedTrial, candidate, initial_search, read, save


def calibrate(runner, anchor, item, folder, deadline):
    if already_converged(anchor):
        return anchor
    start = time.monotonic()
    cap = min(1800, deadline - start - 150)
    if cap <= 0:
        return anchor
    folder.mkdir()
    p0 = dict(
        anchor["diagnostics"]["best_params"],
        preserve_support=True,
        max_epochs=2000,
        epoch_limit=2000,
        calibration_extra_steps=1500,
    )
    assert p0["hidden_dims"] == [256] * 3
    rows = []
    families = {rate: [] for rate in [0.01, 0.03, 0.1]}
    for _ in range(8):
        work = False
        for rate, family in families.items():
            lam = calibration_lambda(family, p0["lambda"], item["target"])
            if lam is None:
                continue
            if time.monotonic() >= start + cap:
                break
            params = dict(p0, gate_lr=rate, **{"lambda": lam})
            row = candidate(runner, "gate_fix", params, len(rows), folder, start + cap)
            if row is None:
                break
            row["kind"] = "calibrated"
            rows.append(row)
            family.append(row)
            work = True
            save(folder / "candidates.json", rows)
        if not work or time.monotonic() >= start + cap:
            break
    eligible = [r for r in rows if r.get("valid") and r["below_folds"] == 0]
    choice, guard = calibration_choice([incumbent_row(anchor), *eligible])

    if choice["kind"] == "incumbent":
        return anchor
    final = runner.run("gate_fix", choice["params"], "final", 2026, min(time.monotonic() + 120, deadline))
    record = chosen_record(final)
    if not record or record["native_count"] < item["target"]:
        return anchor
    return selected(runner.X, anchor, choice, record, guard)


def selected(X, anchor, choice, record, guard):
    k = anchor["target"]
    mu = np.asarray(record["mu"])
    order = np.argsort(-mu, kind="stable")[:k]
    if not np.isfinite(mu).all() or not (mu[order] > -0.5).all():
        raise ValueError("Invalid STG support")
    native = int((mu > -0.5).sum())
    return dict(
        anchor,
        selected_features=list(X.columns[order]),
        feature_scores=dict(zip(X.columns, mu.tolist())),
        diagnostics=dict(
            best_params=choice["params"],
            cv=choice,
            native_count=native,
            raw_mu=mu.tolist(),
            budget_converged=record["budget_matched"],
            count_within_band=k <= native <= k + math.ceil(0.1 * k),
            selection_mode="native" if record["budget_matched"] else "flagged_ranking_recovery",
            performance_guard=guard,
            no_random_padding=True,
        ),
    )


def correct(runner, anchor, item, folder, deadline):
    start = time.monotonic()
    cap = min(1800, deadline - start - 200)
    if cap <= 360:
        return anchor
    search_end = start + cap - 360
    folder.mkdir()
    X = runner.X
    seed_offset = runner.seed_offset
    anchor_row = incumbent_row(anchor)
    ps = profiles(anchor["diagnostics"]["best_params"], len(X))
    families = [[] for _ in ps]
    rows = []
    # Same-parameter correction first isolates the control-flow changes.
    control = dict(
        anchor["diagnostics"]["best_params"],
        preserve_support=True,
        max_epochs=2000,
        epoch_limit=2000,
        calibration_extra_steps=750,
    )
    r = candidate(runner, "gate_fix", control, 0, folder, search_end)
    if r:
        rows.append(dict(r, kind="calibrated", profile_label="same_params_control"))
    for _round_index in range(5):
        for i, p in enumerate(ps):
            if time.monotonic() >= search_end:
                break
            lam = next_lambda(families[i], p["lambda"], item["target"], anchor_row["masked_loss"])
            if lam is None:
                continue
            row = candidate(runner, "gate_fix", dict(p, **{"lambda": lam}), len(rows), folder, search_end)
            if row is None:
                break
            row.update(kind="calibrated", profile_label=i)
            rows.append(row)
            families[i].append(row)
            save(folder / "candidates.json", rows)
        if time.monotonic() >= search_end:
            break
    eligible = [r for r in rows if r.get("valid") and not r["below_folds"]]
    choice, guard = corrected_choice([anchor_row, *eligible])
    # Recheck the nominated configuration on the SAME inner folds with a new seed.
    # This never touches outer-test rows and never refits a selected-feature head.
    repeated = None
    if choice["kind"] != "incumbent" and time.monotonic() < start + cap:
        runner.seed_offset = seed_offset + 1000
        repeated = candidate(runner, "gate_fix", choice["params"], 10000, folder, start + cap)
        runner.seed_offset = seed_offset
        if repeated is None or not repeated.get("valid") or repeated.get("below_folds"):
            choice = anchor_row
        else:
            repeated.update(kind="calibrated")
            if corrected_choice([anchor_row, repeated])[0]["kind"] == "incumbent":
                choice = anchor_row
    elif choice["kind"] != "incumbent":
        choice = anchor_row  # Do not silently skip the promised seed confirmation.
    save(folder / "frozen_choice.json", dict(choice=choice, guard=guard, repeated=repeated))
    final = None
    record = None
    decision = "incumbent_cv_guard"
    if choice["kind"] != "incumbent":
        final = runner.run(
            "gate_fix",
            choice["params"],
            "final",
            2026,
            min(time.monotonic() + 120, deadline),
        )
        save(folder / "final.json", final)
        record = chosen_record(final)
        decision = (
            "calibrated" if record and record["native_count"] >= item["target"] else "incumbent_after_invalid_final"
        )

    if decision != "calibrated":
        return anchor
    result = selected(X, anchor, choice, record, guard)
    result["diagnostics"].update(confirmation=repeated, calibration_candidates=len(rows))
    return result


def run_search(X, y, k, problem, device, budget, folder, random_state=0, encoding_permutation_seed=None):
    start = time.monotonic()
    deadline = start + budget
    if budget <= 120:
        from .stg_short import short_search

        return short_search(X, y, k, problem, device, deadline, random_state, encoding_permutation_seed)
    initial = initial_search(
        X, y, k, problem, device, budget, folder / "initial", random_state, encoding_permutation_seed
    )
    splits = {
        int(i) if i != "final" else i: (np.array(v["train"]), np.array(v["validation"]))
        for i, v in read(folder / "initial" / "splits.json").items()
    }
    if problem != "regression":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
    runner = CachedTrial(X, y, problem, k, splits, device)
    runner.seed_offset = random_state
    runner.encoding_permutation_seed = encoding_permutation_seed
    runner.stage = "calibration"
    item = dict(target=k)
    recent = calibrate(runner, initial, item, folder / "calibration", deadline)
    diff = np.array(recent["diagnostics"]["cv"]["fold_losses"]) - np.array(initial["diagnostics"]["cv"]["fold_losses"])
    anchor = recent if diff.mean() <= 0 and (diff <= 0).sum() >= 2 else initial
    runner.stage = "corrected"
    result = correct(runner, anchor, item, folder / "corrected", deadline)
    result["source_fit_seconds"] = time.monotonic() - start
    result["diagnostics"]["stage"] = (
        "corrected" if result is not anchor else ("initial" if anchor is initial else "calibration")
    )
    result["diagnostics"]["recovery_used"] = not result["diagnostics"]["budget_converged"]
    return result
