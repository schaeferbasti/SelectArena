"""Portable V40 search. No server paths, test data or predictor-specific inputs."""

from __future__ import annotations

import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from .stg_policy import (
    ARMS,
    chosen_record,
    count_summary,
    guarded_choice,
    make_selector,
    proposals,
    repair_proposals,
    summary,
)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def bracket(rows, k):
    rows = [r for r in rows if r["valid"]]
    dense = [r["params"]["lambda"] for r in rows if min(r["counts"]) >= k]
    sparse = [r["params"]["lambda"] for r in rows if min(r["counts"]) < k]
    pairs = [(a, b) for a in dense for b in sparse if a < b]
    if pairs:
        return min(pairs, key=lambda p: math.log(p[1] / p[0]))
    if dense:
        return max(dense), max(dense) * 10
    if sparse:
        return min(sparse) / 10, min(sparse)
    return None


def coarse_lambda(rows, profile):
    previous = [r for r in rows if r["valid"] and r["params"]["profile"] == profile]
    k = rows[0]["params"]["target"]
    dense = [r for r in previous if np.median(r["counts"]) > k]
    sparse = [r for r in previous if np.median(r["counts"]) <= k]
    pairs = [
        (a["params"]["lambda"], b["params"]["lambda"])
        for a in dense
        for b in sparse
        if a["params"]["lambda"] < b["params"]["lambda"]
    ]
    if pairs:
        lo, hi = min(pairs, key=lambda p: math.log(p[1] / p[0]))
        return math.sqrt(lo * hi)
    if dense and not sparse:
        return 1000.0
    if sparse and not dense:
        return 0.01
    return 1.0


class CachedTrial:
    def __init__(self, X, y, problem, k, splits, device="cuda"):
        self.X, self.y, self.problem, self.k, self.splits, self.device = X, y, problem, k, splits, device
        self.arrays = {}
        self.preparation_seconds = 0.0
        self.encoding_permutation_seed = None
        self.seed_offset = 0
        self.stage = "initial"

    def run(self, arm, params, fold, seed, deadline):
        obj = make_selector(self.k, arm, self.problem, self.stage)
        obj.device = self.device
        obj.encoding_permutation_seed = self.encoding_permutation_seed
        key = (str(fold), params["normalization"])
        a, b = self.splits[fold]
        if key not in self.arrays:
            started = time.monotonic()
            self.arrays[key] = obj._prepare_data(
                self.X.iloc[a], self.X.iloc[b], self.y.iloc[a], self.y.iloc[b], params["normalization"]
            )
            self.preparation_seconds += time.monotonic() - started
        if time.monotonic() >= deadline:
            raise TimeoutError("Selection budget exhausted during preprocessing")
        p = dict(params)
        p.pop("target")
        p.pop("profile")
        if arm != "gate_fix":
            p.pop("gate_lr", None)
        # The existing adaptive batch policy changes nothing on the six pilot datasets.
        p["batch_size"] = min(
            len(a), p["batch_size"] if p.get("explicit_batch") else obj._batch_size(len(a), p["batch_size"])
        )
        obj.effective_batch_size_ = p["batch_size"]
        tensors = tuple(torch.from_numpy(x).to(self.device) for x in self.arrays[key])
        dim = 1 if self.problem == "regression" else int(self.y.max()) + 1
        end = min(deadline, time.monotonic() + 120)
        _, result = obj._fit_trial(tensors, p, dim, seed + self.seed_offset, end, hard_deadline=end)
        return result


def candidate(runner, arm, params, index, folder, deadline):
    folds = []
    for fold in range(3):
        if time.monotonic() >= deadline:
            return None
        dest = folder / f"trial_{arm}_{index}_fold_{fold}.json"
        if dest.exists():
            r = read(dest)
        else:
            try:
                r = runner.run(arm, params, fold, 100 + fold, deadline)
            except TimeoutError:
                return None
            save(dest, r)
        folds.append(r)
        save(folder / "progress.json", dict(arm=arm, candidate=index, fold=fold + 1, updated=time.time()))
    result = (summary if runner.stage == "initial" else count_summary)(params, folds)
    result.update(
        arm=arm,
        candidate=f"{arm}_{index}",
        fold_losses=[chosen_record(r)["masked_validation_loss"] for r in folds] if result["valid"] else [],
    )
    return result


def finalize(runner, rows, item, folder, phase, deadline, incumbent=None):
    remaining = [r for r in rows if r["valid"]]
    rejected = []
    for attempt in range(6):
        if time.monotonic() >= deadline:
            break
        if not any(r["below_folds"] == 0 for r in remaining):
            break
        choice, guard = guarded_choice(remaining)
        if (
            incumbent
            and choice["params"] == incumbent["diagnostics"]["best_params"]
            and choice["arm"] == incumbent["diagnostics"]["arm"]
        ):
            result = copy.deepcopy(incumbent)
            result["diagnostics"].update(cv=choice, performance_guard=guard, rejected_final_candidates=rejected)
            return result, choice
        try:
            r = runner.run(choice["arm"], choice["params"], "final", 2026, deadline)
        except TimeoutError:
            break
        save(folder / f"{phase}_final_{attempt}.json", r)
        checkpoint = chosen_record(r)
        if checkpoint is not None and checkpoint["native_count"] >= item["target"]:
            mu = np.asarray(checkpoint["mu"])
            order = np.argsort(-mu, kind="stable")
            k = item["target"]
            assert np.isfinite(mu).all() and np.all(mu[order[:k]] > -0.5)
            result = dict(
                item,
                selected_features=list(runner.X.columns[order[:k]]),
                feature_scores=dict(zip(runner.X.columns, mu.tolist())),
                diagnostics=dict(
                    best_params=choice["params"],
                    arm=choice["arm"],
                    cv=choice,
                    performance_guard=guard,
                    rejected_final_candidates=rejected,
                    budget_converged=bool(checkpoint["budget_matched"]),
                    count_within_band=k <= checkpoint["native_count"] <= k + math.ceil(0.1 * k),
                    native_count=checkpoint["native_count"],
                    selected_closed_gates=0,
                    raw_mu=mu.tolist(),
                    no_random_padding=True,
                    selection_mode="native" if checkpoint["budget_matched"] else "flagged_ranking_recovery",
                ),
            )
            return result, choice
        rejected.append(dict(candidate=choice["candidate"], reason="Missing checkpoint or fewer than k active gates"))
        remaining = [r for r in remaining if r is not choice]
    if incumbent:
        result = copy.deepcopy(incumbent)
        result["diagnostics"]["final_refinement_guard"] = dict(retained_incumbent=True, rejected=rejected)
        return result, result["diagnostics"]["cv"]
    raise RuntimeError("No noncollapsed final selection within the fixed budget; no random substitute")


def initial_search(X, y, k, problem, device, budget, folder, random_state=0, encoding_permutation_seed=None):
    started = time.monotonic()
    folder.mkdir(exist_ok=True)
    uid = "selection"
    item = dict(
        id=uid, target=k, features=X.shape[1], rows=len(X), problem_type=problem, dataset="input", outer_test_used=False
    )
    if problem != "regression":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
    cv = (
        KFold(3, shuffle=True, random_state=42 + random_state)
        if problem == "regression"
        else StratifiedKFold(3, shuffle=True, random_state=42 + random_state)
    )
    splits = dict(enumerate(cv.split(X, y)))
    stratify = None
    if problem != "regression" and y.value_counts().min() >= 2 and y.nunique() <= math.ceil(0.2 * len(X)):
        stratify = y
    splits["final"] = train_test_split(np.arange(len(X)), test_size=0.2, random_state=random_state, stratify=stratify)
    save(
        folder / "splits.json", {str(f): dict(train=a.tolist(), validation=b.tolist()) for f, (a, b) in splits.items()}
    )
    runner = CachedTrial(X, y, problem, k, splits, device=device)
    runner.encoding_permutation_seed = encoding_permutation_seed
    runner.seed_offset = random_state
    rows = []
    truncated = False
    initial = proposals(k)
    by_arm = {a: [] for a in ARMS}
    # Round-robin arms; the same completed trials as the pilot when the cap is not reached.
    for index in range(16):
        if time.monotonic() >= started + budget * (2400 / 3600):
            truncated = True
            break
        for arm in ARMS:
            # Visit all four optimizer/normalization profiles before the next lambda.
            order = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
            params = (
                initial[order[index]]
                if index < 12
                else dict(initial[(index - 12) * 3], **{"lambda": coarse_lambda(by_arm[arm], index - 12)})
            )
            r = candidate(runner, arm, params, index, folder, started + budget * (2400 / 3600))
            if r is None:
                truncated = True
                break
            by_arm[arm].append(r)
            rows.append(r)
            save(folder / "coarse_candidates.json", rows)
        if truncated:
            break
    try:
        base, base_choice = finalize(runner, rows, item, folder, "base", started + budget * (2700 / 3600))
    except RuntimeError as error:
        if "No noncollapsed" not in str(error):
            raise
        now = time.monotonic()
        remaining = min(900, started + budget - now)
        repairs = []
        for i, (arm, params, kind) in enumerate(repair_proposals(k, rows)):
            row = candidate(runner, arm, params, f"repair_{i}", folder, now + 0.75 * remaining)
            if row is None:
                break
            repairs.append(dict(row, repair_kind=kind))
        result, _ = finalize(runner, repairs, item, folder, "repair", now + remaining)
        result["source_fit_seconds"] = time.monotonic() - started
        return result
    save(folder / "base_selection.json", base)
    arm = base_choice["arm"]
    profile = base_choice["params"]["profile"]
    family = [r for r in rows if r["arm"] == arm and r["params"]["profile"] == profile]
    interval = bracket(family, k)
    new = []
    if interval:
        lo, hi = interval
        values = [
            round(lo * v, 10) if math.isclose(hi / lo, 10.0) else lo * (hi / lo) ** (math.log10(v))
            for v in [1.8, 3.2, 5.6, 7.5]
        ]
        for index in range(6):
            if time.monotonic() >= started + budget * (3300 / 3600):
                truncated = True
                break
            if index >= len(values):
                valid = [r for r in family + new if r["valid"]]
                if any(all(k <= c <= k + math.ceil(0.1 * k) for c in r["counts"]) for r in valid):
                    break
                current = bracket(family + new, k)
                if not current:
                    break
                value = math.sqrt(current[0] * current[1])
                if any(math.isclose(value, r["params"]["lambda"], rel_tol=1e-8) for r in family + new):
                    break
                values.append(value)
            params = dict(base_choice["params"], **{"lambda": values[index]})
            r = candidate(runner, arm, params, f"refine_{index}", folder, started + budget * (3300 / 3600))
            if r is None:
                truncated = True
                break
            new.append(r)
            save(folder / "refined_candidates.json", new)
    result, choice = finalize(
        runner, rows + new, item, folder, "refined", started + budget * (3600 / 3600), incumbent=base
    )
    result["source_fit_seconds"] = time.monotonic() - started
    result["diagnostics"].update(
        search_truncated=truncated,
        complete_cv_candidates=len(rows) + len(new),
        preprocessing_seconds=runner.preparation_seconds,
        nominal_search_seconds=budget,
        trials=rows + new,
    )
    save(folder / "selection.json", result)
    save(
        folder / "summary.json",
        dict(
            id=uid,
            dataset=item["dataset"],
            target=k,
            choice=choice,
            interval=interval,
            coarse_candidates=len(rows),
            refined_candidates=new,
            native_count=result["diagnostics"]["native_count"],
            converged=result["diagnostics"]["budget_converged"],
            search_truncated=truncated,
            seconds=result["source_fit_seconds"],
        ),
    )
    return result
