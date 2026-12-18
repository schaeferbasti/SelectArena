"""Bounded STG ranking for callers with at most two minutes."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from .stg_engine import _make_model
from .stg_policy import make_selector


def short_search(X, y, k, problem, device, deadline, random_state, encoding_permutation_seed):
    """Choose lambda by held-out masked loss, averaging the three learned rankings."""
    start = time.monotonic()
    regression = problem == "regression"
    if not regression:
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
    splitter = KFold if regression else StratifiedKFold
    folds = splitter(3, shuffle=True, random_state=42 + random_state)
    engine = make_selector(k, "gate_fix", problem)
    engine.encoding_permutation_seed = encoding_permutation_seed
    engine.device = device
    loss_fn = torch.nn.MSELoss() if regression else torch.nn.CrossEntropyLoss()
    outputs = 1 if regression else int(y.max()) + 1
    steps = 80 if deadline - start > 20 else 16
    trials = []
    best_loss = np.inf
    best = None
    for penalty in (0.1, 1.0, 10.0):
        losses, rankings = [], []
        for fold, (train, valid) in enumerate(folds.split(X, y)):
            if time.monotonic() >= deadline:
                break
            data = engine._prepare_data(X.iloc[train], X.iloc[valid], y.iloc[train], y.iloc[valid])
            x, xv, target, yv = (torch.from_numpy(a).to(device) for a in data)
            torch.random.default_generator.manual_seed(random_state + 100 + fold)
            if x.is_cuda:
                torch.cuda.default_generators[x.device.index].manual_seed(random_state + 100 + fold)
            model = _make_model(X.shape[1], outputs, [256] * 3, 0.5).to(device)
            # Plain SGD avoids optimizer initialization overhead on very short runs.
            for _ in range(steps):
                if time.monotonic() >= deadline:
                    break
                indices = torch.randperm(len(x), device=device)[:128]
                model.zero_grad(set_to_none=True)
                loss = loss_fn(model(x[indices]), target[indices]) + penalty * model.regularizer()
                loss.backward()
                with torch.no_grad():
                    for param in model.parameters():
                        param.add_(param.grad, alpha=-0.1 if param is model.mu else -0.03)
            score = engine._masked_validation(model, xv, yv, loss_fn, deadline)
            mu = model.mu.detach().cpu().numpy().copy()
            if score is None or not np.isfinite(score) or not np.isfinite(mu).all() or (mu > -0.5).sum() < k:
                break
            rankings.append(mu)
            losses.append(score)
        if len(losses) != 3:
            continue
        mean = float(np.mean(losses))
        trials.append(dict(penalty=penalty, fold_losses=losses, masked_loss=mean))
        mu = np.mean(rankings, axis=0)
        if mean < best_loss and (mu > -0.5).sum() >= k:
            best_loss, best = mean, mu
    if best is None:
        raise TimeoutError("No complete finite three-fold STG ranking within the selection budget")
    return dict(
        feature_scores=dict(zip(X.columns, best.tolist())),
        source_fit_seconds=time.monotonic() - start,
        diagnostics=dict(
            stage="short_cv",
            trials=trials,
            native_count=int((best > -0.5).sum()),
            budget_converged=False,
            selection_mode="flagged_ranking_recovery",
            recovery_used=True,
            no_random_padding=True,
        ),
    )
