from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from selectarena.methods import stg_engine as engine
from selectarena.methods.stg_policy import corrected_choice as guarded_choice
from selectarena.methods.stg_policy import make_selector, next_lambda


def test_benchmark_and_standard_pipelines_disable_padding():
    from selectarena.benchmark.fs_config import selector_and_config_from_string
    from selectarena.config import load_benchmark_config

    config = load_benchmark_config(Path(__file__).parents[1] / "configs/benchmark_stg.yaml")
    pipelines = config.feature_selection.pipelines()
    assert len(pipelines) == 5
    for pipeline in pipelines:
        assert pipeline.endswith("__nofallback")
        for name in (pipeline, pipeline.removesuffix("__nofallback")):
            selector, _ = selector_and_config_from_string(preprocessing_name=name)
            assert selector.name == "STGFeatureSelector" and selector.skip_random_fallback


def row(loss, counts, kind="calibrated", lam=1.0):
    return dict(
        valid=True,
        params={"target": 2, "lambda": lam},
        masked_loss=loss,
        fold_losses=[loss - 0.2, loss, loss + 0.2],
        counts=counts,
        below_folds=0,
        near_folds=sum(2 <= n <= 3 for n in counts),
        mean_excess=np.mean(np.array(counts) - 2),
        kind=kind,
    )


def test_large_fold_variance_cannot_excuse_worse_predictive_loss():
    old = row(1, [8] * 3, "incumbent")
    bad = row(1.1, [2] * 3)
    assert guarded_choice([old, bad])[0] is old
    good = row(0.9, [2] * 3)
    assert guarded_choice([old, good])[0] is good


def test_lambda_search_does_not_stop_at_predictively_bad_count_match():
    r = row(1.1, [2] * 3)
    assert next_lambda([r], 1, 2, 1.0) == 0.75


def test_dropout_is_wired_into_actual_network():
    m = engine._make_model(6, 1, [8] * 3, 0.5, dropout=0.2)
    assert sum(isinstance(x, torch.nn.Dropout) for x in m.modules()) == 3


def test_settling_precedes_head_minimum_and_rolls_back_overshoot(monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mu = torch.nn.Parameter(torch.tensor([-0.32, -0.32, -0.4, -0.4]))
            self.network = torch.nn.Linear(4, 1)

        def forward(self, x):
            return self.network(x * (self.mu + 0.5).clamp(0, 1))

        def regularizer(self):
            return self.mu.sum()

    monkeypatch.setattr(engine, "_make_model", lambda *a, **kw: Toy())
    obj = make_selector(2, "gate_fix", "regression", stage="corrected")
    obj.min_epochs = 100
    obj.min_optimizer_steps = 0
    obj.lambda_warmup_epochs = 0
    obj.patience = 5
    obj.max_epochs = 200
    obj.evaluate_every = 1
    obj._validation_loss = lambda *a: 1.0
    obj._masked_validation = lambda *a: 1.0
    x = torch.zeros(8, 4)
    y = torch.zeros(8, 1)
    params = dict(
        hidden_dims=[8] * 3,
        optimizer="sgd",
        momentum=0.0,
        learning_rate=0.001,
        gate_lr=0.1,
        batch_size=8,
        preserve_support=True,
        **{"lambda": 0.1},
    )
    _, r = obj._fit_trial((x, x, y, y), params, 1, 1, time.monotonic() + 30)
    assert r["first_settling_epoch"] < r["minimum_training_epochs"]
    assert r["selected_checkpoint"]["epoch"] >= 100
    assert r["selected_checkpoint"]["native_count"] == 2
    assert r["support_rollbacks"] > 0


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_training_losses_and_regularized_fit(problem):
    obj = make_selector(2, "gate_fix", problem, stage="corrected")
    obj.min_epochs = 1
    obj.min_optimizer_steps = 0
    obj.max_epochs = 3
    x = torch.randn(24, 6)
    y = torch.randn(24, 1) if problem == "regression" else torch.arange(24) % (3 if problem == "multiclass" else 2)
    p = dict(
        hidden_dims=[8] * 3,
        optimizer="adam",
        learning_rate=0.001,
        gate_lr=0.003,
        batch_size=8,
        dropout=0.1,
        weight_decay=0.01,
        **{"lambda": 0.1},
    )
    _, r = obj._fit_trial((x, x, y, y), p, 1 if problem == "regression" else int(y.max()) + 1, 3, time.monotonic() + 30)
    assert np.isfinite(r["history"][-1]["masked_validation_loss"])


@pytest.mark.parametrize("bad_index", [0, 1])
def test_nonfinite_unmasked_losses_invalidate_only_the_trial(bad_index):
    obj = make_selector(2, "gate_fix", "regression", stage="corrected")
    obj.max_epochs = 2
    losses = [0.2, 0.3]
    losses[bad_index] = float("inf")
    scores = iter([0.2, 0.3, *losses])
    obj._validation_loss = lambda *args: next(scores)
    obj._masked_validation = lambda *args: 0.1
    x, y = torch.zeros(8, 4), torch.zeros(8, 1)
    params = dict(hidden_dims=[8] * 3, optimizer="adam", learning_rate=0.001, gate_lr=0.003, batch_size=8)
    params["lambda"] = 0.1
    mu, trial = obj._fit_trial((x, x, y, y), params, 1, 3, time.monotonic() + 30)
    assert trial["status"] == "nonfinite_loss"
    assert mu is None and trial["selected_checkpoint"] is None and trial["ranking_checkpoint"] is None
    assert len(trial["history"]) == 1
    json.dumps(trial, allow_nan=False)


def test_cache_shares_ranking_and_preserves_rng(monkeypatch, tmp_path):
    import pandas as pd

    from selectarena.methods.stg import STGFeatureSelector
    from selectarena.methods.stg_cache import selection_key

    monkeypatch.setenv("SELECTARENA_STG_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("SELECTARENA_STG_CACHE_ROLE", "auto")
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(64, 5)), columns=list("abcde"))
    y = X.a + X.b

    def select():
        model = STGFeatureSelector(max_features=2, device="cpu", selection_seconds=15)
        result = model.fit_transform(X=X, y=y, problem_type="regression", eval_metric="rmse")
        assert result.shape == (64, 2)
        return model, list(result.columns)

    before = torch.random.get_rng_state()
    model, columns = select()
    assert torch.equal(before, torch.random.get_rng_state())
    assert not model.selection_cache_["hit"]
    assert selection_key(model, X, -y, 15.0) != model.selection_cache_["key"]
    monkeypatch.setenv("SELECTARENA_STG_CACHE_ROLE", "consumer")
    second, reused = select()
    assert second.selection_cache_["hit"] and columns == reused
    path = next(tmp_path.glob("*.json"))
    record = json.loads(path.read_text())
    record["scores"][0][1] = float("nan")
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid STG selection cache"):
        select()
