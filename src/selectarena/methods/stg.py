"""Cross-validated wide STG with the frozen, measured corrected search procedure."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from selectarena.methods.abstract import AbstractFeatureSelector


class STGFeatureSelector(AbstractFeatureSelector):
    """Wide stochastic gates selected by three-fold masked-head validation.

    Reference: Yamada, Lindenbaum, Negahban and Kluger. Feature Selection using
    Stochastic Gates. ICML 2020. https://proceedings.mlr.press/v119/yamada20a.html
    Implementation: own PyTorch implementation of the STG objective, with the
    explicitly documented SelectArena corrected search (docs/stg.md).

    Three 256-wide layers, Adam/SGD, tanh/leaky ReLU and training-fold-fitted
    z-score/RealMLP numerical scaling. The original trained head evaluates its
    top-k masked inputs; there is no separate selected-feature head refit.
    Finite rankings are sorted by raw mu. Count closeness and convergence are
    reported separately. Inadequate support raises instead of random padding.

    Default selection cap is 3600s, including up to 120s per fit. Deadline checks
    occur between minibatches; preprocessing is not preemptible. Optional cache
    reuse is independent of the downstream prediction model.
    """

    name = "STGFeatureSelector"
    feature_scoring_method = True
    CACHE_SETTINGS = ("protocol_version", "selection_seconds")
    CACHE_STATE = ("refined_diagnostics_",)
    CACHE_CODE_FILES = (
        "stg.py",
        "stg_engine.py",
        "stg_scaling.py",
        "stg_policy.py",
        "stg_search.py",
        "stg_pipeline.py",
        "stg_short.py",
        "stg_cache.py",
        "abstract.py",
    )

    def __init__(self, max_features, *, device="auto", selection_seconds=3600, **kwargs):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if not math.isfinite(selection_seconds) or not 0 < selection_seconds <= 3600:
            raise ValueError("selection_seconds must lie in (0, 3600]")
        kwargs["skip_random_fallback"] = True
        super().__init__(max_features=max_features, **kwargs)
        self.device = device
        self.selection_seconds = float(selection_seconds)
        self.protocol_version = "corrected-cv-1"
        self.refined_diagnostics_ = {}

    def _fit_feature_scoring(self, *, X, y, time_limit=None):
        from selectarena.methods.stg_cache import cached_selection

        budget = self.selection_seconds if time_limit is None else min(self.selection_seconds, float(time_limit))
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("STG requires a positive finite selection budget")
        return cached_selection(self, X, y, budget, self._search)

    def _search(self, *, X, y, time_limit):
        import torch

        from selectarena.methods.stg_pipeline import run_search

        if self.problem_type not in ("binary", "multiclass", "regression"):
            raise ValueError("STG supports binary, multiclass and regression tasks")
        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            devices = [torch.cuda.current_device()] if device == "cuda" else []
            with (
                torch.random.fork_rng(devices=devices),
                tempfile.TemporaryDirectory(prefix="selectarena_stg_") as directory,
            ):
                result = run_search(
                    X,
                    y,
                    self.max_features,
                    self.problem_type,
                    device,
                    time_limit,
                    Path(directory),
                    random_state=int(self.random_state or 0),
                    encoding_permutation_seed=self.encoding_permutation_seed,
                )
        except Exception as error:
            self.refined_diagnostics_ = dict(
                status="failed",
                protocol_version=self.protocol_version,
                error_type=type(error).__name__,
                error=str(error),
                target_features=int(self.max_features),
                input_features=int(X.shape[1]),
                nominal_search_seconds=time_limit,
                no_random_padding=True,
            )
            raise
        finally:
            torch.set_num_threads(previous_threads)
        self.refined_diagnostics_ = dict(
            result["diagnostics"],
            protocol_version=self.protocol_version,
            source_fit_seconds=result["source_fit_seconds"],
            trials=result["diagnostics"].get("trials", []),
        )
        return result["feature_scores"]

    def _fit_transform(self, X, y, **kwargs):
        result = super()._fit_transform(X=X, y=y, **kwargs)
        cache = getattr(self, "selection_cache_", {})
        if cache.get("enabled"):
            cache["fit_wall_seconds"] = self._feature_selection_fit_time
            self._feature_selection_fit_time = cache["source_fit_seconds"]
        return result

    def get_selection_diagnostics(self):
        return dict(self.refined_diagnostics_, cache=getattr(self, "selection_cache_", {}))
