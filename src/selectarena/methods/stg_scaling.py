"""Fold-local numerical preprocessing for STG."""

from __future__ import annotations

import warnings

import numpy as np


class RealMLPLibraryScaler:
    """Fit the actual pytabkit median/IQR/smooth-clip pipeline on fitting rows.

    Missing values are explicitly median-imputed before the numerical pipeline.
    Categorical ordinal coding remains the selector's separately fitted adapter.
    Neither policy claims to reproduce RealMLP's categorical embedding pipeline.
    """

    mode = "realmlp_library"

    def fit(self, X):
        import torch
        from pytabkit.models.data.data import DictDataset, TensorInfo
        from pytabkit.models.nn_models.models import PreprocessingFactory

        values = np.asarray(X, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.fill_ = np.nan_to_num(np.nanmedian(values, axis=0))
        values = np.where(np.isnan(values), self.fill_, values)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite RealMLP fitting features")
        self.constant_ = np.ptp(values, axis=0) == 0
        ds = DictDataset({"x_cont": torch.as_tensor(values)}, {"x_cont": TensorInfo(feat_shape=[values.shape[1]])})
        fitter = PreprocessingFactory(tfms=["median_center", "robust_scale", "smooth_clip"]).create(ds.tensor_infos)
        self.layer = fitter.fit(ds)
        return self

    def transform(self, X):
        import torch

        values = np.asarray(X, dtype=np.float32)
        values = np.where(np.isnan(values), self.fill_, values)
        with torch.no_grad():
            output = self.layer({"x_cont": torch.as_tensor(values)})["x_cont"].numpy().copy()
        output[:, self.constant_] = 0
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite RealMLP transformed features")
        return output
