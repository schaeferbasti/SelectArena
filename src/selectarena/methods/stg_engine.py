"""STG training, gate stability and masked validation."""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from itertools import pairwise

import numpy as np

from selectarena.methods.abstract import AbstractFeatureSelector


def _make_model(
    input_dim,
    output_dim,
    hidden_dims,
    sigma,
    activation="tanh",
    negative_slope=0.01,
    initialization="current",
    dropout=0.0,
):
    if activation not in ("tanh", "leaky_relu"):
        raise ValueError("activation must be tanh or leaky_relu")
    import torch
    from torch import nn

    class GatedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.mu = nn.Parameter(0.01 * torch.randn(input_dim))
            layers = []
            for i, (left, right) in enumerate(pairwise((input_dim, *hidden_dims, output_dim))):
                layers.append(nn.Linear(left, right))
                if i < len(hidden_dims):
                    layers.append(nn.Tanh() if activation == "tanh" else nn.LeakyReLU(negative_slope))
                    if dropout:
                        layers.append(nn.Dropout(dropout))
            self.network = nn.Sequential(*layers)

        def forward(self, X):
            z = self.mu + sigma * torch.randn_like(self.mu) if self.training else self.mu
            return self.network(X * (z + 0.5).clamp(0, 1))

        def regularizer(self):
            return (0.5 * (1 + torch.erf((self.mu + 0.5) / (sigma * math.sqrt(2))))).mean()

    model = GatedMLP()
    if initialization == "stg_public":
        # Match the distribution in runopti/stg, not its particular rejection RNG.
        for layer in model.network.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, mean=0.0, std=1.0, a=-0.2, b=0.2)
                nn.init.zeros_(layer.bias)
    elif initialization != "current":
        raise ValueError("Unknown initialization")
    return model


def _gate_snapshot(mu, sigma):
    from scipy.special import ndtr

    mu = np.asarray(mu, dtype=float)
    gates, probabilities = np.clip(mu + 0.5, 0, 1), ndtr((mu + 0.5) / sigma)
    return gates, probabilities


def _stability(window, tolerance):
    """Require stable support, deterministic gates AND stochastic open probabilities."""
    gates = np.stack([s[0] for s in window])
    probabilities = np.stack([s[1] for s in window])
    support_stable = bool(np.all((gates > 0) == (gates[-1] > 0)))
    gate_change = float(np.ptp(gates, axis=0).max())
    probability_change = float(np.ptp(probabilities, axis=0).max())
    return support_stable and max(gate_change, probability_change) <= tolerance, gate_change, probability_change


def _epoch_deadline(start, now, epoch, planned, hard, required_epochs):
    """Protect a usable training horizon, bounded by the actual group/outer deadline."""
    seconds_per_epoch = (now - start) / epoch
    return min(hard, max(planned, start + 1.25 * seconds_per_epoch * required_epochs))


class STGTrialEngine(AbstractFeatureSelector):
    """Internal training kernel, not a separately registered selector."""

    def __init__(
        self,
        max_features,
        *,
        lambdas=(0.1, 1.0),
        architectures=((128, 64, 32), (128, 128, 64, 32), (128, 128, 64, 32, 16)),
        learning_rates=(0.001, 0.003, 0.01),
        max_lambda_trials=8,
        sigma=0.5,
        val_fraction=0.2,
        max_epochs=2000,
        min_epochs=500,
        patience=100,
        gate_window=50,
        evaluate_every=10,
        gate_tolerance=0.02,
        budget_tolerance=0.1,
        min_delta=1e-4,
        batch_size=256,
        max_batch_size=8192,
        max_batches_per_epoch=32,
        weight_decay=1e-3,
        device="auto",
        recovery_fraction=0.35,
        ranking_min_epochs=10,
        ranking_tolerance=0.1,
        screening_epochs=100,
        max_search_trials=18,
        refinement_groups=3,
        recovery_trials=3,
        search_strategy="bounded",
        record_learning_curves=False,
        lambda_warmup_epochs=0,
        min_optimizer_steps=0,
        batch_sizes=None,
        gate_learning_rate=None,
        activations=("tanh",),
        leaky_relu_slope=0.01,
        recovery_width_scale=0.5,
        optimizer_options=("adam",),
        normalization_options=("zscore",),
        sgd_learning_rates=(0.1, 1.0, 10.0),
        sgd_momentum=0.9,
        **kwargs,
    ):
        super().__init__(max_features=max_features, **kwargs)
        self.optimizer_options, self.normalization_options = tuple(optimizer_options), tuple(normalization_options)
        self.sgd_learning_rates, self.sgd_momentum = tuple(sgd_learning_rates), sgd_momentum
        if not self.optimizer_options or not set(self.optimizer_options) <= {"adam", "sgd"}:
            raise ValueError("Invalid optimizer options")
        if not self.normalization_options or not set(self.normalization_options) <= {"zscore", "realmlp_numeric"}:
            raise ValueError("Invalid normalization options")
        if len(set(self.optimizer_options)) != len(self.optimizer_options) or len(
            set(self.normalization_options)
        ) != len(self.normalization_options):
            raise ValueError("Repeated search family")
        if (
            not 0 <= sgd_momentum < 1
            or ("sgd" in self.optimizer_options and len(self.sgd_learning_rates) != len(learning_rates))
            or any(not math.isfinite(v) or v <= 0 for v in self.sgd_learning_rates)
        ):
            raise ValueError("Invalid SGD settings")
        self.lambdas = tuple(float(x) for x in lambdas)
        self.architectures = tuple(tuple(dims) for dims in architectures)
        self.learning_rates = tuple(float(x) for x in learning_rates)
        self.activations = tuple(activations)
        if (
            not self.activations
            or len(set(self.activations)) != len(self.activations)
            or any(a not in ("tanh", "leaky_relu") for a in self.activations)
        ):
            raise ValueError("activations must contain distinct tanh/leaky_relu values")
        if not np.isfinite(leaky_relu_slope) or not 0 < leaky_relu_slope < 1:
            raise ValueError("leaky_relu_slope must lie in (0, 1)")
        if not np.isfinite(recovery_width_scale) or not 0 < recovery_width_scale <= 1:
            raise ValueError("recovery_width_scale must lie in (0, 1]")
        self.leaky_relu_slope, self.recovery_width_scale = leaky_relu_slope, recovery_width_scale
        self.batch_sizes = tuple(batch_sizes) if batch_sizes is not None else (batch_size,)
        if not self.batch_sizes or any(not isinstance(x, int) or x < 1 or x > max_batch_size for x in self.batch_sizes):
            raise ValueError("batch_sizes must contain positive integers not exceeding max_batch_size")
        if not self.lambdas or any(not np.isfinite(x) or x <= 0 for x in self.lambdas):
            raise ValueError("lambdas must be a nonempty sequence of finite positive values")
        if len(set(self.lambdas)) != len(self.lambdas):
            raise ValueError("initial lambdas must be distinct")
        if not self.architectures or any(
            not 3 <= len(dims) <= 5 or any(not isinstance(d, int) or d < 1 for d in dims) for dims in self.architectures
        ):
            raise ValueError("architectures must have 3 to 5 positive integer hidden-layer widths")
        if not self.learning_rates or any(not np.isfinite(x) or x <= 0 for x in self.learning_rates):
            raise ValueError("learning_rates must be finite and positive")
        if not np.isfinite(sigma) or sigma <= 0 or not 0 < val_fraction < 1:
            raise ValueError("sigma must be positive and val_fraction must lie in (0, 1)")
        if any(
            not isinstance(x, int) or x < 1
            for x in (
                max_epochs,
                min_epochs,
                patience,
                batch_size,
                max_batch_size,
                gate_window,
                evaluate_every,
                max_lambda_trials,
            )
        ):
            raise ValueError("epoch, batch and trial settings must be positive integers")
        if max_batch_size < batch_size or (
            max_batches_per_epoch is not None
            and (not isinstance(max_batches_per_epoch, int) or max_batches_per_epoch < 1)
        ):
            raise ValueError("max_batch_size must cover batch_size; max_batches_per_epoch must be positive or None")
        if min_epochs > max_epochs or gate_window < evaluate_every or gate_window % evaluate_every:
            raise ValueError("min_epochs must not exceed max_epochs; gate_window must be a multiple of evaluate_every")
        if max_lambda_trials < len(self.lambdas):
            raise ValueError("max_lambda_trials must accommodate every initial lambda")
        if any(not np.isfinite(x) or x < 0 for x in (min_delta, weight_decay, gate_tolerance, budget_tolerance)):
            raise ValueError("tolerances and weight_decay must be finite and nonnegative")
        if device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda or auto")
        if not 0 < recovery_fraction < 1 or ranking_min_epochs < 1 or ranking_tolerance < 0:
            raise ValueError("recovery_fraction must lie in (0,1); ranking settings must be positive/nonnegative")
        if any(
            not isinstance(x, int) or x < 1
            for x in (screening_epochs, max_search_trials, refinement_groups, recovery_trials)
        ):
            raise ValueError("screening and search limits must be positive integers")
        if max_search_trials < len(self.architectures) * len(self.learning_rates) * len(self.activations) + 2:
            raise ValueError("max_search_trials must cover the screening grid and leave refinement/recovery trials")
        if search_strategy not in ("bounded", "calibrated"):
            raise ValueError("search_strategy must be bounded or calibrated")
        if not isinstance(lambda_warmup_epochs, int) or not 0 <= lambda_warmup_epochs <= min_epochs:
            raise ValueError("lambda_warmup_epochs must be an integer between zero and min_epochs")
        if not isinstance(record_learning_curves, bool):
            raise ValueError("record_learning_curves must be boolean")
        if not isinstance(min_optimizer_steps, int) or min_optimizer_steps < 0:
            raise ValueError("min_optimizer_steps must be a nonnegative integer")
        if gate_learning_rate is not None and (not np.isfinite(gate_learning_rate) or gate_learning_rate <= 0):
            raise ValueError("gate_learning_rate must be finite and positive or None")
        if (
            search_strategy == "calibrated"
            and max_search_trials
            < len(self.architectures) * len(self.learning_rates) * len(self.activations) * len(self.batch_sizes) + 2
        ):
            raise ValueError("calibrated search must cover the architecture/rate/batch grid and refinement")
        self.sigma, self.val_fraction = sigma, val_fraction
        self.max_epochs, self.min_epochs, self.patience = max_epochs, min_epochs, patience
        self.gate_window, self.evaluate_every = gate_window, evaluate_every
        self.gate_tolerance, self.budget_tolerance = gate_tolerance, budget_tolerance
        self.max_lambda_trials, self.device = max_lambda_trials, device
        self.min_delta, self.batch_size, self.weight_decay = min_delta, batch_size, weight_decay
        self.max_batch_size, self.max_batches_per_epoch = max_batch_size, max_batches_per_epoch
        self.recovery_fraction, self.ranking_min_epochs, self.ranking_tolerance = (
            recovery_fraction,
            ranking_min_epochs,
            ranking_tolerance,
        )
        self.screening_epochs, self.max_search_trials = screening_epochs, max_search_trials
        self.refinement_groups, self.recovery_trials = refinement_groups, recovery_trials
        self.search_strategy = search_strategy
        self.record_learning_curves = record_learning_curves
        self.lambda_warmup_epochs = lambda_warmup_epochs
        self.min_optimizer_steps = min_optimizer_steps
        self.gate_learning_rate = gate_learning_rate

    @classmethod
    def wide_three_layer(cls, max_features, *, width=256, **kwargs):
        """Three equally wide hidden layers, two activations and an explicit lambda grid.

        All grid values are attempted for each shortlisted activation before
        adaptive lambda refinement, unless the selection deadline is exhausted.
        Recovery preserves the configured width and three-layer depth.
        """
        if not isinstance(width, int) or width < 1:
            raise ValueError("width must be a positive integer")
        settings = dict(
            architectures=((width, width, width),),
            activations=("tanh", "leaky_relu"),
            lambdas=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
            max_lambda_trials=9,
            learning_rates=(0.001, 0.003, 0.01),
            batch_sizes=(128, 512),
            max_search_trials=36,
            refinement_groups=2,
            recovery_width_scale=1.0,
            search_strategy="calibrated",
            screening_epochs=30,
            min_epochs=100,
            min_optimizer_steps=500,
            patience=30,
            lambda_warmup_epochs=50,
            record_learning_curves=True,
        )
        settings.update(kwargs)
        if settings["architectures"] != ((width, width, width),) or settings["recovery_width_scale"] != 1.0:
            raise ValueError("wide_three_layer requires the same three wide layers in all phases")
        return cls(max_features=max_features, **settings)

    def _batch_size(self, n_train, base=None):
        base = self.batch_size if base is None else base
        if self.max_batches_per_epoch is None:
            return base
        target = math.ceil(n_train / self.max_batches_per_epoch)
        rounded = base * math.ceil(target / base)
        return max(base, min(self.max_batch_size, rounded))

    def _prepare_data(self, X_train, X_val, y_train, y_val, normalization="zscore"):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        encoded, _ = self._preprocess(X_train, encode_ordinal=True)
        validation = X_val.copy()
        for col in X_train.select_dtypes(include=["object", "category"]).columns:
            present = X_train[col].notna()
            mapping = dict(zip(X_train.loc[present, col], encoded.loc[present, col], strict=True))
            validation[col] = validation[col].astype(object).map(mapping).fillna(-1).where(X_val[col].notna())
        imputer, scaler = SimpleImputer(keep_empty_features=True), StandardScaler()
        train = scaler.fit_transform(imputer.fit_transform(encoded)).astype(np.float32)
        val = scaler.transform(imputer.transform(validation)).astype(np.float32)
        if normalization in ("realmlp_numeric", "realmlp_mean"):
            from .stg_scaling import RealMLPLibraryScaler

            cats = X_train.select_dtypes(include=["object", "category"]).columns
            numeric = [i for i, col in enumerate(X_train.columns) if col not in cats]
            if numeric:
                raw_train = encoded.iloc[:, numeric].to_numpy(dtype=np.float32)
                raw_val = validation.iloc[:, numeric].to_numpy(dtype=np.float32)
                if normalization == "realmlp_mean":
                    # Match the evaluator's mean-imputation choice for numerical
                    # values, without pretending to reproduce its extra indicators.
                    count = np.sum(~np.isnan(raw_train), axis=0)
                    fill = np.divide(
                        np.nansum(raw_train, axis=0),
                        count,
                        out=np.zeros(raw_train.shape[1], dtype=np.float32),
                        where=count > 0,
                    )
                    raw_train = np.where(np.isnan(raw_train), fill, raw_train)
                    raw_val = np.where(np.isnan(raw_val), fill, raw_val)
                robust = RealMLPLibraryScaler().fit(raw_train)
                train[:, numeric] = robust.transform(raw_train)
                val[:, numeric] = robust.transform(raw_val)
        elif normalization != "zscore":
            raise ValueError("Unknown normalization")
        regression = self.problem_type == "regression"
        dtype = np.float32 if regression else np.int64
        train_y, val_y = y_train.to_numpy(dtype=dtype), y_val.to_numpy(dtype=dtype)
        if regression:
            mean, std = float(train_y.mean()), float(train_y.std())
            std = std if std > 0 else 1.0
            train_y, val_y = ((train_y - mean) / std)[:, None], ((val_y - mean) / std)[:, None]
        return train, val, train_y, val_y

    def _validation_loss(self, model, X, y, loss_fn, deadline):
        import torch

        model.eval()
        total = torch.zeros((), device=X.device)
        batch_size = getattr(self, "effective_batch_size_", self.batch_size)
        with torch.no_grad():
            for offset in range(0, len(X), batch_size):
                if time.monotonic() >= deadline:
                    return None
                batch = slice(offset, offset + batch_size)
                total += loss_fn(model(X[batch]), y[batch]) * len(X[batch])
        return float(total) / len(X)

    def _masked_validation(self, model, X, y, loss_fn, deadline):
        import torch

        model.eval()
        with torch.no_grad():
            order = torch.argsort(model.mu, descending=True, stable=True)
            gates = (model.mu + 0.5).clamp(0, 1).clone()
            gates[order[self.max_features :]] = 0
            total = torch.zeros((), device=X.device)
            batch_size = getattr(self, "effective_batch_size_", self.batch_size)
            for offset in range(0, len(X), batch_size):
                if time.monotonic() >= deadline:
                    return None
                batch = slice(offset, offset + batch_size)
                total += loss_fn(model.network(X[batch] * gates), y[batch]) * len(X[batch])
            return float(total) / len(X)

    def _fit_trial(self, data, params, output_dim, seed, deadline, *, hard_deadline=None):
        import torch

        X_train, X_val, y_train, y_val = data
        started = time.monotonic()
        hard_deadline = deadline if hard_deadline is None else hard_deadline
        planned_seconds = deadline - started
        planned_seconds = planned_seconds if math.isfinite(planned_seconds) else None
        batch_size = params.get("batch_size", getattr(self, "effective_batch_size_", self.batch_size))
        gate_lr = params.get("gate_lr", self.gate_learning_rate or params["learning_rate"])
        minimum_steps = self.min_optimizer_steps
        if self.search_strategy == "calibrated":
            # Gate mu starts near zero and must move about .5 before it can close.
            # This is a conservative update floor, not a fixed-step Adam model.
            minimum_steps = max(minimum_steps, math.ceil(0.5 / gate_lr))
        minimum_epochs = max(self.min_epochs, math.ceil(minimum_steps / math.ceil(len(X_train) / batch_size)))
        torch.random.default_generator.manual_seed(seed)
        if X_train.is_cuda:
            torch.cuda.default_generators[X_train.device.index].manual_seed(seed)
        model = _make_model(
            X_train.shape[1],
            output_dim,
            params["hidden_dims"],
            self.sigma,
            params.get("activation", self.activations[0]),
            self.leaky_relu_slope,
            params.get("initialization", "current"),
            params.get("dropout", 0.0),
        ).to(X_train.device)
        parameters = (
            model.parameters()
            if self.gate_learning_rate is None
            else [
                {"params": model.network.parameters(), "lr": params["learning_rate"]},
                {"params": [model.mu], "lr": gate_lr},
            ]
        )
        if getattr(self, "audit_arm", "control") == "gate_fix":
            parameters = [
                {
                    "params": model.network.parameters(),
                    "lr": params["learning_rate"],
                    "weight_decay": params.get("weight_decay", self.weight_decay),
                },
                {"params": [model.mu], "lr": gate_lr, "weight_decay": 0.0},
            ]
        optimizer = (
            torch.optim.Adam(parameters, lr=params["learning_rate"], weight_decay=self.weight_decay)
            if params.get("optimizer", "adam") == "adam"
            else torch.optim.SGD(
                parameters,
                lr=params["learning_rate"],
                momentum=params.get("momentum", self.sgd_momentum),
                weight_decay=self.weight_decay,
            )
        )
        loss_fn = torch.nn.MSELoss() if self.problem_type == "regression" else torch.nn.CrossEntropyLoss()
        window = deque(maxlen=self.gate_window // self.evaluate_every + 1)
        best_state, best_record, last_record, terminal_state = None, None, None, None
        near_record = None
        calibration_started_step = None
        gate_settling_started = False
        first_settling_epoch = None
        support_checkpoint = None
        support_rollbacks = 0
        calibration_extra_steps = params.get("calibration_extra_steps", 1500)
        best_key, patience_loss, stale = (math.inf, math.inf), math.inf, 0
        history, status, epochs, optimizer_steps = [], "max_epochs", 0, 0
        learning_rate_reductions, last_rate_change = 0, -self.gate_window
        ranking_record, ranking_key = None, (math.inf, math.inf)
        epoch_limit = min(self.max_epochs, params.get("epoch_limit", self.max_epochs))
        upper = self.max_features + math.ceil(self.max_features * self.budget_tolerance)
        for epoch in range(1, epoch_limit + 1):
            if time.monotonic() >= deadline:
                status = "time_limit"
                break
            model.train()
            order = torch.randperm(len(X_train), device=X_train.device)
            train_total = torch.zeros((), device=X_train.device)
            train_prediction_total = torch.zeros((), device=X_train.device)
            coefficient = params["lambda"] * min(1.0, epoch / max(1, self.lambda_warmup_epochs))
            for offset in range(0, len(order), batch_size):
                if time.monotonic() >= deadline:
                    status = "time_limit"
                    break
                indices = order[offset : offset + batch_size]
                optimizer.zero_grad()
                prediction_loss = loss_fn(model(X_train[indices]), y_train[indices])
                loss = prediction_loss + coefficient * model.regularizer()
                loss.backward()
                if params.get("gradient_clip_norm") is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip_norm"])
                optimizer.step()
                optimizer_steps += 1
                train_total += loss.detach() * len(indices)
                train_prediction_total += prediction_loss.detach() * len(indices)
            if status != "max_epochs":
                break
            if not torch.isfinite(train_total) or not torch.isfinite(train_prediction_total):
                status = "nonfinite_loss"
                break
            epochs = epoch
            evaluation_stride = self.evaluate_every
            current_count = int((model.mu.detach() > -0.5).sum())
            if current_count <= max(4 * self.max_features, self.max_features + 20):
                evaluation_stride = 1
            # Support control starts before the minimum prediction-head horizon.
            # Restore the complete model and optimizer, never random/closed padding.
            if current_count < self.max_features and support_checkpoint is not None:
                if support_rollbacks < 3:
                    model.load_state_dict(support_checkpoint[0])
                    optimizer.load_state_dict(copy.deepcopy(support_checkpoint[1]))
                    support_rollbacks += 1
                    optimizer.param_groups[-1]["lr"] *= 0.1**support_rollbacks
                    window.clear()
                    evaluation_stride = 1
                else:
                    status = "support_rollback_exhausted"
                    break
            if epoch % evaluation_stride and epoch != epoch_limit:
                continue
            native_value = self._validation_loss(model, X_val, y_val, loss_fn, deadline)
            masked_value = self._masked_validation(model, X_val, y_val, loss_fn, deadline)
            value = native_value if getattr(self, "audit_arm", "control") == "control" else masked_value
            if native_value is None or masked_value is None:
                status = "time_limit"
                break
            if not math.isfinite(native_value) or not math.isfinite(masked_value):
                status = "nonfinite_loss"
                break
            training_loss = (
                self._validation_loss(model, X_train, y_train, loss_fn, deadline)
                if self.record_learning_curves
                else None
            )
            mu = model.mu.detach().cpu().numpy().copy()
            # A finite masked score can hide divergence in the unmasked head.
            # Reject the fold before any nonfinite diagnostics reach strict JSON.
            if not np.isfinite(mu).all() or (training_loss is not None and not math.isfinite(training_loss)):
                status = "nonfinite_loss"
                break
            gates, probabilities = _gate_snapshot(mu, self.sigma)
            # Keep the stability window in epochs even when count checks become more frequent.
            if epoch % self.evaluate_every == 0:
                window.append((gates, probabilities))
            check_window = list(window)
            if epoch % self.evaluate_every:
                check_window.append((gates, probabilities))
            stable, gate_change, probability_change = _stability(check_window, self.gate_tolerance)
            converged = epoch >= minimum_epochs and len(window) == window.maxlen and stable
            count = int(np.sum(gates > 0))
            if self.max_features <= count <= upper and not gate_settling_started:
                optimizer.param_groups[-1]["lr"] *= 0.1
                gate_settling_started = True
                first_settling_epoch = epoch
            if self.max_features <= count <= max(4 * self.max_features, self.max_features + 20):
                support_checkpoint = (
                    {name: tensor.detach().clone() for name, tensor in model.state_dict().items()},
                    copy.deepcopy(optimizer.state_dict()),
                )
            matched = converged and self.max_features <= count <= upper
            observed_now = time.monotonic()
            horizon = min(epoch_limit, minimum_epochs + self.gate_window + self.patience)
            deadline = _epoch_deadline(started, observed_now, epoch, deadline, hard_deadline, horizon)
            if self.max_features <= count <= upper and not converged and epoch >= minimum_epochs:
                # Keep training the promising lambda rather than switching architecture.
                deadline = _epoch_deadline(
                    started,
                    observed_now,
                    epoch,
                    deadline,
                    hard_deadline,
                    min(epoch_limit, epoch + self.gate_window + self.patience),
                )
            record = {
                "epoch": epoch,
                "validation_loss": value,
                "native_validation_loss": native_value,
                "masked_validation_loss": masked_value,
                "training_objective": float(train_total) / len(X_train),
                "training_prediction_loss_stochastic": float(train_prediction_total) / len(X_train),
                "training_prediction_loss": training_loss,
                "regularization_coefficient": coefficient,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gate_learning_rate": optimizer.param_groups[-1]["lr"],
                "native_count": count,
                "zero_gates": int(np.sum(gates == 0)),
                "one_gates": int(np.sum(gates == 1)),
                "expected_active": float(probabilities.sum()),
                "gate_change": gate_change,
                "probability_change": probability_change,
                "converged": converged,
                "budget_matched": matched,
                "window_complete": len(window) == window.maxlen,
            }
            history.append(record)
            last_record = dict(record, mu=mu.tolist(), gates=gates.tolist(), open_probabilities=probabilities.tolist())
            if epoch >= minimum_epochs and self.max_features <= count <= upper:
                if near_record is None or (not matched, value) < (
                    not near_record["budget_matched"],
                    near_record["masked_validation_loss"],
                ):
                    near_record = last_record
            ranking_minimum = (
                max(self.ranking_min_epochs, minimum_epochs)
                if self.search_strategy == "calibrated"
                else self.ranking_min_epochs
            )
            if (
                epoch >= ranking_minimum
                and np.isfinite(mu).all()
                and np.ptp(mu) > 1e-8
                and (not params.get("preserve_support", False) or count >= self.max_features)
            ):
                key_rank = (count - self.max_features, value)
                if key_rank < ranking_key:
                    ranking_record, ranking_key = last_record, key_rank
            terminal_state = (
                {name: tensor.detach().clone() for name, tensor in model.state_dict().items()} if matched else None
            )
            key = (
                (count - self.max_features, value)
                if getattr(self, "audit_arm", "control") == "control"
                else (value, count - self.max_features)
            )
            if matched and key < best_key:
                best_key, best_record = key, last_record
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            if epoch < minimum_epochs:
                patience_loss, stale = math.inf, 0
            elif value < patience_loss - self.min_delta:
                patience_loss, stale = value, 0
            else:
                stale += evaluation_stride
            if matched and stale >= self.patience:
                status = "budget_stable_predictive_plateau"
                break
            stopping_patience = self.patience
            if self.search_strategy == "calibrated" and self.max_features <= count <= upper and not converged:
                stopping_patience += 3 * self.patience
                if (
                    stale >= self.patience
                    and learning_rate_reductions < 2
                    and epoch - last_rate_change >= self.gate_window
                ):
                    optimizer.param_groups[-1]["lr"] *= 0.3
                    learning_rate_reductions += 1
                    last_rate_change, stale = epoch, 0
            if self.search_strategy == "calibrated" and learning_rate_reductions:
                stopping_patience = max(stopping_patience, self.gate_window)
            if (
                self.search_strategy == "calibrated"
                and count == 0
                and stable
                and len(window) == window.maxlen
                and epoch >= max(2 * self.gate_window, self.lambda_warmup_epochs + self.gate_window)
            ):
                status = "collapsed_gates_pruned"
                break
            if epoch >= minimum_epochs and stale >= stopping_patience:
                if calibration_started_step is None:
                    calibration_started_step = optimizer_steps
                if optimizer_steps - calibration_started_step >= calibration_extra_steps:
                    status = "gate_calibration_exhausted"
                    break
            if epoch >= minimum_epochs and count < self.max_features:
                status = "support_boundary_reached"
                break
        # The recorded masked loss is from this exact trained head, without a refit.
        # Selected mu is sufficient for this experiment's feature-only output.
        if status != "nonfinite_loss" and near_record is not None:
            best_record = near_record
            best_state = None
        selected_mu = np.asarray(best_record["mu"]) if best_record else None
        if (
            status == "nonfinite_loss"
            or last_record is None
            or (getattr(self, "audit_arm", "control") == "control" and not last_record["budget_matched"])
        ):
            best_state, best_record = None, None
        elif best_record is not None and getattr(self, "audit_arm", "control") == "control":
            a, b = np.asarray(best_record["gates"]), np.asarray(last_record["gates"])
            pa, pb = np.asarray(best_record["open_probabilities"]), np.asarray(last_record["open_probabilities"])
            if (
                not np.array_equal(a > 0, b > 0)
                or max(np.max(np.abs(a - b)), np.max(np.abs(pa - pb))) > self.gate_tolerance
            ):
                best_state, best_record = terminal_state, last_record
        if best_state is not None:
            model.load_state_dict(best_state)
            selected_mu = model.mu.detach().cpu().numpy().copy()
        result = dict(
            params,
            seed=seed,
            epochs=epochs,
            optimizer_steps=optimizer_steps,
            minimum_training_epochs=minimum_epochs,
            gate_learning_rate=gate_lr,
            learning_rate_reductions=learning_rate_reductions,
            status=status,
            history=history,
            budget_matched=bool(best_record and best_record["budget_matched"]),
            converged=last_record is not None and last_record["converged"],
            native_count=best_record["native_count"] if best_record else None,
            best_epoch=best_record["epoch"] if best_record else None,
            validation_loss=best_record["validation_loss"] if best_record else None,
            calibration_count=last_record["native_count"] if last_record and last_record["converged"] else None,
            selected_checkpoint=best_record,
            terminal_checkpoint=last_record,
            terminal_native_count=last_record["native_count"] if last_record else None,
            terminal_gate_change=last_record["gate_change"] if last_record else None,
            terminal_probability_change=last_record["probability_change"] if last_record else None,
            elapsed_seconds=time.monotonic() - started,
            effective_batch_size=batch_size,
            planned_seconds=planned_seconds,
            ranking_checkpoint=ranking_record if status != "nonfinite_loss" else None,
            calibration_started_step=calibration_started_step,
            calibration_extra_steps=calibration_extra_steps,
            gate_settling_started=gate_settling_started,
            first_settling_epoch=first_settling_epoch,
            support_rollbacks=support_rollbacks,
        )
        return selected_mu, result


class InitialTrial(STGTrialEngine):
    def _fit_trial(self, data, params, output_dim, seed, deadline, *, hard_deadline=None):
        import torch

        X_train, X_val, y_train, y_val = data
        started = time.monotonic()
        hard_deadline = deadline if hard_deadline is None else hard_deadline
        planned_seconds = deadline - started
        planned_seconds = planned_seconds if math.isfinite(planned_seconds) else None
        batch_size = params.get("batch_size", getattr(self, "effective_batch_size_", self.batch_size))
        gate_lr = params.get("gate_lr", self.gate_learning_rate or params["learning_rate"])
        minimum_steps = self.min_optimizer_steps
        if self.search_strategy == "calibrated":
            # Gate mu starts near zero and must move about .5 before it can close.
            # This is a conservative update floor, not a fixed-step Adam model.
            minimum_steps = max(minimum_steps, math.ceil(0.5 / gate_lr))
        minimum_epochs = max(self.min_epochs, math.ceil(minimum_steps / math.ceil(len(X_train) / batch_size)))
        torch.random.default_generator.manual_seed(seed)
        if X_train.is_cuda:
            torch.cuda.default_generators[X_train.device.index].manual_seed(seed)
        model = _make_model(
            X_train.shape[1],
            output_dim,
            params["hidden_dims"],
            self.sigma,
            params.get("activation", self.activations[0]),
            self.leaky_relu_slope,
        ).to(X_train.device)
        parameters = (
            model.parameters()
            if self.gate_learning_rate is None
            else [
                {"params": model.network.parameters(), "lr": params["learning_rate"]},
                {"params": [model.mu], "lr": gate_lr},
            ]
        )
        if getattr(self, "audit_arm", "control") == "gate_fix":
            parameters = [
                {
                    "params": model.network.parameters(),
                    "lr": params["learning_rate"],
                    "weight_decay": self.weight_decay,
                },
                {"params": [model.mu], "lr": gate_lr, "weight_decay": 0.0},
            ]
        optimizer = (
            torch.optim.Adam(parameters, lr=params["learning_rate"], weight_decay=self.weight_decay)
            if params.get("optimizer", "adam") == "adam"
            else torch.optim.SGD(
                parameters, lr=params["learning_rate"], momentum=self.sgd_momentum, weight_decay=self.weight_decay
            )
        )
        loss_fn = torch.nn.MSELoss() if self.problem_type == "regression" else torch.nn.CrossEntropyLoss()
        window = deque(maxlen=self.gate_window // self.evaluate_every + 1)
        best_state, best_record, last_record, terminal_state = None, None, None, None
        best_key, patience_loss, stale = (math.inf, math.inf), math.inf, 0
        history, status, epochs, optimizer_steps = [], "max_epochs", 0, 0
        learning_rate_reductions, last_rate_change = 0, -self.gate_window
        ranking_record, ranking_key = None, (True, math.inf)
        epoch_limit = min(self.max_epochs, params.get("epoch_limit", self.max_epochs))
        upper = self.max_features + math.ceil(self.max_features * self.budget_tolerance)
        for epoch in range(1, epoch_limit + 1):
            if time.monotonic() >= deadline:
                status = "time_limit"
                break
            model.train()
            order = torch.randperm(len(X_train), device=X_train.device)
            train_total = torch.zeros((), device=X_train.device)
            train_prediction_total = torch.zeros((), device=X_train.device)
            coefficient = params["lambda"] * min(1.0, epoch / max(1, self.lambda_warmup_epochs))
            for offset in range(0, len(order), batch_size):
                if time.monotonic() >= deadline:
                    status = "time_limit"
                    break
                indices = order[offset : offset + batch_size]
                optimizer.zero_grad()
                prediction_loss = loss_fn(model(X_train[indices]), y_train[indices])
                loss = prediction_loss + coefficient * model.regularizer()
                loss.backward()
                if params.get("gradient_clip_norm") is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip_norm"])
                optimizer.step()
                optimizer_steps += 1
                train_total += loss.detach() * len(indices)
                train_prediction_total += prediction_loss.detach() * len(indices)
            if status != "max_epochs":
                break
            if not torch.isfinite(train_total):
                status = "nonfinite_loss"
                break
            epochs = epoch
            if epoch % self.evaluate_every and epoch != epoch_limit:
                continue
            native_value = self._validation_loss(model, X_val, y_val, loss_fn, deadline)
            masked_value = self._masked_validation(model, X_val, y_val, loss_fn, deadline)
            value = native_value if getattr(self, "audit_arm", "control") == "control" else masked_value
            if (
                native_value is None
                or masked_value is None
                or not math.isfinite(native_value)
                or not math.isfinite(masked_value)
            ):
                status = "time_limit" if native_value is None or masked_value is None else "nonfinite_loss"
                break
            training_loss = (
                self._validation_loss(model, X_train, y_train, loss_fn, deadline)
                if self.record_learning_curves
                else None
            )
            mu = model.mu.detach().cpu().numpy().copy()
            if not np.isfinite(mu).all() or (training_loss is not None and not math.isfinite(training_loss)):
                status = "nonfinite_loss"
                break
            gates, probabilities = _gate_snapshot(mu, self.sigma)
            window.append((gates, probabilities))
            stable, gate_change, probability_change = _stability(window, self.gate_tolerance)
            converged = epoch >= minimum_epochs and len(window) == window.maxlen and stable
            count = int(np.sum(gates > 0))
            matched = converged and self.max_features <= count <= upper
            observed_now = time.monotonic()
            horizon = min(epoch_limit, minimum_epochs + self.gate_window + self.patience)
            deadline = _epoch_deadline(started, observed_now, epoch, deadline, hard_deadline, horizon)
            if self.max_features <= count <= upper and not converged and epoch >= minimum_epochs:
                # Keep training the promising lambda rather than switching architecture.
                deadline = _epoch_deadline(
                    started,
                    observed_now,
                    epoch,
                    deadline,
                    hard_deadline,
                    min(epoch_limit, epoch + self.gate_window + self.patience),
                )
            record = {
                "epoch": epoch,
                "validation_loss": value,
                "native_validation_loss": native_value,
                "masked_validation_loss": masked_value,
                "training_objective": float(train_total) / len(X_train),
                "training_prediction_loss_stochastic": float(train_prediction_total) / len(X_train),
                "training_prediction_loss": training_loss,
                "regularization_coefficient": coefficient,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gate_learning_rate": optimizer.param_groups[-1]["lr"],
                "native_count": count,
                "zero_gates": int(np.sum(gates == 0)),
                "one_gates": int(np.sum(gates == 1)),
                "expected_active": float(probabilities.sum()),
                "gate_change": gate_change,
                "probability_change": probability_change,
                "converged": converged,
                "budget_matched": matched,
                "window_complete": len(window) == window.maxlen,
            }
            history.append(record)
            last_record = dict(record, mu=mu.tolist(), gates=gates.tolist(), open_probabilities=probabilities.tolist())
            ranking_minimum = (
                max(self.ranking_min_epochs, minimum_epochs)
                if self.search_strategy == "calibrated"
                else self.ranking_min_epochs
            )
            if (
                epoch >= ranking_minimum
                and np.isfinite(mu).all()
                and np.ptp(mu) > 1e-8
                and (not params.get("preserve_support", False) or count >= self.max_features)
            ):
                key_rank = (
                    not record["window_complete"] or max(gate_change, probability_change) > self.ranking_tolerance,
                    value,
                )
                if key_rank < ranking_key:
                    ranking_record, ranking_key = last_record, key_rank
            terminal_state = (
                {name: tensor.detach().clone() for name, tensor in model.state_dict().items()} if matched else None
            )
            key = (
                (count - self.max_features, value)
                if getattr(self, "audit_arm", "control") == "control"
                else (value, count - self.max_features)
            )
            if matched and key < best_key:
                best_key, best_record = key, last_record
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            if epoch < minimum_epochs:
                patience_loss, stale = math.inf, 0
            elif value < patience_loss - self.min_delta:
                patience_loss, stale = value, 0
            else:
                stale += self.evaluate_every
            stopping_patience = self.patience
            if self.search_strategy == "calibrated" and self.max_features <= count <= upper and not converged:
                stopping_patience += 3 * self.patience
                if (
                    stale >= self.patience
                    and learning_rate_reductions < 2
                    and epoch - last_rate_change >= self.gate_window
                ):
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.3
                    learning_rate_reductions += 1
                    last_rate_change, stale = epoch, 0
            if self.search_strategy == "calibrated" and learning_rate_reductions:
                stopping_patience = max(stopping_patience, self.gate_window)
            if (
                self.search_strategy == "calibrated"
                and count == 0
                and stable
                and len(window) == window.maxlen
                and epoch >= max(2 * self.gate_window, self.lambda_warmup_epochs + self.gate_window)
            ):
                status = "collapsed_gates_pruned"
                break
            if epoch >= minimum_epochs and stale >= stopping_patience:
                status = "early_stopping" if converged else "predictive_early_stopping"
                break
        selected_mu = None
        if (
            status == "nonfinite_loss"
            or last_record is None
            or (getattr(self, "audit_arm", "control") == "control" and not last_record["budget_matched"])
        ):
            best_state, best_record = None, None
        elif best_record is not None and getattr(self, "audit_arm", "control") == "control":
            a, b = np.asarray(best_record["gates"]), np.asarray(last_record["gates"])
            pa, pb = np.asarray(best_record["open_probabilities"]), np.asarray(last_record["open_probabilities"])
            if (
                not np.array_equal(a > 0, b > 0)
                or max(np.max(np.abs(a - b)), np.max(np.abs(pa - pb))) > self.gate_tolerance
            ):
                best_state, best_record = terminal_state, last_record
        if best_state is not None:
            model.load_state_dict(best_state)
            selected_mu = model.mu.detach().cpu().numpy().copy()
        result = dict(
            params,
            seed=seed,
            epochs=epochs,
            optimizer_steps=optimizer_steps,
            minimum_training_epochs=minimum_epochs,
            gate_learning_rate=gate_lr,
            learning_rate_reductions=learning_rate_reductions,
            status=status,
            history=history,
            budget_matched=best_record is not None,
            converged=last_record is not None and last_record["converged"],
            native_count=best_record["native_count"] if best_record else None,
            best_epoch=best_record["epoch"] if best_record else None,
            validation_loss=best_record["validation_loss"] if best_record else None,
            calibration_count=last_record["native_count"] if last_record and last_record["converged"] else None,
            selected_checkpoint=best_record,
            terminal_checkpoint=last_record,
            terminal_native_count=last_record["native_count"] if last_record else None,
            terminal_gate_change=last_record["gate_change"] if last_record else None,
            terminal_probability_change=last_record["probability_change"] if last_record else None,
            elapsed_seconds=time.monotonic() - started,
            effective_batch_size=batch_size,
            planned_seconds=planned_seconds,
            ranking_checkpoint=ranking_record if status != "nonfinite_loss" else None,
        )
        return selected_mu, result


class CalibrationTrial(STGTrialEngine):
    def _fit_trial(self, data, params, output_dim, seed, deadline, *, hard_deadline=None):
        import torch

        X_train, X_val, y_train, y_val = data
        started = time.monotonic()
        hard_deadline = deadline if hard_deadline is None else hard_deadline
        planned_seconds = deadline - started
        planned_seconds = planned_seconds if math.isfinite(planned_seconds) else None
        batch_size = params.get("batch_size", getattr(self, "effective_batch_size_", self.batch_size))
        gate_lr = params.get("gate_lr", self.gate_learning_rate or params["learning_rate"])
        minimum_steps = self.min_optimizer_steps
        if self.search_strategy == "calibrated":
            # Gate mu starts near zero and must move about .5 before it can close.
            # This is a conservative update floor, not a fixed-step Adam model.
            minimum_steps = max(minimum_steps, math.ceil(0.5 / gate_lr))
        minimum_epochs = max(self.min_epochs, math.ceil(minimum_steps / math.ceil(len(X_train) / batch_size)))
        torch.random.default_generator.manual_seed(seed)
        if X_train.is_cuda:
            torch.cuda.default_generators[X_train.device.index].manual_seed(seed)
        model = _make_model(
            X_train.shape[1],
            output_dim,
            params["hidden_dims"],
            self.sigma,
            params.get("activation", self.activations[0]),
            self.leaky_relu_slope,
            params.get("initialization", "current"),
        ).to(X_train.device)
        parameters = (
            model.parameters()
            if self.gate_learning_rate is None
            else [
                {"params": model.network.parameters(), "lr": params["learning_rate"]},
                {"params": [model.mu], "lr": gate_lr},
            ]
        )
        if getattr(self, "audit_arm", "control") == "gate_fix":
            parameters = [
                {
                    "params": model.network.parameters(),
                    "lr": params["learning_rate"],
                    "weight_decay": self.weight_decay,
                },
                {"params": [model.mu], "lr": gate_lr, "weight_decay": 0.0},
            ]
        optimizer = (
            torch.optim.Adam(parameters, lr=params["learning_rate"], weight_decay=self.weight_decay)
            if params.get("optimizer", "adam") == "adam"
            else torch.optim.SGD(
                parameters,
                lr=params["learning_rate"],
                momentum=params.get("momentum", self.sgd_momentum),
                weight_decay=self.weight_decay,
            )
        )
        loss_fn = torch.nn.MSELoss() if self.problem_type == "regression" else torch.nn.CrossEntropyLoss()
        window = deque(maxlen=self.gate_window // self.evaluate_every + 1)
        best_state, best_record, last_record, terminal_state = None, None, None, None
        near_record = None
        calibration_started_step = None
        gate_settling_started = False
        calibration_extra_steps = params.get("calibration_extra_steps", 1500)
        best_key, patience_loss, stale = (math.inf, math.inf), math.inf, 0
        history, status, epochs, optimizer_steps = [], "max_epochs", 0, 0
        learning_rate_reductions, last_rate_change = 0, -self.gate_window
        ranking_record, ranking_key = None, (math.inf, math.inf)
        epoch_limit = min(self.max_epochs, params.get("epoch_limit", self.max_epochs))
        upper = self.max_features + math.ceil(self.max_features * self.budget_tolerance)
        for epoch in range(1, epoch_limit + 1):
            if time.monotonic() >= deadline:
                status = "time_limit"
                break
            model.train()
            order = torch.randperm(len(X_train), device=X_train.device)
            train_total = torch.zeros((), device=X_train.device)
            train_prediction_total = torch.zeros((), device=X_train.device)
            coefficient = params["lambda"] * min(1.0, epoch / max(1, self.lambda_warmup_epochs))
            for offset in range(0, len(order), batch_size):
                if time.monotonic() >= deadline:
                    status = "time_limit"
                    break
                indices = order[offset : offset + batch_size]
                optimizer.zero_grad()
                prediction_loss = loss_fn(model(X_train[indices]), y_train[indices])
                loss = prediction_loss + coefficient * model.regularizer()
                loss.backward()
                if params.get("gradient_clip_norm") is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip_norm"])
                optimizer.step()
                optimizer_steps += 1
                train_total += loss.detach() * len(indices)
                train_prediction_total += prediction_loss.detach() * len(indices)
            if status != "max_epochs":
                break
            if not torch.isfinite(train_total):
                status = "nonfinite_loss"
                break
            epochs = epoch
            evaluation_stride = self.evaluate_every
            if last_record is not None and last_record["native_count"] <= max(
                4 * self.max_features, self.max_features + 20
            ):
                evaluation_stride = 1
            if epoch % evaluation_stride and epoch != epoch_limit:
                continue
            native_value = self._validation_loss(model, X_val, y_val, loss_fn, deadline)
            masked_value = self._masked_validation(model, X_val, y_val, loss_fn, deadline)
            value = native_value if getattr(self, "audit_arm", "control") == "control" else masked_value
            if (
                native_value is None
                or masked_value is None
                or not math.isfinite(native_value)
                or not math.isfinite(masked_value)
            ):
                status = "time_limit" if native_value is None or masked_value is None else "nonfinite_loss"
                break
            training_loss = (
                self._validation_loss(model, X_train, y_train, loss_fn, deadline)
                if self.record_learning_curves
                else None
            )
            mu = model.mu.detach().cpu().numpy().copy()
            if not np.isfinite(mu).all() or (training_loss is not None and not math.isfinite(training_loss)):
                status = "nonfinite_loss"
                break
            gates, probabilities = _gate_snapshot(mu, self.sigma)
            # Keep the stability window in epochs even when count checks become more frequent.
            if epoch % self.evaluate_every == 0:
                window.append((gates, probabilities))
            check_window = list(window)
            if epoch % self.evaluate_every:
                check_window.append((gates, probabilities))
            stable, gate_change, probability_change = _stability(check_window, self.gate_tolerance)
            converged = epoch >= minimum_epochs and len(window) == window.maxlen and stable
            count = int(np.sum(gates > 0))
            matched = converged and self.max_features <= count <= upper
            observed_now = time.monotonic()
            horizon = min(epoch_limit, minimum_epochs + self.gate_window + self.patience)
            deadline = _epoch_deadline(started, observed_now, epoch, deadline, hard_deadline, horizon)
            if self.max_features <= count <= upper and not converged and epoch >= minimum_epochs:
                # Keep training the promising lambda rather than switching architecture.
                deadline = _epoch_deadline(
                    started,
                    observed_now,
                    epoch,
                    deadline,
                    hard_deadline,
                    min(epoch_limit, epoch + self.gate_window + self.patience),
                )
            record = {
                "epoch": epoch,
                "validation_loss": value,
                "native_validation_loss": native_value,
                "masked_validation_loss": masked_value,
                "training_objective": float(train_total) / len(X_train),
                "training_prediction_loss_stochastic": float(train_prediction_total) / len(X_train),
                "training_prediction_loss": training_loss,
                "regularization_coefficient": coefficient,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gate_learning_rate": optimizer.param_groups[-1]["lr"],
                "native_count": count,
                "zero_gates": int(np.sum(gates == 0)),
                "one_gates": int(np.sum(gates == 1)),
                "expected_active": float(probabilities.sum()),
                "gate_change": gate_change,
                "probability_change": probability_change,
                "converged": converged,
                "budget_matched": matched,
                "window_complete": len(window) == window.maxlen,
            }
            history.append(record)
            last_record = dict(record, mu=mu.tolist(), gates=gates.tolist(), open_probabilities=probabilities.tolist())
            if epoch >= minimum_epochs and self.max_features <= count <= upper:
                if near_record is None or (not matched, value) < (
                    not near_record["budget_matched"],
                    near_record["masked_validation_loss"],
                ):
                    near_record = last_record
                if not gate_settling_started:
                    optimizer.param_groups[-1]["lr"] *= 0.1
                    gate_settling_started = True
                if matched:
                    status = "budget_stable"
                    break
            ranking_minimum = (
                max(self.ranking_min_epochs, minimum_epochs)
                if self.search_strategy == "calibrated"
                else self.ranking_min_epochs
            )
            if (
                epoch >= ranking_minimum
                and np.isfinite(mu).all()
                and np.ptp(mu) > 1e-8
                and (not params.get("preserve_support", False) or count >= self.max_features)
            ):
                key_rank = (count - self.max_features, value)
                if key_rank < ranking_key:
                    ranking_record, ranking_key = last_record, key_rank
            terminal_state = (
                {name: tensor.detach().clone() for name, tensor in model.state_dict().items()} if matched else None
            )
            key = (
                (count - self.max_features, value)
                if getattr(self, "audit_arm", "control") == "control"
                else (value, count - self.max_features)
            )
            if matched and key < best_key:
                best_key, best_record = key, last_record
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            if epoch < minimum_epochs:
                patience_loss, stale = math.inf, 0
            elif value < patience_loss - self.min_delta:
                patience_loss, stale = value, 0
            else:
                stale += evaluation_stride
            stopping_patience = self.patience
            if self.search_strategy == "calibrated" and self.max_features <= count <= upper and not converged:
                stopping_patience += 3 * self.patience
                if (
                    stale >= self.patience
                    and learning_rate_reductions < 2
                    and epoch - last_rate_change >= self.gate_window
                ):
                    optimizer.param_groups[-1]["lr"] *= 0.3
                    learning_rate_reductions += 1
                    last_rate_change, stale = epoch, 0
            if self.search_strategy == "calibrated" and learning_rate_reductions:
                stopping_patience = max(stopping_patience, self.gate_window)
            if (
                self.search_strategy == "calibrated"
                and count == 0
                and stable
                and len(window) == window.maxlen
                and epoch >= max(2 * self.gate_window, self.lambda_warmup_epochs + self.gate_window)
            ):
                status = "collapsed_gates_pruned"
                break
            if epoch >= minimum_epochs and stale >= stopping_patience:
                if calibration_started_step is None:
                    calibration_started_step = optimizer_steps
                if optimizer_steps - calibration_started_step >= calibration_extra_steps:
                    status = "gate_calibration_exhausted"
                    break
            if epoch >= minimum_epochs and count < self.max_features:
                status = "support_boundary_reached"
                break
        # The recorded masked loss is from this exact trained head, without a refit.
        # Selected mu is sufficient for this experiment's feature-only output.
        if status != "nonfinite_loss" and near_record is not None:
            best_record = near_record
            best_state = None
        selected_mu = np.asarray(best_record["mu"]) if best_record else None
        if (
            status == "nonfinite_loss"
            or last_record is None
            or (getattr(self, "audit_arm", "control") == "control" and not last_record["budget_matched"])
        ):
            best_state, best_record = None, None
        elif best_record is not None and getattr(self, "audit_arm", "control") == "control":
            a, b = np.asarray(best_record["gates"]), np.asarray(last_record["gates"])
            pa, pb = np.asarray(best_record["open_probabilities"]), np.asarray(last_record["open_probabilities"])
            if (
                not np.array_equal(a > 0, b > 0)
                or max(np.max(np.abs(a - b)), np.max(np.abs(pa - pb))) > self.gate_tolerance
            ):
                best_state, best_record = terminal_state, last_record
        if best_state is not None:
            model.load_state_dict(best_state)
            selected_mu = model.mu.detach().cpu().numpy().copy()
        result = dict(
            params,
            seed=seed,
            epochs=epochs,
            optimizer_steps=optimizer_steps,
            minimum_training_epochs=minimum_epochs,
            gate_learning_rate=gate_lr,
            learning_rate_reductions=learning_rate_reductions,
            status=status,
            history=history,
            budget_matched=bool(best_record and best_record["budget_matched"]),
            converged=last_record is not None and last_record["converged"],
            native_count=best_record["native_count"] if best_record else None,
            best_epoch=best_record["epoch"] if best_record else None,
            validation_loss=best_record["validation_loss"] if best_record else None,
            calibration_count=last_record["native_count"] if last_record and last_record["converged"] else None,
            selected_checkpoint=best_record,
            terminal_checkpoint=last_record,
            terminal_native_count=last_record["native_count"] if last_record else None,
            terminal_gate_change=last_record["gate_change"] if last_record else None,
            terminal_probability_change=last_record["probability_change"] if last_record else None,
            elapsed_seconds=time.monotonic() - started,
            effective_batch_size=batch_size,
            planned_seconds=planned_seconds,
            ranking_checkpoint=ranking_record if status != "nonfinite_loss" else None,
            calibration_started_step=calibration_started_step,
            calibration_extra_steps=calibration_extra_steps,
            gate_settling_started=gate_settling_started,
        )
        return selected_mu, result
