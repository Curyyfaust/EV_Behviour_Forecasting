from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from baseline_model import BASELINE_NAMES, build_baseline
from online_baseline import ONLINE_BASELINE_NAMES, build_online_baseline

from model import (
    BEHAVIOR_DIM_BY_VARIANT, OnlineBehaviorQuantile,
    FrozenBehaviorLanguageModel, behavior_stats,
    make_feature, pinball_loss,
)


class DriftAwareLearningRate:


    def __init__(self, base_lr: float, window: int = 168, min_factor: float = 0.25,
                 max_factor: float = 2.0) -> None:
        self.base_lr = float(base_lr)
        self.min_factor = float(min_factor)
        self.max_factor = float(max_factor)
        self.history: deque[float] = deque(maxlen=int(window))

    def step(self, drift: float) -> tuple[float, float]:
        values = np.asarray(self.history, dtype=float)
        if len(values) < 24 or float(values.std()) < 1e-8:
            intensity = 0.5
        else:
            z_score = (float(drift) - float(values.mean())) / (float(values.std()) + 1e-8)
            intensity = float(1.0 / (1.0 + np.exp(-np.clip(z_score, -20.0, 20.0))))
        factor = self.min_factor + (self.max_factor - self.min_factor) * intensity
        self.history.append(float(drift))
        return self.base_lr * factor, intensity


class AdaptiveConformalInterval:


    def __init__(self, target_coverage: float = 0.90, window: int = 168,
                 gamma: float = 0.005, min_history: int = 24) -> None:
        self.target_miscoverage = 1.0 - float(target_coverage)
        self.alpha = self.target_miscoverage
        self.gamma = float(gamma)
        self.min_history = int(min_history)
        self.scores: deque[float] = deque(maxlen=int(window))

    def calibrate(self, q_low: float, q_median: float, q_high: float) -> tuple[float, float, float]:
        correction = 0.0
        if len(self.scores) >= self.min_history:
            level = float(np.clip(1.0 - self.alpha, 0.01, 0.99))
            correction = float(np.quantile(np.asarray(self.scores, dtype=float), level))
        low = min(float(q_low) - correction, float(q_median))
        high = max(float(q_high) + correction, float(q_median))
        return max(low, 0.0), max(high, 0.0), correction

    def update(self, y: float, base_low: float, base_high: float,
               calibrated_low: float, calibrated_high: float) -> None:
        score = max(float(base_low) - float(y), float(y) - float(base_high))
        miss = float(y < calibrated_low or y > calibrated_high)
        self.scores.append(score)
        self.alpha = float(np.clip(
            self.alpha + self.gamma * (self.target_miscoverage - miss),
            0.01,
            0.50,
        ))


def run_station_variant(station_frame: pd.DataFrame, station_id: str, variant: str,
                        args: argparse.Namespace, device: torch.device,
                        semantic_encoder: FrozenBehaviorLanguageModel | None = None,
                        *, output_root: Path, observations: pd.Series,
                        extra_scaler: dict) -> pd.DataFrame:

    frame = station_frame.sort_values("window_end_time").reset_index(drop=True)
    label = variant
    baseline_name = variant if variant in (*BASELINE_NAMES, *ONLINE_BASELINE_NAMES) else None
    if baseline_name is not None:
        variant = "TS"
    if frame.empty:
        raise ValueError(f"No samples for station {station_id}")
    if frame.window_end_time.duplicated().any():
        raise ValueError("Only one forecast per station and origin is supported")
    cutoff = pd.Timestamp(frame.pretrain_end.iloc[0])
    initial = observations.loc[:cutoff]
    if len(initial) != args.pretrain_days * 24:
        raise ValueError("Initial behavior window does not match pretrain_days")
    sequence_length = len(frame.iloc[0].x_seq)
    window_start = frame.window_end_time - pd.Timedelta(hours=sequence_length - 1)
    train = frame[frame.target_time.le(cutoff) & window_start.ge(initial.index[0])]
    online = frame[frame.window_end_time.gt(cutoff)]
    if train.empty or online.empty:
        raise ValueError("Need both complete initial-window samples and online origins")
    assert train.target_time.max() <= cutoff < online.window_end_time.min()
    recent_window = int(args.recent_days) * 24
    anchor = behavior_stats(initial.tolist(), initial.index.hour.tolist())
    semantic_dim = semantic_encoder.embedding_dim if semantic_encoder is not None and variant != "TS" else 0
    if baseline_name in ONLINE_BASELINE_NAMES:
        model = build_online_baseline(baseline_name, sequence_length, len(frame.iloc[0].x_extra), args).to(device)
    elif baseline_name is not None:
        model = build_baseline(baseline_name, sequence_length, len(frame.iloc[0].x_extra), args).to(device)
    else:
        model = OnlineBehaviorQuantile(
            sequence_length, len(frame.iloc[0].x_extra), BEHAVIOR_DIM_BY_VARIANT[variant],
            args.hidden, variant=variant, semantic_dim=semantic_dim,
            token_projection_dim=args.token_projection_dim, adapter_hidden=args.adapter_hidden,
            lstm_layers=args.lstm_layers,
        ).to(device)
    base_lr = args.online_lr if args.online_lr is not None else args.lr

    def training_loss(features, targets, gates):
        if hasattr(model, "forecast_loss"):
            return model.forecast_loss(features, targets, gates)
        return pinball_loss(model(features, gates), targets)

    def controller():
        return DriftAwareLearningRate(base_lr, window=recent_window,
                                      min_factor=args.min_lr_factor, max_factor=args.max_lr_factor)

    def recent_at(clock):
        recent = observations.loc[clock - pd.Timedelta(hours=recent_window - 1):clock]
        return behavior_stats(recent.tolist(), recent.index.hour.tolist())

    def feature_at(row, recent):
        if variant == "Long":
            recent = anchor
        semantic = None
        if semantic_dim:
            semantic = semantic_encoder.encode_behavior_tokens(anchor, recent).reshape(-1)
        return make_feature(row, variant, anchor, recent, semantic)


    pretrain_controller = controller()
    features, gates = [], []
    for row in train.itertuples(index=False):
        recent = recent_at(row.window_end_time)
        _, intensity = pretrain_controller.step(float(np.linalg.norm(recent - anchor)))
        features.append(feature_at(row, recent))
        gates.append(1. if variant == "Long" else intensity)
    x_train = torch.tensor(np.stack(features), dtype=torch.float32, device=device)
    y_train = torch.tensor(train.y_scaled.to_numpy(), dtype=torch.float32, device=device)
    g_train = torch.tensor(gates, dtype=torch.float32, device=device)
    pretrain_parameters = model.pretraining_parameters()
    pretrain_optimizer = AdamW(pretrain_parameters, lr=args.lr, weight_decay=1e-5)
    for _ in range(args.pretrain_epochs):
        model.train()
        permutation = torch.randperm(len(train), device=device)
        for batch in permutation.split(args.batch_size):
            pretrain_optimizer.zero_grad(set_to_none=True)
            loss = training_loss(x_train[batch], y_train[batch], g_train[batch])
            loss.backward()
            if hasattr(model, "after_backward"):
                model.after_backward()
            torch.nn.utils.clip_grad_norm_(pretrain_parameters, 1.)
            pretrain_optimizer.step()
            if hasattr(model, "after_update"):
                model.after_update()

    parameters = model.configure_online_adaptation(variant)
    optimizer = AdamW(parameters, lr=base_lr, weight_decay=1e-5)
    lr_controller = controller()
    conformal = AdaptiveConformalInterval(window=recent_window, gamma=args.conformal_gamma,
                                          min_history=args.conformal_min_history)
    pending, predictions, updates = deque(), [], []
    origins = {pd.Timestamp(row.window_end_time): row for row in online.itertuples(index=False)}
    clocks = sorted(set(origins) | set(pd.to_datetime(online.target_time)))
    mean, std = float(frame.target_mean.iloc[0]), float(frame.target_std.iloc[0])
    for clock in clocks:
        recent = recent_at(clock)
        drift = float(np.linalg.norm(recent - anchor))
        current_lr, intensity = lr_controller.step(drift)
        if baseline_name is not None:
            current_lr = base_lr
        gate = 1. if variant == "Long" else intensity
        row = origins.get(clock)

        if row is not None:
            feature = feature_at(row, recent)
            model.eval()
            with torch.no_grad():
                prediction = model(torch.from_numpy(feature[None]).to(device),
                                   torch.tensor([gate], dtype=torch.float32, device=device)).cpu().numpy()[0]
            base_q = prediction * std + mean
            low, high, correction = conformal.calibrate(*base_q)
            record = dict(station_id=station_id, variant=label, origin_time=clock,
                          target_time=row.target_time, y_raw=float(row.y_raw),
                          target_mean=mean, target_std=std,
                          q05=low, q50=float(base_q[1]), q95=high,
                          base_q05=float(base_q[0]), base_q95=float(base_q[2]),
                          behavior_drift=drift, drift_intensity=intensity, online_lr=current_lr,
                          conformal_adjustment=correction, conformal_alpha=conformal.alpha)

            record["q50"] = max(record["q50"], 0.)
            predictions.append(record)
            pending.append(dict(record=record, feature=feature, gate=gate,
                                y_scaled=float(row.y_scaled)))

        matured = []
        while pending and pd.Timestamp(pending[0]["record"]["target_time"]) <= clock:
            matured.append(pending.popleft())
        if matured:
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)

            loss = torch.zeros((), device=device)
            for item in matured:
                record = item["record"]
                assert pd.Timestamp(record["target_time"]) <= clock
                loss = loss + training_loss(
                    torch.from_numpy(item["feature"][None]).to(device),
                    torch.tensor([item["y_scaled"]], device=device),
                    torch.tensor([item["gate"]], dtype=torch.float32, device=device))
                updates.append(dict(station_id=station_id, variant=label,
                                    origin_time=record["origin_time"], target_time=record["target_time"],
                                    update_time=clock, prediction_lr=record["online_lr"],
                                    update_lr=current_lr, update_drift=drift))
            loss.backward()
            if hasattr(model, "after_backward"):
                model.after_backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            if hasattr(model, "after_update"):
                model.after_update()
            for item in matured:
                record = item["record"]
                conformal.update(record["y_raw"], record["base_q05"], record["base_q95"],
                                 record["q05"], record["q95"])
    assert not pending
    output_root = Path(output_root)
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(updates).to_csv(output_root / f"{station_id}_{label}_online_updates.csv", index=False)
    torch.save(dict(
        model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        auxiliary_optimizer_state=model.auxiliary_optimizer_state() if hasattr(model, "auxiliary_optimizer_state") else None,
        station_id=station_id, variant=label, model_name=baseline_name or "Proposed",
        temporal_encoder=baseline_name or "LSTM",
        architecture_config=getattr(model, "architecture_config", None),
        learning_rate_policy="fixed" if baseline_name else "drift-aware",
        seq_len=sequence_length, extra_dim=len(frame.iloc[0].x_extra),
        hidden=args.hidden, lstm_layers=args.lstm_layers,
        behavior_dim=BEHAVIOR_DIM_BY_VARIANT[variant], semantic_dim=semantic_dim,
        semantic_model=semantic_encoder.model_name if semantic_dim else None,
        semantic_tokens=7 if semantic_dim else 0,
        token_projection_dim=args.token_projection_dim, adapter_hidden=args.adapter_hidden,
        pretrain_days=args.pretrain_days, recent_days=args.recent_days, seed=args.seed,
        pretrain_start=str(initial.index[0]), pretrain_end=str(cutoff),
        last_pretrain_target=str(train.target_time.max()), pretrain_samples=len(train),
        first_online_origin=str(online.window_end_time.min()),
        target_mean=mean, target_std=std, extra_scaler=extra_scaler,
        long_behavior_anchor=anchor.tolist(), update_order="predict_then_update",
        online_update_count=len(updates), conformal_alpha=conformal.alpha,
        conformal_scores=list(conformal.scores), drift_history=list(lr_controller.history),
    ), checkpoint_dir / f"{station_id}_{label}.pt")
    return pd.DataFrame(predictions)
