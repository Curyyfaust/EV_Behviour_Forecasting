from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from model import FrozenBehaviorLanguageModel
from baseline_model import BASELINE_NAMES
from online_baseline import ONLINE_BASELINE_NAMES
from online_learning import run_station_variant

ROOT = Path(__file__).resolve().parent
BASE_DATA = ROOT.parent / "data/model_inputs/quantile_1h_window24.npz"
OUTPUT_ROOT = ROOT / "outputs"
VARIANTS = ("TS", "Long", "Recent7d", "Dual")


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:


    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class OnlineDataset:
    frame: pd.DataFrame
    target_scalers: dict[str, tuple[float, float]]
    seq_len: int
    extra_dim: int
    observations: dict[str, pd.Series]
    extra_scalers: dict[str, dict]


def make_horizon_frame(dataset: OnlineDataset, horizon_hours: int) -> pd.DataFrame:


    horizon_hours = int(horizon_hours)
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be positive")
    frame = dataset.frame.sort_values(["station_id", "window_end_time"]).copy()
    if horizon_hours == 1:
        return frame.reset_index(drop=True)

    origins = frame[["station_id", "window_end_time", "x_seq", "origin_y_raw", "pretrain_end"]].copy()
    origins["desired_target_time"] = origins["window_end_time"] + pd.Timedelta(hours=horizon_hours)
    targets = frame[[
        "station_id", "target_time", "target_type", "split", "y_raw", "y_scaled",
        "x_extra", "target_mean", "target_std",
    ]].drop_duplicates(["station_id", "target_time"])
    merged = origins.merge(
        targets,
        left_on=["station_id", "desired_target_time"],
        right_on=["station_id", "target_time"],
        how="inner",
        validate="many_to_one",
    )
    merged = merged.drop(columns="desired_target_time")
    actual_horizon = merged["target_time"] - merged["window_end_time"]
    if not (actual_horizon == pd.Timedelta(hours=horizon_hours)).all():
        raise ValueError("Failed to construct the requested forecast horizon")
    return merged.sort_values(["station_id", "window_end_time"]).reset_index(drop=True)


def load_online_dataset(npz_path: Path, metadata_path: Path | None = None,
                        pretrain_days: int = 60) -> OnlineDataset:


    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Online dataset not found: {npz_path}")
    metadata_path = metadata_path or npz_path.with_name("quantile_1h_window24_metadata.json")
    if not Path(metadata_path).exists():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")

    data = np.load(npz_path, allow_pickle=True)
    required = {
        "X_seq_raw", "X_extra", "y_raw", "split",
        "station_id", "target_type", "window_end_time", "target_time",
    }
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Missing NPZ arrays: {sorted(missing)}")

    with Path(metadata_path).open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    n = len(data["y_raw"])
    if any(len(data[key]) != n for key in required):
        raise ValueError("NPZ arrays do not have a consistent sample dimension")
    if int(data["X_seq_raw"].shape[1]) != int(metadata["lookback_hours"]):
        raise ValueError("Sequence length disagrees with metadata")

    station_ids = data["station_id"].astype(str)
    frame = pd.DataFrame({
        "station_id": station_ids,
        "target_type": data["target_type"].astype(str),
        "window_end_time": pd.to_datetime(data["window_end_time"]),
        "target_time": pd.to_datetime(data["target_time"]),
        "split": data["split"].astype(str),
        "y_raw": data["y_raw"].astype(np.float32),
        "origin_y_raw": data["X_seq_raw"][:, -1, 0].astype(np.float32),
    })
    frame["x_seq_raw"] = list(data["X_seq_raw"].astype(np.float32))
    raw_extra = data["X_extra"].astype(np.float64).copy()
    names = metadata["extra_feature_names"]
    old = metadata["extra_feature_scaler"]
    numeric_indices = [names.index(name) for name in old["numeric_columns"]]
    old_mean = np.asarray([old["numeric_mean"][name] for name in old["numeric_columns"]])
    old_std = np.asarray([old["numeric_std"][name] for name in old["numeric_columns"]])

    raw_extra[:, numeric_indices] = raw_extra[:, numeric_indices] * old_std + old_mean
    frame["x_extra_raw"] = list(raw_extra)

    expected = pd.Timedelta(hours=int(metadata["horizon_hours"]))
    if not ((frame["target_time"] - frame["window_end_time"]) == expected).all():
        raise ValueError("Dataset violates the declared 1-hour-ahead horizon")

    if pretrain_days < 1:
        raise ValueError("pretrain_days must be positive")
    parts, histories, scalers, extra_scalers = [], {}, {}, {}
    seq_len = int(metadata["lookback_hours"])
    for station, part in frame.groupby("station_id", sort=False):
        part = part.sort_values("window_end_time").copy()
        first = part.iloc[0]
        initial_times = pd.date_range(end=first.window_end_time, periods=seq_len, freq="h")
        series = pd.concat([
            pd.Series(first.x_seq_raw[:, 0], index=initial_times),
            pd.Series(part.origin_y_raw.to_numpy(), index=part.window_end_time),
            pd.Series(part.y_raw.to_numpy(), index=part.target_time),
        ]).sort_index()
        groups = series.groupby(level=0)
        if ((groups.max() - groups.min()) > 1e-3).any():
            raise ValueError(f"Inconsistent raw observations for {station}")
        series = groups.first().astype(float)
        expected_times = pd.date_range(series.index[0], series.index[-1], freq="h")
        if not series.index.equals(expected_times):
            raise ValueError(f"Missing hourly observations for {station}")
        end = series.index[0] + pd.Timedelta(days=pretrain_days) - pd.Timedelta(hours=1)
        if series.index[-1] <= end:
            raise ValueError(f"{station} has insufficient data after {pretrain_days} days")
        initial = series.loc[:end]
        if len(initial) != pretrain_days * 24:
            raise ValueError(f"Incomplete pretraining history for {station}")
        mean, std = float(initial.mean()), max(float(initial.std(ddof=0)), 1e-6)
        train_rows = part.target_time.le(end)
        if not train_rows.any():
            raise ValueError(f"No complete pretraining samples for {station}")
        extras = np.stack(part.x_extra_raw)
        numeric = extras[train_rows][:, numeric_indices]
        extra_mean, extra_std = numeric.mean(axis=0), numeric.std(axis=0)
        extra_std = np.where(extra_std < 1e-6, 1., extra_std)
        extras[:, numeric_indices] = (extras[:, numeric_indices] - extra_mean) / extra_std
        part["x_extra"] = list(extras.astype(np.float32))
        part["x_seq"] = [(x - mean) / std for x in part.x_seq_raw]
        part["y_scaled"] = (part.y_raw - mean) / std
        part["target_mean"], part["target_std"], part["pretrain_end"] = mean, std, end
        parts.append(part.drop(columns=["x_extra_raw", "x_seq_raw"]))
        histories[station], scalers[station] = series, (mean, std)
        extra_scalers[station] = dict(numeric_indices=numeric_indices,
                                      mean=extra_mean.tolist(), std=extra_std.tolist())
    return OnlineDataset(pd.concat(parts, ignore_index=True), scalers, seq_len,
                         len(names), histories, extra_scalers)


def _pinball(y: np.ndarray, forecast: np.ndarray, quantile: float) -> np.ndarray:
    error = y - forecast
    return np.maximum(quantile * error, (quantile - 1.0) * error)


def probabilistic_metrics(frame: pd.DataFrame) -> dict[str, float]:


    required = {"y_raw", "q05", "q50", "q95"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot score an empty prediction frame")

    y = frame["y_raw"].to_numpy(float)
    q05 = frame["q05"].to_numpy(float)
    q50 = frame["q50"].to_numpy(float)
    q95 = frame["q95"].to_numpy(float)
    picp = float(np.mean((y >= q05) & (y <= q95)))
    width = float(np.mean(q95 - q05))
    scale = float(np.nanmax(y) - np.nanmin(y))
    if scale < 1e-6:
        scale = max(float(np.nanmean(np.abs(y))), 1.0)
    return {
        "n": int(len(frame)),
        "mse": float(np.mean((y - q50) ** 2)),
        "pinball_loss": float(np.mean(
            _pinball(y, q05, 0.05)
            + _pinball(y, q50, 0.50)
            + _pinball(y, q95, 0.95)
        ) / 3.0),
        "picp90": picp,
        "mpiw90": width,
        "pinaw90": width / scale,
        "cd90": abs(picp - 0.90),
    }


def run(args: argparse.Namespace) -> None:
    global OUTPUT_ROOT
    if args.output_root is not None:
        OUTPUT_ROOT = Path(args.output_root)
    else:
        OUTPUT_ROOT = ROOT / "outputs" / args.model / f"{args.horizon_hours}h"
    seed_everything(args.seed)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    dataset = load_online_dataset(args.base, args.metadata, args.pretrain_days)
    frame = make_horizon_frame(dataset, args.horizon_hours)

    stations = [item.strip() for item in args.stations.split(",") if item.strip()]
    variants = tuple(item.strip() for item in args.variants.split(",") if item.strip())
    if args.model != "Proposed":
        variants = (args.model,)
    unknown = set(variants) - set(VARIANTS) - set(BASELINE_NAMES) - set(ONLINE_BASELINE_NAMES)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    semantic_encoder = None
    if not args.disable_llm_semantics and any(v in {"Long", "Recent7d", "Dual"} for v in variants):
        semantic_encoder = FrozenBehaviorLanguageModel(
            model_name=args.semantic_model,
            device=args.semantic_device,
            local_files_only=not args.allow_model_download,
        )
        print(
            f"[semantics] frozen_model={semantic_encoder.model_name} "
            f"embedding_dim={semantic_encoder.embedding_dim}",
            flush=True,
        )
    all_predictions, metric_rows = [], []
    for station in stations:
        station_frame = frame[frame["station_id"].eq(station)].sort_values("target_time").reset_index(drop=True)
        for variant in variants:
            pred = run_station_variant(station_frame, station, variant, args, device, semantic_encoder,
                                       output_root=OUTPUT_ROOT,
                                       observations=dataset.observations[station],
                                       extra_scaler=dataset.extra_scalers[station])
            pred["horizon_hours"] = int(args.horizon_hours)
            all_predictions.append(pred)
            row = {"station_id": station, "variant": variant, **probabilistic_metrics(pred)}
            metric_rows.append(row)
            pd.DataFrame(metric_rows).to_csv(OUTPUT_ROOT / "experiment1_online_metrics_by_station_partial.csv", index=False)
            print(f"[{station} {variant}] pinball={row['pinball_loss']:.4f} picp90={row['picp90']:.3f} cd90={row['cd90']:.3f}", flush=True)

    predictions = pd.concat(all_predictions, ignore_index=True)
    station_metrics = pd.DataFrame(metric_rows)
    summary = pd.DataFrame([{"variant": name, **probabilistic_metrics(group)}
                            for name, group in predictions.groupby("variant")])
    predictions.to_csv(OUTPUT_ROOT / "experiment1_online_predictions.csv", index=False)
    station_metrics.to_csv(OUTPUT_ROOT / "experiment1_online_metrics_by_station.csv", index=False)
    summary.to_csv(OUTPUT_ROOT / "experiment1_online_summary.csv", index=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(temporal_encoder="LSTM" if args.model == "Proposed" else args.model,
                  update_order="predict_then_update",
                  online_parameters="all forecasting parameters; external LM frozen",
                  learning_rate="current clock-time drift" if args.model == "Proposed" else "fixed",
                  metrics="raw-unit, sample-pooled",
                  conformal="adaptive", scalers="initial-window normalization",
                  prompt_encoding="seven descriptor prompts with long-term context" if semantic_encoder is not None else None)
    (OUTPUT_ROOT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run online dual-behavior probabilistic forecasting experiment.")
    parser.add_argument("--base", type=Path, default=BASE_DATA)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--horizon-hours", type=int, choices=(1, 4), default=1)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--stations", default="A1,A2,A3,A4,A5,A6,A7,A8,A9,A10")
    parser.add_argument("--variants", default="Dual")
    parser.add_argument("--model", choices=("Proposed", *BASELINE_NAMES, *ONLINE_BASELINE_NAMES), default="Proposed")
    parser.add_argument("--pretrain-days", type=int, default=60)
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--tcn-levels", type=int, default=3)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--tcn-dropout", type=float, default=0.1)
    parser.add_argument("--fsnet-memory-size", type=int, default=32)
    parser.add_argument("--fsnet-slow-decay", type=float, default=0.9)
    parser.add_argument("--fsnet-fast-decay", type=float, default=0.3)
    parser.add_argument("--fsnet-threshold", type=float, default=0.75)
    parser.add_argument("--onenet-weight-lr", type=float, default=0.001)
    parser.add_argument("--onenet-decision-lr", type=float, default=0.001)
    parser.add_argument("--patch-length", type=int, default=6)
    parser.add_argument("--patch-stride", type=int, default=3)
    parser.add_argument("--patch-d-model", type=int, default=128)
    parser.add_argument("--patch-layers", type=int, default=3)
    parser.add_argument("--patch-heads", type=int, default=4)
    parser.add_argument("--patch-ffn-dim", type=int, default=512)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--online-lr", type=float, default=None)
    parser.add_argument("--min-lr-factor", type=float, default=0.25)
    parser.add_argument("--max-lr-factor", type=float, default=2.0)
    parser.add_argument("--conformal-gamma", type=float, default=0.005)
    parser.add_argument("--conformal-min-history", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semantic-model", default="distilgpt2")
    parser.add_argument("--semantic-device", default="cpu")
    parser.add_argument("--token-projection-dim", type=int, default=8)
    parser.add_argument("--adapter-hidden", type=int, default=32)
    parser.add_argument("--disable-llm-semantics", action="store_true")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
