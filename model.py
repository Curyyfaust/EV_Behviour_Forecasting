from __future__ import annotations

from collections import deque
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


BEHAVIOR_DIM_BY_VARIANT = {
    "TS": 0,
    "Long": 7,
    "Recent7d": 7,
    "Dual": 21,
}


def behavior_stats(values: list[float] | deque[float], hours: list[int] | deque[int]) -> np.ndarray:


    if not values:
        return np.zeros(7, dtype=np.float32)

    load = np.asarray(values, dtype=np.float32)
    hour = np.asarray(hours, dtype=np.int64)
    hourly = np.zeros(24, dtype=np.float32)
    counts = np.zeros(24, dtype=np.float32)
    for h, y in zip(hour, load):
        hourly[h] += y
        counts[h] += 1
    hourly = np.divide(hourly, np.maximum(counts, 1.0))

    daily_chunks = [load[i : i + 24].sum() for i in range(0, max(len(load) - 23, 1), 24)]
    daily = np.asarray(daily_chunks, dtype=np.float32) if daily_chunks else np.asarray([load.sum()], dtype=np.float32)
    mean = float(load.mean())
    std = float(load.std())
    scale = max(mean, 1.0)

    return np.asarray(
        [
            mean / scale,
            std / scale,
            float((load <= 1e-6).mean()),
            float(hourly.argmax()) / 23.0,
            float(np.abs(np.diff(load)).mean() / scale) if len(load) > 1 else 0.0,
            float((load > max(np.quantile(load, 0.60), 1e-6)).mean()),
            float(daily.std() / max(daily.mean(), 1e-6)) if len(daily) > 1 else 0.0,
        ],
        dtype=np.float32,
    )


class OnlineBehaviorQuantile(nn.Module):


    def __init__(self, seq_len: int, extra_dim: int, behavior_dim: int, hidden: int = 64,
                 variant: str | None = None, semantic_dim: int = 0,
                 semantic_tokens: int = 7, token_projection_dim: int = 8,
                 adapter_hidden: int = 32, lstm_layers: int = 2) -> None:
        super().__init__()
        variant = variant or {0: "TS", 7: "Long", 21: "Dual"}[behavior_dim]
        self.context_dim = seq_len + extra_dim
        self.seq_len = seq_len
        self.behavior_dim = behavior_dim
        self.semantic_dim = int(semantic_dim)
        self.semantic_tokens = int(semantic_tokens if semantic_dim else 0)
        self.token_projection_dim = int(token_projection_dim)
        self.variant = variant
        self.backbone = nn.LSTM(1, hidden, num_layers=lstm_layers, batch_first=True)
        self.temporal_fusion = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.GELU())
        self.recent_dim = 14 if variant == "Dual" else (7 if variant in {"Long", "Recent7d"} else 0)
        self.token_projector = nn.Linear(self.semantic_dim, self.token_projection_dim, bias=False) if self.semantic_dim else None
        adapter_dim = self.recent_dim + self.semantic_tokens * self.token_projection_dim
        self.online_adapter = nn.Sequential(
            nn.Linear(adapter_dim, adapter_hidden, bias=False),
            nn.GELU(),
            nn.Linear(adapter_hidden, hidden, bias=False),
        ) if adapter_dim else None
        if self.online_adapter is not None:
            nn.init.zeros_(self.online_adapter[-1].weight)
        self.fusion_norm = nn.LayerNorm(hidden)
        self.quantile_head = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        context = x[:, : self.context_dim]
        behavior_end = self.context_dim + self.behavior_dim
        behavior = x[:, self.context_dim : behavior_end]
        semantic_size = self.semantic_tokens * self.semantic_dim
        semantics = x[:, behavior_end : behavior_end + semantic_size]
        sequence = context[:, :self.seq_len].reshape(-1, self.seq_len, 1)
        encoded, _ = self.backbone(sequence)
        representation = self.temporal_fusion(torch.cat([encoded[:, -1], context[:, self.seq_len:]], dim=-1))
        if self.online_adapter is not None:
            online_parts = []
            if self.recent_dim:
                online_parts.append(behavior[:, 7:] if self.variant == "Dual" else behavior)
            if self.token_projector is not None:
                tokens = semantics.reshape(-1, self.semantic_tokens, self.semantic_dim)
                projected_tokens = self.token_projector(tokens).reshape(x.shape[0], -1)
                online_parts.append(projected_tokens)
            residual = self.online_adapter(torch.cat(online_parts, dim=-1))
            if drift_gate is None:
                drift_gate = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
            elif drift_gate.ndim == 1:
                drift_gate = drift_gate[:, None]
            representation = representation + drift_gate * residual
        raw = self.quantile_head(self.fusion_norm(representation))
        center = raw[:, :1]
        width = torch.nn.functional.softplus(raw[:, 1:])
        return torch.cat([center - width[:, :1], center, center + width[:, 1:]], dim=-1)

    def configure_online_adaptation(self, variant: str) -> list[nn.Parameter]:

        for parameter in self.parameters():
            parameter.requires_grad = True
        return list(self.parameters())

    def pretraining_parameters(self) -> list[nn.Parameter]:
        return self.configure_online_adaptation(self.variant)


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.view(-1, 1)
    q = torch.tensor([0.05, 0.50, 0.95], device=prediction.device, dtype=prediction.dtype).view(1, 3)
    error = target - prediction
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def make_behavior_vector(variant: str, long_stats: np.ndarray, recent_stats: np.ndarray) -> np.ndarray:
    if variant == "TS":
        return np.zeros(0, dtype=np.float32)
    if variant == "Long":
        return long_stats
    if variant == "Recent7d":
        return recent_stats
    if variant == "Dual":
        return np.concatenate([long_stats, recent_stats, recent_stats - long_stats]).astype(np.float32)
    raise ValueError(variant)


def make_feature(row: pd.Series, variant: str, long_stats: np.ndarray, recent_stats: np.ndarray,
                 semantic: np.ndarray | None = None) -> np.ndarray:
    seq = row.x_seq.reshape(-1).astype(np.float32)
    extra = row.x_extra.astype(np.float32)
    behavior = make_behavior_vector(variant, long_stats, recent_stats)
    parts = [seq, extra, behavior]
    if semantic is not None:
        parts.append(np.asarray(semantic, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def _level(value: float, low: float, high: float) -> str:
    if value < low:
        return "low"
    if value < high:
        return "moderate"
    return "high"


def behavior_token_prompts(long_stats: np.ndarray, recent_stats: np.ndarray) -> tuple[str, ...]:


    long_stats = np.asarray(long_stats, dtype=float)
    recent_stats = np.asarray(recent_stats, dtype=float)
    peak_hour = int(np.clip(round(recent_stats[3] * 23.0), 0, 23))
    drift = float(np.linalg.norm(recent_stats - long_stats))
    change = recent_stats - long_stats

    def trend(value: float, margin: float = 0.08) -> str:
        return "increasing" if value > margin else "decreasing" if value < -margin else "stable"

    long_hour = int(np.clip(round(long_stats[3] * 23.0), 0, 23))
    period = "overnight" if long_hour < 6 else "morning" if long_hour < 12 else "afternoon" if long_hour < 18 else "evening"
    anchor = (
        "This EV charging station has a long-term operating pattern. "
        f"Its load volatility is {_level(long_stats[1], 0.35, 0.85)}, "
        f"the zero-load frequency is {_level(long_stats[2], 0.15, 0.45)}, "
        f"and its dominant charging peak occurs in the {period} near hour {long_hour}. "
        f"The load ramping intensity is {_level(long_stats[4], 0.25, 0.70)}, "
        f"the high-load frequency is {_level(long_stats[5], 0.20, 0.45)}, "
        f"and day-to-day variability is {_level(long_stats[6], 0.20, 0.60)}. "
    )
    recent = (
        f"Its mean charging activity is {_level(recent_stats[0], 0.35, 0.85)} and is {trend(change[0])} relative to the long-term pattern.",
        f"Its load volatility is {_level(recent_stats[1], 0.35, 0.85)} and is {trend(change[1])}.",
        f"The zero-load frequency is {_level(recent_stats[2], 0.15, 0.45)} and is {trend(change[2])}.",
        f"The charging demand peaks near hour {peak_hour}, with a {_level(abs(change[3]), 0.10, 0.30)} peak-time displacement from the long-term behavior.",
        f"Its load ramping intensity is {_level(recent_stats[4], 0.25, 0.70)} and is {trend(change[4])}.",
        f"Its high-load frequency is {_level(recent_stats[5], 0.20, 0.45)} and is {trend(change[5])}.",
        f"Its day-to-day variability is {_level(recent_stats[6], 0.20, 0.60)}, and the overall behavior concept drift is {_level(drift, 0.30, 0.80)}.",
    )
    return tuple(anchor + "This EV charging station exhibits a recent seven-day operating pattern. " + clause for clause in recent)


class FrozenBehaviorLanguageModel:


    def __init__(self, model_name: str = "distilgpt2", device: str = "cpu",
                 local_files_only: bool = True, max_length: int = 160) -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.embedding_dim = int(self.model.config.hidden_size)

    @lru_cache(maxsize=8192)
    def encode_prompt(self, prompt: str) -> np.ndarray:
        tokens = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_length)
        tokens = {name: value.to(self.device) for name, value in tokens.items()}
        with torch.inference_mode():
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            embedding = torch.nn.functional.normalize(embedding, dim=-1)
        return embedding[0].cpu().numpy().astype(np.float32)


    def encode_behavior_tokens(self, long_stats: np.ndarray, recent_stats: np.ndarray) -> np.ndarray:


        prompts = behavior_token_prompts(long_stats, recent_stats)
        return np.stack([self.encode_prompt(prompt) for prompt in prompts]).astype(np.float32)
