from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baseline_model import QuantileBaseline, TCN, ordered_quantiles


ONLINE_BASELINE_NAMES = ("FSNet", "OneNet")


def quantile_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    levels = prediction.new_tensor([0.05, 0.50, 0.95])
    error = target.reshape(-1, 1) - prediction
    return torch.maximum(levels * error, (levels - 1) * error).mean()


class GradientAdaptiveConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int,
                 memory_size: int = 32, slow_decay: float = 0.9,
                 fast_decay: float = 0.3, threshold: float = 0.75) -> None:
        super().__init__()
        if memory_size < 2 or not 0 <= fast_decay < slow_decay < 1 or not 0 < threshold < 1:
            raise ValueError("Invalid memory or gradient adaptation settings")
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.slow_decay = slow_decay
        self.fast_decay = fast_decay
        self.threshold = threshold
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.controller = nn.Sequential(nn.Linear(channels * kernel_size, 64), nn.SiLU(),
                                         nn.Linear(64, kernel_size + 2))
        coefficient_dim = channels * (kernel_size + 2)
        self.register_buffer("slow_gradient", torch.zeros_like(self.conv.weight))
        self.register_buffer("fast_gradient", torch.zeros_like(self.conv.weight))
        self.register_buffer("memory", torch.zeros(memory_size, coefficient_dim))
        self.register_buffer("memory_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("memory_pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("recalled", torch.zeros(coefficient_dim))
        self.register_buffer("recall_active", torch.zeros((), dtype=torch.bool))
        self.register_buffer("drift_events", torch.zeros((), dtype=torch.long))
        self.register_buffer("gradient_updates", torch.zeros((), dtype=torch.long))

    def coefficients(self) -> torch.Tensor:
        query = self.controller(self.slow_gradient.detach().clone().reshape(self.channels, -1))
        if bool(self.recall_active):
            query = self.threshold * query + (1 - self.threshold) * self.recalled.detach().clone().reshape_as(query)
        return query

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coefficients = self.coefficients()
        kernel_scale = 1 + 0.1 * torch.tanh(coefficients[:, :self.kernel_size])
        bias_shift = 0.1 * torch.tanh(coefficients[:, self.kernel_size])
        feature_scale = 1 + 0.1 * torch.tanh(coefficients[:, self.kernel_size + 1])
        padded = F.pad(x, ((self.kernel_size - 1) * self.dilation, 0))
        output = F.conv1d(padded, self.conv.weight * kernel_scale.unsqueeze(0),
                          self.conv.bias + bias_shift, dilation=self.dilation)
        return output * feature_scale.reshape(1, -1, 1)

    @torch.no_grad()
    def observe_gradient(self) -> None:
        if self.conv.weight.grad is None:
            return
        gradient = F.normalize(self.conv.weight.grad.detach().flatten(), dim=0).reshape_as(self.conv.weight)
        self.fast_gradient.mul_(self.fast_decay).add_(gradient, alpha=1 - self.fast_decay)
        alignment = F.cosine_similarity(self.fast_gradient.flatten(), self.slow_gradient.flatten(), dim=0)
        conflict = bool(self.gradient_updates > 0) and bool(alignment < -self.threshold)
        self.slow_gradient.mul_(self.slow_decay).add_(gradient, alpha=1 - self.slow_decay)
        query = self.controller(self.slow_gradient.reshape(self.channels, -1)).flatten()
        self.recall_active.fill_(False)
        count = int(self.memory_count)
        if conflict and count:
            scores = F.normalize(self.memory[:count], dim=1) @ F.normalize(query, dim=0)
            values, indices = scores.topk(min(2, count))
            attention = (values / 0.5).softmax(dim=0)
            self.recalled.copy_((attention[:, None] * self.memory[indices]).sum(dim=0))
            self.recall_active.fill_(True)
            self.drift_events.add_(1)
        pointer = int(self.memory_pointer)
        self.memory[pointer].copy_(query)
        self.memory_pointer.fill_((pointer + 1) % len(self.memory))
        self.memory_count.fill_(min(count + 1, len(self.memory)))
        self.gradient_updates.add_(1)


class AdaptiveTemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int,
                 memory_size: int, slow_decay: float, fast_decay: float,
                 threshold: float) -> None:
        super().__init__()
        self.first = GradientAdaptiveConv(channels, kernel_size, dilation, memory_size,
                                          slow_decay, fast_decay, threshold)
        self.second = GradientAdaptiveConv(channels, kernel_size, dilation, memory_size,
                                           slow_decay, fast_decay, threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.second(F.gelu(self.first(F.gelu(x))))


class FSNet(QuantileBaseline):
    def __init__(self, seq_len: int = 24, extra_dim: int = 36, hidden: int = 64,
                 levels: int = 3, kernel_size: int = 3, memory_size: int = 32,
                 slow_decay: float = 0.9, fast_decay: float = 0.3,
                 threshold: float = 0.75) -> None:
        super().__init__(seq_len, extra_dim)
        if min(hidden, levels, kernel_size) < 1:
            raise ValueError("hidden, levels and kernel_size must be positive")
        self.input_projection = nn.Conv1d(1, hidden, 1)
        self.backbone = nn.Sequential(*[
            AdaptiveTemporalBlock(hidden, kernel_size, 2 ** index, memory_size,
                                   slow_decay, fast_decay, threshold) for index in range(levels)
        ])
        self.head = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.architecture_config = dict(name="FSNet", hidden=hidden, levels=levels,
                                        kernel_size=kernel_size, memory_size=memory_size,
                                        slow_decay=slow_decay, fast_decay=fast_decay,
                                        threshold=threshold, output="ordered_quantiles")

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        sequence, extra = self.split_input(x)
        hidden = self.backbone(self.input_projection(sequence.transpose(1, 2)))[:, :, -1]
        return ordered_quantiles(self.head(torch.cat([hidden, extra], dim=-1)))

    def after_backward(self) -> None:
        for layer in self.modules():
            if isinstance(layer, GradientAdaptiveConv):
                layer.observe_gradient()


class VariableBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.second = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.second(F.gelu(self.first(F.gelu(x))))


class VariableExpert(QuantileBaseline):
    def __init__(self, seq_len: int, extra_dim: int, hidden: int, levels: int) -> None:
        super().__init__(seq_len, extra_dim)
        self.input_projection = nn.Conv1d(seq_len, hidden, 1)
        self.backbone = nn.Sequential(*[VariableBlock(hidden, 2 ** index) for index in range(levels)])
        self.head = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        sequence, extra = self.split_input(x)
        context = torch.cat([sequence, extra[:, None].expand(-1, self.seq_len, -1)], dim=-1)
        hidden = self.backbone(self.input_projection(context))[:, :, 0]
        return ordered_quantiles(self.head(torch.cat([hidden, extra], dim=-1)))


class OneNet(QuantileBaseline):
    def __init__(self, seq_len: int = 24, extra_dim: int = 36, hidden: int = 64,
                 levels: int = 3, kernel_size: int = 3, dropout: float = 0.1,
                 weight_lr: float = 0.001, decision_lr: float = 0.001) -> None:
        super().__init__(seq_len, extra_dim)
        self.temporal_expert = TCN(seq_len, extra_dim, hidden, levels, kernel_size, dropout)
        self.variable_expert = VariableExpert(seq_len, extra_dim, hidden, levels)
        self.weight_logit = nn.Parameter(torch.zeros(()))
        self.decision = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 32),
                                      nn.Tanh(), nn.Linear(32, 1))
        self.register_buffer("decision_bias", torch.zeros(()))
        self.register_buffer("ensemble_updates", torch.zeros((), dtype=torch.long))
        self.weight_lr = weight_lr
        self.decision_lr = decision_lr
        self.architecture_config = dict(name="OneNet", variant="TCN", hidden=hidden,
                                        levels=levels, kernel_size=kernel_size, dropout=dropout,
                                        weight_lr=weight_lr, decision_lr=decision_lr,
                                        variable_input="load history and repeated known covariates",
                                        output="ordered_quantiles")
        self._feedback = None

    def experts(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.temporal_expert(x), self.variable_expert(x)

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        first, second = self.experts(x)
        weight = torch.sigmoid(self.weight_logit + self.decision_bias.detach().clone())
        return weight * first + (1 - weight) * second

    def forecast_loss(self, x: torch.Tensor, target: torch.Tensor,
                      drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        first, second = self.experts(x)
        self._feedback = (first.detach(), second.detach(), target.detach())
        return quantile_loss(first, target) + quantile_loss(second, target)

    def configure_online_adaptation(self, variant: str | None = None) -> list[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = True
        with torch.no_grad():
            self.weight_logit.zero_()
            self.decision_bias.zero_()
        self.weight_optimizer = torch.optim.Adam([self.weight_logit], lr=self.weight_lr)
        self.decision_optimizer = torch.optim.Adam(self.decision.parameters(), lr=self.decision_lr)
        return list(self.temporal_expert.parameters()) + list(self.variable_expert.parameters())

    def after_update(self) -> None:
        if self._feedback is None:
            return
        first, second, target = self._feedback
        self._feedback = None
        base_weight = torch.sigmoid(self.weight_logit.detach())
        inputs = torch.cat([base_weight * first, (1 - base_weight) * second,
                            target.reshape(-1, 1).expand(-1, 3)], dim=-1)
        self.decision_optimizer.zero_grad(set_to_none=True)
        bias = self.decision(inputs)
        weight = torch.sigmoid(self.weight_logit.detach() + bias)
        loss = quantile_loss(weight * first + (1 - weight) * second, target)
        loss.backward()
        self.decision_optimizer.step()
        with torch.no_grad():
            self.decision_bias.copy_(self.decision(inputs).mean())
        self.weight_optimizer.zero_grad(set_to_none=True)
        weight = torch.sigmoid(self.weight_logit)
        loss = quantile_loss(weight * first + (1 - weight) * second, target)
        loss.backward()
        self.weight_optimizer.step()
        self.ensemble_updates.add_(1)

    def auxiliary_optimizer_state(self) -> dict:
        return dict(weight=self.weight_optimizer.state_dict(), decision=self.decision_optimizer.state_dict())


def build_online_baseline(name: str, seq_len: int, extra_dim: int, args) -> QuantileBaseline:
    if name == "FSNet":
        return FSNet(seq_len, extra_dim, args.hidden, args.tcn_levels, args.tcn_kernel_size,
                     args.fsnet_memory_size, args.fsnet_slow_decay, args.fsnet_fast_decay,
                     args.fsnet_threshold)
    if name == "OneNet":
        return OneNet(seq_len, extra_dim, args.hidden, args.tcn_levels, args.tcn_kernel_size,
                      args.tcn_dropout, args.onenet_weight_lr, args.onenet_decision_lr)
    raise ValueError(f"Unknown online baseline: {name}")
