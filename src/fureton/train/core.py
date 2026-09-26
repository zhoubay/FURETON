"""Shared projection, symmetric InfoNCE and optimization for frozen features."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


class ProjectionHead(nn.Module):
    """Linear → GELU → LayerNorm → Linear → L2 normalization."""

    def __init__(self, in_dim, hidden_dim=512, out_dim=128):
        super().__init__()
        for name, value in (("in_dim", in_dim), ("hidden_dim", hidden_dim), ("out_dim", out_dim)):
            _positive_integer(value, name)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, features):
        return F.normalize(self.net(features), p=2, dim=-1)


class ContrastiveProjector(nn.Module):
    """One query/candidate-shared head with a learnable inverse temperature.

    Inputs are pooled, frozen features. ``log_temp`` parameterizes the positive
    logit multiplier ``exp(log_temp) = 1 / temperature``. Retrieval uses only
    ``embed_features``; its normalized vectors do not depend on temperature.
    """

    def __init__(self, head, temperature=0.07):
        super().__init__()
        if not isinstance(head, ProjectionHead):
            raise ValueError("head must be a ProjectionHead")
        _finite_positive(temperature, "temperature")
        self.head = head
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))

    def embed_features(self, features):
        """Project detached pooled features without a backbone gradient path."""
        return self.head(features.detach())

    def forward_features(self, q_features, c_features):
        return self.embed_features(q_features), self.embed_features(c_features), self.log_temp.exp()

    def forward(self, q_features, c_features):
        return self.forward_features(q_features, c_features)


def symmetric_infonce_loss(q_emb, c_emb, logit_scale):
    """Mean of query→candidate and candidate→query diagonal cross entropies.

    Every off-diagonal entry remains an in-batch negative, including other
    relevant pairs. ``logit_scale`` multiplies dot products and equals 1/τ.
    """
    if q_emb.ndim != 2 or c_emb.ndim != 2 or q_emb.shape != c_emb.shape:
        raise ValueError("Query and candidate embeddings must have the same matrix shape")
    if q_emb.shape[0] < 2 or q_emb.shape[1] < 1:
        raise ValueError("InfoNCE requires at least two pairs with nonempty embeddings")
    if isinstance(logit_scale, torch.Tensor):
        if logit_scale.ndim != 0:
            raise ValueError("logit_scale must be a scalar")
        _finite_positive(logit_scale.detach().item(), "logit_scale")
    else:
        _finite_positive(logit_scale, "logit_scale")
    logits = (q_emb @ c_emb.T) * logit_scale
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def make_optimizer_and_scheduler(model, total_steps, head_lr=1e-3,
                                 temperature_lr=1e-4, weight_decay=1e-4):
    """AdamW with separate head/scale rates and a per-update cosine schedule.

    Call ``optimizer.step()`` then ``scheduler.step()`` after each update.
    Both parameter groups use the specified weight decay; gradients should be
    clipped to norm 1.0 by the training loop before the optimizer update.
    """
    if not isinstance(model, ContrastiveProjector):
        raise ValueError("model must be a ContrastiveProjector")
    _positive_integer(total_steps, "total_steps")
    _finite_positive(head_lr, "head_lr")
    _finite_positive(temperature_lr, "temperature_lr")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    optimizer = torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": head_lr},
        {"params": [model.log_temp], "lr": temperature_lr},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    return optimizer, scheduler
