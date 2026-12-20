"""Downstream heads for adaptation to stroke cohorts."""

from __future__ import annotations

import torch
from torch import nn


class StrokeOutcomeHead(nn.Module):
    """Mean-pooled token classification/regression head with optional clinical covariates.

    This head is intentionally generic: meaningful clinical prediction requires cohort-specific
    labels, split discipline, calibration, and external validation.
    """

    def __init__(
        self,
        embedding_dim: int,
        output_dim: int = 1,
        *,
        covariate_dim: int = 0,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        input_dim = embedding_dim + covariate_dim
        hidden_dim = hidden_dim or input_dim
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, tokens: torch.Tensor, covariates: torch.Tensor | None = None) -> torch.Tensor:
        embedding = tokens.mean(dim=1)
        if covariates is not None:
            embedding = torch.cat([embedding, covariates], dim=-1)
        return self.network(embedding)
