"""Masked spatiotemporal transformer for fMRI foundation-model pretraining."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .config import StrokeModelConfig
from .patchify import patchify


def trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    with torch.no_grad():
        return tensor.normal_(0.0, std).clamp_(-2 * std, 2 * std)


class StrokeBrainFoundationModel(nn.Module):
    """A masked autoencoder over space-time fMRI patches.

    The encoder consumes only visible tokens during pretraining. ``encode`` runs without masking
    and returns contextual tokens for downstream probes; ``embed`` mean-pools those tokens.
    """

    def __init__(self, config: StrokeModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or StrokeModelConfig()
        self.config.validate()
        cfg = self.config
        self.input_projection = nn.Linear(cfg.patch_dim, cfg.embed_dim)
        self.spatial_position = nn.Parameter(torch.zeros(1, cfg.max_spatial_patches, cfg.embed_dim))
        self.temporal_position = nn.Parameter(torch.zeros(1, cfg.max_time_patches, cfg.embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.encoder_heads,
            dim_feedforward=int(cfg.embed_dim * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.encoder_depth,
            enable_nested_tensor=False,
        )
        self.encoder_norm = nn.LayerNorm(cfg.embed_dim, eps=cfg.layer_norm_eps)

        self.decoder_projection = (
            nn.Linear(cfg.embed_dim, cfg.decoder_dim)
            if cfg.embed_dim != cfg.decoder_dim
            else nn.Identity()
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_dim))
        self.decoder_spatial_position = nn.Parameter(
            torch.zeros(1, cfg.max_spatial_patches, cfg.decoder_dim)
        )
        self.decoder_temporal_position = nn.Parameter(
            torch.zeros(1, cfg.max_time_patches, cfg.decoder_dim)
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.decoder_dim,
            nhead=cfg.decoder_heads,
            dim_feedforward=int(cfg.decoder_dim * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=cfg.decoder_depth,
            enable_nested_tensor=False,
        )
        self.decoder_norm = nn.LayerNorm(cfg.decoder_dim, eps=cfg.layer_norm_eps)
        self.decoder_prediction = nn.Linear(cfg.decoder_dim, cfg.patch_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        trunc_normal_(self.spatial_position)
        trunc_normal_(self.temporal_position)
        trunc_normal_(self.decoder_spatial_position)
        trunc_normal_(self.decoder_temporal_position)
        trunc_normal_(self.mask_token)

    def _position_embedding(
        self,
        grid: tuple[int, int],
        *,
        spatial: torch.Tensor,
        temporal: torch.Tensor,
    ) -> torch.Tensor:
        spatial_count, temporal_count = grid
        if spatial_count > spatial.shape[1]:
            raise ValueError(
                f"input has {spatial_count} spatial patches; maximum is {spatial.shape[1]}"
            )
        if temporal_count > temporal.shape[1]:
            raise ValueError(
                f"input has {temporal_count} temporal patches; maximum is {temporal.shape[1]}"
            )
        width = spatial.shape[-1]
        spatial_embedding = spatial[:, :spatial_count].unsqueeze(2)
        temporal_embedding = temporal[:, :temporal_count].unsqueeze(1)
        embedding = spatial_embedding + temporal_embedding
        return embedding.reshape(1, spatial_count * temporal_count, width)

    def encoder_position_embedding(self, grid: tuple[int, int]) -> torch.Tensor:
        return self._position_embedding(
            grid, spatial=self.spatial_position, temporal=self.temporal_position
        )

    def decoder_position_embedding(self, grid: tuple[int, int]) -> torch.Tensor:
        return self._position_embedding(
            grid,
            spatial=self.decoder_spatial_position,
            temporal=self.decoder_temporal_position,
        )

    @staticmethod
    def random_masking(
        tokens: torch.Tensor, mask_ratio: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-batch random token subsetting, following the masked-autoencoder design."""
        batch, token_count, width = tokens.shape
        keep_count = max(1, int(round(token_count * (1 - mask_ratio))))
        noise = torch.rand(batch, token_count, device=tokens.device)
        shuffle = torch.argsort(noise, dim=1)
        restore = torch.argsort(shuffle, dim=1)
        keep = shuffle[:, :keep_count]
        visible = torch.gather(tokens, 1, keep.unsqueeze(-1).expand(-1, -1, width))
        mask = torch.ones(batch, token_count, device=tokens.device, dtype=torch.bool)
        mask.scatter_(1, keep, False)
        return visible, mask, restore

    def encode_patches(
        self, patches: torch.Tensor, grid: tuple[int, int], *, mask_ratio: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        tokens = self.input_projection(patches)
        tokens = tokens + self.encoder_position_embedding(grid).to(tokens.dtype)
        mask = restore = None
        if mask_ratio > 0:
            tokens, mask, restore = self.random_masking(tokens, mask_ratio)
        encoded = self.encoder(tokens)
        return self.encoder_norm(encoded), mask, restore

    def channel_validity_token_mask(
        self, valid_channels: torch.Tensor, grid: tuple[int, int]
    ) -> torch.Tensor:
        """Expand ``(batch, channels)`` validity to token loss mask for a patch grid.

        A spatial patch remains loss-eligible when at least one of its channels is valid. The mask
        is replicated across temporal patches because token order is spatial-major, then time.
        Completely invalid/padded patches can then be excluded without treating lesion-induced or
        coverage-induced zeros as signal to imitate.
        """
        if valid_channels.ndim == 1:
            valid_channels = valid_channels.unsqueeze(0)
        if valid_channels.ndim != 2:
            raise ValueError("valid_channels must have shape (batch, channels) or (channels,)")
        spatial_count, temporal_count = grid
        patch_size = self.config.spatial_patch_size
        required = spatial_count * patch_size
        if valid_channels.shape[1] > required:
            raise ValueError(
                f"valid_channels has {valid_channels.shape[1]} channels for at most {required}"
            )
        padding = required - valid_channels.shape[1]
        valid = valid_channels.bool()
        if padding:
            valid = torch.nn.functional.pad(valid, (0, padding), value=False)
        spatial_valid = valid.reshape(valid.shape[0], spatial_count, patch_size).any(dim=-1)
        return spatial_valid.repeat_interleave(temporal_count, dim=1)

    def reconstruction_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean squared reconstruction error over selected tokens.

        Targets are normalized independently within each patch so high-variance patches do not
        dominate the objective. ``loss_mask`` can exclude tokens known to be invalid, for example
        tokens completely outside brain coverage in a future lesion-aware objective.
        """
        mean = target.mean(dim=-1, keepdim=True)
        variance = target.var(dim=-1, unbiased=False, keepdim=True)
        normalized = (target - mean) / torch.sqrt(variance + 1e-6)
        per_token = (prediction - normalized).pow(2).mean(dim=-1)
        selected = torch.ones_like(per_token, dtype=torch.bool) if mask is None else mask.bool()
        if loss_mask is not None:
            selected &= loss_mask.bool()
        selected_count = selected.sum().clamp_min(1)
        return (per_token * selected).sum() / selected_count

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask_ratio: float | None = None,
        loss_mask: torch.Tensor | None = None,
        valid_channels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run masked reconstruction pretraining on ``(batch, channels, time)`` input.

        ``valid_channels`` optionally marks channels with real brain coverage. Tokens whose spatial
        patch has no valid channels are excluded from reconstruction loss.
        """
        cfg = self.config
        ratio = cfg.mask_ratio if mask_ratio is None else mask_ratio
        patches, grid = patchify(
            x,
            spatial_patch_size=cfg.spatial_patch_size,
            time_patch_size=cfg.time_patch_size,
        )
        latent, mask, restore = self.encode_patches(patches, grid, mask_ratio=ratio)
        decoder_input = self.decoder_projection(latent)
        batch, _, decoder_width = decoder_input.shape
        token_count = patches.shape[1]
        if restore is not None:
            visible_count = decoder_input.shape[1]
            mask_tokens = self.mask_token.expand(batch, token_count - visible_count, -1)
            decoder_input = torch.cat([decoder_input, mask_tokens], dim=1)
            decoder_input = torch.gather(
                decoder_input,
                1,
                restore.unsqueeze(-1).expand(-1, -1, decoder_width),
            )
        decoder_input = decoder_input + self.decoder_position_embedding(grid).to(
            decoder_input.dtype
        )
        decoded = self.decoder(decoder_input)
        decoded = self.decoder_norm(decoded)
        prediction = self.decoder_prediction(decoded)
        if valid_channels is not None:
            channel_tokens = self.channel_validity_token_mask(valid_channels, grid)
            loss_mask = channel_tokens if loss_mask is None else loss_mask & channel_tokens
        if cfg.mask_zero_targets:
            nonzero_targets = patches.abs().amax(dim=-1) > 0
            loss_mask = nonzero_targets if loss_mask is None else loss_mask & nonzero_targets
        loss = self.reconstruction_loss(prediction, patches, mask, loss_mask)
        return {
            "loss": loss,
            "prediction": prediction,
            "target": patches,
            "mask": mask,
            "latent": latent,
            "grid": grid,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a window without token masking and return contextual tokens."""
        patches, grid = patchify(
            x,
            spatial_patch_size=self.config.spatial_patch_size,
            time_patch_size=self.config.time_patch_size,
        )
        encoded, _, _ = self.encode_patches(patches, grid, mask_ratio=0.0)
        return encoded

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Mean-pooled window embedding for linear probes and retrieval."""
        return self.encode(x).mean(dim=1)

    def parameter_count(self, *, encoder_only: bool = False) -> int:
        """Number of trainable parameters, optionally excluding decoder/prediction weights."""
        if not encoder_only:
            return sum(parameter.numel() for parameter in self.parameters())
        decoder_prefixes = (
            "decoder_projection",
            "mask_token",
            "decoder_spatial_position",
            "decoder_temporal_position",
            "decoder.",
            "decoder_norm",
            "decoder_prediction",
        )
        return sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if not name.startswith(decoder_prefixes)
        )


def parameter_summary(model: StrokeBrainFoundationModel) -> dict[str, Any]:
    """Small serializable model summary used in checkpoints and experiment cards."""
    return {
        "parameters": model.parameter_count(),
        "encoder_parameters": model.parameter_count(encoder_only=True),
        "parameters_millions": round(model.parameter_count() / 1e6, 3),
        "encoder_parameters_millions": round(model.parameter_count(encoder_only=True) / 1e6, 3),
        "config": model.config.to_dict(),
    }
