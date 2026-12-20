"""Space-time patch extraction for dense fMRI arrays."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def validate_patch_sizes(spatial_patch_size: int, time_patch_size: int) -> None:
    if spatial_patch_size <= 0:
        raise ValueError("spatial_patch_size must be positive")
    if time_patch_size <= 0:
        raise ValueError("time_patch_size must be positive")


def patchify(
    x: torch.Tensor, *, spatial_patch_size: int, time_patch_size: int
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert ``(batch, channels, time)`` into flattened space-time patches.

    Returns ``(patches, (spatial_patches, time_patches))`` where patches have shape
    ``(batch, spatial_patches * time_patches, spatial_patch_size * time_patch_size)``.
    Missing edge channels/timepoints are zero-padded. Token ordering is spatial-major, then time:
    token ``p * time_patches + u`` is spatial patch ``p`` at temporal patch ``u``.
    """
    validate_patch_sizes(spatial_patch_size, time_patch_size)
    if x.ndim != 3:
        raise ValueError(f"expected (batch, channels, time), got shape {tuple(x.shape)}")
    batch, channels, timepoints = x.shape
    if channels == 0 or timepoints == 0:
        raise ValueError("channels and time must be non-empty")
    channel_padding = (-channels) % spatial_patch_size
    time_padding = (-timepoints) % time_patch_size
    padded = F.pad(x, (0, time_padding, 0, channel_padding))
    padded_channels = channels + channel_padding
    padded_time = timepoints + time_padding
    spatial_patches = padded_channels // spatial_patch_size
    temporal_patches = padded_time // time_patch_size
    patches = padded.reshape(
        batch,
        spatial_patches,
        spatial_patch_size,
        temporal_patches,
        time_patch_size,
    )
    patches = patches.permute(0, 1, 3, 2, 4).reshape(
        batch,
        spatial_patches * temporal_patches,
        spatial_patch_size * time_patch_size,
    )
    return patches.contiguous(), (spatial_patches, temporal_patches)


def unpatchify(
    patches: torch.Tensor,
    *,
    grid: tuple[int, int],
    spatial_patch_size: int,
    time_patch_size: int,
    channels: int | None = None,
    timepoints: int | None = None,
) -> torch.Tensor:
    """Inverse of :func:`patchify`, optionally cropping padding."""
    validate_patch_sizes(spatial_patch_size, time_patch_size)
    spatial_patches, temporal_patches = grid
    if patches.ndim != 3:
        raise ValueError(f"expected (batch, tokens, patch_dim), got {tuple(patches.shape)}")
    batch, tokens, patch_dim = patches.shape
    expected_tokens = spatial_patches * temporal_patches
    expected_dim = spatial_patch_size * time_patch_size
    if tokens != expected_tokens or patch_dim != expected_dim:
        raise ValueError(
            f"patch shape {(tokens, patch_dim)} does not match grid/dim "
            f"{(expected_tokens, expected_dim)}"
        )
    x = patches.reshape(
        batch,
        spatial_patches,
        temporal_patches,
        spatial_patch_size,
        time_patch_size,
    )
    x = x.permute(0, 1, 3, 2, 4).reshape(
        batch,
        spatial_patches * spatial_patch_size,
        temporal_patches * time_patch_size,
    )
    if channels is not None:
        x = x[:, :channels]
    if timepoints is not None:
        x = x[..., :timepoints]
    return x.contiguous()
