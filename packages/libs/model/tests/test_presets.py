"""Every named model size must build, run a forward pass, and scale monotonically."""

from pathlib import Path

import pytest
import torch

from stroke_model import StrokeBrainFoundationModel, StrokeModelConfig, get_preset

SIZES = ["xtiny", "tiny", "small", "base", "large"]
CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize("name", SIZES)
def test_preset_forward(name: str) -> None:
    torch.manual_seed(0)
    config = get_preset(name)
    model = StrokeBrainFoundationModel(config)
    # One spatial patch (spatial_patch_size channels) and eight temporal
    # patches (16 frames / time_patch_size) keeps the CPU forward cheap.
    output = model(torch.randn(1, config.spatial_patch_size, 16))
    assert torch.isfinite(output["loss"])


@pytest.mark.parametrize("name", SIZES)
def test_preset_matches_json_config(name: str) -> None:
    from_json = StrokeModelConfig.from_json(CONFIGS_DIR / f"{name}.json")
    assert from_json == get_preset(name)


def test_size_ladder_is_monotonic() -> None:
    counts = {
        name: StrokeBrainFoundationModel(get_preset(name)).parameter_count() for name in SIZES
    }
    ordered = [counts[name] for name in SIZES]
    assert ordered == sorted(ordered)
    assert len(set(ordered)) == len(ordered)


def test_unknown_preset_rejected() -> None:
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("huge")
