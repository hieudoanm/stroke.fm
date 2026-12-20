import torch

from stroke_model.patchify import patchify, unpatchify


def test_patchify_token_order() -> None:
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    patches, grid = patchify(x, spatial_patch_size=1, time_patch_size=2)
    assert grid == (2, 2)
    assert patches.shape == (1, 4, 2)
    assert patches[0, 0].tolist() == [0, 1]
    assert patches[0, 1].tolist() == [2, 3]
    assert patches[0, 2].tolist() == [4, 5]
    assert patches[0, 3].tolist() == [6, 7]


def test_patchify_unpatchify_roundtrip_with_padding() -> None:
    x = torch.randn(2, 5, 7)
    patches, grid = patchify(x, spatial_patch_size=3, time_patch_size=4)
    restored = unpatchify(
        patches,
        grid=grid,
        spatial_patch_size=3,
        time_patch_size=4,
        channels=5,
        timepoints=7,
    )
    assert torch.equal(restored, x)
