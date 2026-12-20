import torch

from stroke_model import StrokeBrainFoundationModel, get_preset


def tiny_model() -> StrokeBrainFoundationModel:
    return StrokeBrainFoundationModel(get_preset("smoke"))


def test_forward_backward() -> None:
    torch.manual_seed(0)
    model = tiny_model()
    x = torch.randn(2, 32, 16)
    output = model(x)
    assert output["prediction"].shape == output["target"].shape
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


def test_encode_and_embed_shapes() -> None:
    model = tiny_model()
    x = torch.randn(2, 32, 16)
    tokens = model.encode(x)
    # 32 channels / 16 per spatial patch = 2; 16 timepoints / 2 per patch = 8.
    assert tokens.shape == (2, 16, 64)
    assert model.embed(x).shape == (2, 64)


def test_no_mask_forward_uses_all_tokens() -> None:
    model = tiny_model()
    output = model(torch.randn(1, 32, 16), mask_ratio=0.0)
    assert output["mask"] is None
    assert torch.isfinite(output["loss"])


def test_invalid_input_rank() -> None:
    model = tiny_model()
    try:
        model(torch.randn(32, 16))
    except ValueError as exc:
        assert "batch, channels, time" in str(exc)
    else:
        raise AssertionError("rank-2 input should fail")


def test_channel_validity_excludes_empty_spatial_patch() -> None:
    model = tiny_model()
    valid = torch.ones(1, 32, dtype=torch.bool)
    valid[:, 16:] = False  # second spatial patch invalid when patch size is 16
    mask = model.channel_validity_token_mask(valid, (2, 8))
    assert mask.shape == (1, 16)
    assert mask[0, :8].all()
    assert not mask[0, 8:].any()
    output = model(torch.randn(1, 32, 16), valid_channels=valid)
    assert torch.isfinite(output["loss"])
