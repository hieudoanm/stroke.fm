import torch

from stroke_model.checkpointing import load_checkpoint, save_checkpoint
from stroke_model.config import get_preset
from stroke_model.model import StrokeBrainFoundationModel


def test_checkpoint_roundtrip(tmp_path) -> None:
    model = StrokeBrainFoundationModel(get_preset("smoke"))
    x = torch.randn(1, 32, 16)
    before = model.embed(x)
    path = save_checkpoint(tmp_path / "last.pt", model=model, epoch=0, step=1)
    loaded, payload = load_checkpoint(path)
    after = loaded.embed(x)
    assert payload["step"] == 1
    assert torch.allclose(before, after)
