import numpy as np

from stroke_model.data import NPZWindowDataset, SyntheticStrokeDataset, collate_windows


def test_npz_window_dataset(tmp_path) -> None:
    windows = np.random.default_rng(0).normal(size=(3, 8, 16)).astype(np.float32)
    np.savez_compressed(tmp_path / "a.npz", windows=windows)
    dataset = NPZWindowDataset(tmp_path)
    assert len(dataset) == 3
    assert dataset[0].shape == (8, 16)
    assert np.allclose(dataset[1].numpy(), windows[1])


def test_collate_pads_channels_and_time() -> None:
    import torch

    batch = [torch.ones(4, 6), torch.ones(5, 3)]
    output = collate_windows(batch)
    assert output.shape == (2, 5, 6)
    assert output[1, 4, :3].sum() == 3
    assert output[1, 4, 3:].sum() == 0


def test_synthetic_dataset_is_deterministic() -> None:
    first = SyntheticStrokeDataset(length=4)
    second = SyntheticStrokeDataset(length=4)
    assert (first[0] == second[0]).all()
    assert not (first[0] == first[1]).all()


def test_npz_valid_channels_collate(tmp_path) -> None:
    import torch

    from stroke_model.data import collate_window_samples

    windows = np.ones((2, 4, 16), dtype=np.float32)
    valid = np.array([True, True, False, False])
    np.savez_compressed(tmp_path / "valid.npz", windows=windows, valid_channels=valid)
    dataset = NPZWindowDataset(tmp_path, return_valid_channels=True)
    sample = dataset[0]
    assert isinstance(sample, tuple)
    x, valid_batch = collate_window_samples([sample])
    assert x.shape == (1, 4, 16)
    assert valid_batch is not None
    assert valid_batch[0, :2].all()
    assert not valid_batch[0, 2:].any()
    assert torch.isfinite(x).all()
