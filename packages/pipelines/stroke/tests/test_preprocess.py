import numpy as np

from stroke_ai.pipeline.preprocess import make_windows, temporal_zscore


def test_temporal_zscore_preserves_zero_variance_channel() -> None:
    array = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    result = temporal_zscore(array)
    assert np.allclose(result[0], 0.0)
    assert np.allclose(result[1].mean(), 0.0)
    assert np.allclose(result[1].std(), 1.0, atol=1e-6)


def test_make_windows_complete_only() -> None:
    array = np.arange(20, dtype=np.float32).reshape(2, 10)
    windows = make_windows(array, window_timepoints=4, stride_timepoints=3)
    assert windows.shape == (3, 2, 4)
    assert np.array_equal(windows[0], array[:, :4])
    assert np.array_equal(windows[-1], array[:, 6:10])


def test_make_windows_too_short() -> None:
    windows = make_windows(np.zeros((2, 3), dtype=np.float32), window_timepoints=4)
    assert windows.shape == (0, 2, 4)


def test_resample_linear_time() -> None:
    from stroke_ai.pipeline.preprocess import resample_linear_time

    array = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    result = resample_linear_time(array, source_step=0.5, target_step=1.0)
    assert result.shape[-1] == 2
    assert np.allclose(result, [0.5, 2.5])


def test_fmriprep_command_contains_cifti_requirements(tmp_path) -> None:
    from stroke_ai.pipeline.fmriprep import fmriprep_docker_command, shell_command

    command = fmriprep_docker_command(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        license_file=tmp_path / "license.txt",
        participant_label="01",
    )
    rendered = shell_command(command)
    assert "--cifti-output 91k" in rendered
    assert "--output-spaces fsLR" in rendered
    assert "--participant-label 01" in rendered
    assert "/license.txt" in command
