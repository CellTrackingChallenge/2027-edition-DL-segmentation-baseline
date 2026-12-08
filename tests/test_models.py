"""Tests that need cellpose and PyTorch: models, GPU handling, train(); skipped without them."""

import numpy as np
import pytest

pytest.importorskip("cellpose")
torch = pytest.importorskip("torch")

from cellpose_data import DataError, TrainItem, train  # noqa: E402

rng = np.random.default_rng(0)


def _image(shape=(32, 40)):
    return rng.random(shape, dtype=np.float32)


def _mask(shape=(32, 40), label=3):
    m = np.zeros(shape, np.uint16)
    m[4:12, 5:15] = label
    return m


def test_train_refuses_3d_items(tmp_path):
    items = [
        TrainItem("flat", 0, _image, _mask),
        TrainItem("vol", 1, lambda: _image((4, 32, 40)), lambda: _mask((4, 32, 40))),
    ]
    with pytest.raises(DataError, match=r"2D images only.*1 training item\(s\) are 3D.*xy_planes.*vol"):
        train(None, items)  # fails before the model is used


# ------------------------------------------------------------------ gpu


class _FakeModel:
    """The parts of a CellposeModel that the gpu handling touches."""

    def __init__(self):
        import torch

        self.net = torch.nn.Linear(2, 2)
        self.device = torch.device("cpu")
        self.gpu = False


@pytest.mark.parametrize("gpu", [True, 1.0, "1"])
def test_gpu_must_be_plain_integer(gpu):
    from cellpose_data import _to_gpu

    with pytest.raises(TypeError, match="zero-based integer"):
        _to_gpu(_FakeModel(), gpu)


def test_gpu_none_leaves_model_alone():
    from cellpose_data import _to_gpu

    model = _FakeModel()
    _to_gpu(model, None)
    assert model.device.type == "cpu" and model.gpu is False


cuda = torch.cuda
needs_cuda = pytest.mark.skipif(not cuda.is_available(), reason="no CUDA card")


@needs_cuda
@pytest.mark.parametrize("gpu", [-1, 10_000])
def test_gpu_out_of_range_lists_cards(gpu):
    from cellpose_data import _to_gpu

    with pytest.raises(ValueError, match=r"out of range: \d+ CUDA card\(s\) visible \(0: "):
        _to_gpu(_FakeModel(), gpu)


@needs_cuda
def test_gpu_moves_network_and_device():
    from cellpose_data import _to_gpu

    last = cuda.device_count() - 1
    model = _FakeModel()
    _to_gpu(model, last)
    assert str(model.device) == f"cuda:{last}" and model.gpu is True
    assert next(model.net.parameters()).device == model.device


@needs_cuda
def test_train_and_segment_check_gpu_first():
    with pytest.raises(ValueError, match="out of range"):
        train(_FakeModel(), [], gpu=10_000)  # before complaining about the empty item list
    from cellpose_data import segment

    with pytest.raises(ValueError, match="out of range"):
        segment(_FakeModel(), _image(), gpu=10_000)


@needs_cuda
def test_gpu_same_card_is_a_no_op(caplog):
    from cellpose_data import _to_gpu

    model = _FakeModel()
    _to_gpu(model, 0)
    weights = next(model.net.parameters())
    caplog.clear()
    with caplog.at_level("INFO", logger="cellpose_data"):
        _to_gpu(model, 0)
    assert next(model.net.parameters()) is weights and not caplog.records


@needs_cuda
def test_gpu_fixes_stale_recorded_device_without_moving():
    import torch
    from cellpose_data import _to_gpu

    model = _FakeModel()
    model.net.to("cuda:0")  # weights already there, `model.device` still says cpu
    weights = next(model.net.parameters())
    _to_gpu(model, 0)
    assert model.device == torch.device("cuda:0") and model.gpu is True
    assert next(model.net.parameters()) is weights


# ------------------------------------------------------------------ model loading


def test_builtin_model_names_come_from_cellpose():
    from cellpose import models
    from cellpose_data import builtin_model_names

    assert builtin_model_names() == list(models.MODEL_NAMES) and "cpsam_v2" in builtin_model_names()


def test_load_builtin_model_unknown_name_lists_available():
    from cellpose_data import ModelError, load_builtin_model

    with pytest.raises(ModelError, match=r"'cyto9' is not an official.*available: .*cpsam_v2"):
        load_builtin_model("cyto9")


def test_load_model_missing_path_lists_folder(tmp_path):
    from cellpose_data import ModelError, load_model

    (tmp_path / "my_model").write_bytes(b"x")
    with pytest.raises(ModelError, match=r"my_modle does not exist; files in .*: my_model"):
        load_model(tmp_path / "my_modle")


def test_load_model_folder_lists_model_files(tmp_path):
    from cellpose_data import ModelError, load_model

    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "run1").write_bytes(b"x")
    with pytest.raises(ModelError, match=r"is a folder, give the model file itself.*models/run1"):
        load_model(tmp_path)


def test_load_model_not_a_model_file(tmp_path):
    from cellpose_data import ModelError, load_model

    (tmp_path / "junk").write_bytes(b"not a model")
    with pytest.raises(ModelError, match=r"Cannot load the cellpose model .*junk"):
        load_model(tmp_path / "junk", gpu=None)


@needs_cuda
def test_load_model_checks_gpu(tmp_path):
    from cellpose_data import load_model

    (tmp_path / "m").write_bytes(b"x")
    with pytest.raises(ValueError, match="out of range"):
        load_model(tmp_path / "m", gpu=10_000)


@needs_cuda
def test_builtin_model_saved_and_loaded_back(tmp_path):
    """Loads the cached cpsam_v2 (downloads ~1.2 GB if it is not cached yet)."""
    import torch
    from cellpose_data import load_builtin_model, load_model

    last = cuda.device_count() - 1
    model = load_builtin_model("cpsam_v2", gpu=last)
    assert model.device == torch.device(f"cuda:{last}")
    assert next(model.net.parameters()).device == model.device
    model.net.save_model(str(tmp_path / "copy"))
    del model

    loaded = load_model(tmp_path / "copy", gpu=last)
    assert loaded.pretrained_model == str((tmp_path / "copy").resolve())
    assert loaded.device == torch.device(f"cuda:{last}")
