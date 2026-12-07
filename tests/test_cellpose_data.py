import numpy as np
import ngff_zarr as nz
import pytest
import tifffile

from cellpose_data import (
    DataError,
    TrainItem,
    file_number,
    materialize,
    tiff_items,
    train,
    validate,
    xy_planes,
    zarr_items,
)

rng = np.random.default_rng(0)


def _image(shape=(32, 40)):
    return rng.random(shape, dtype=np.float32)


def _mask(shape=(32, 40), label=3):
    m = np.zeros(shape, np.uint16)
    m[4:12, 5:15] = label
    return m


# ------------------------------------------------------------------ validate


@pytest.mark.parametrize(
    "image",
    [
        (_image() * 255).astype(np.uint8),
        (_image() * 60000).astype(np.uint16),
        (_image() * 1000 - 500).astype(np.int32),
        _image() * 7.5 - 3,  # float, outside [0, 1]
        _image().astype(np.float64),
        np.full((32, 40), 42, np.uint16),  # flat image: cellpose normalizes it to zeros
    ],
    ids=lambda a: str(a.dtype),
)
def test_validate_accepts_raw_unchanged(image):
    out, mask = validate(image, _mask())
    assert out is image and mask.dtype == np.uint16


@pytest.mark.parametrize(
    "image, mask, message",
    [
        (_image() > 0.5, _mask(), "integer or floating point dtype"),
        (_image().astype(np.complex64), _mask(), "integer or floating point dtype"),
        (np.full((32, 40), np.nan, np.float32), _mask(), "NaN/inf"),
        (_image((2, 3, 32, 40)), _mask((2, 3, 32, 40)), "must be 2D (Y, X) or 3D (Z, Y, X)"),
        (_image((3, 32, 40)), _mask(), "differs from mask shape"),
        (_image(), _mask((32, 41)), "differs from mask shape"),
        (_image(), _mask().astype(np.float32), "integer dtype"),
        (_image(), -_mask().astype(np.int32), "negative labels"),
    ],
)
def test_validate_rejects(image, mask, message):
    with pytest.raises(DataError, match="Invalid training item") as e:
        validate(image, mask, "test-item")
    assert message in str(e.value) and "test-item" in str(e.value)


def test_validate_accepts_3d():
    image, mask = validate(_image((5, 32, 40)), _mask((5, 32, 40)))
    assert image.shape == mask.shape == (5, 32, 40)


def test_validate_reports_all_problems():
    with pytest.raises(DataError) as e:
        validate(np.zeros((1, 2, 3, 4), bool), np.zeros((5, 5), np.float32))
    text = str(e.value)
    assert "must be 2D (Y, X) or 3D" in text and "floating point dtype" in text and "integer dtype" in text


# ------------------------------------------------------------------ tiff


@pytest.mark.parametrize(
    "name, number",
    [("t005.tif", 5), ("man_seg005.tif", 5), ("img_2_017.TIFF", 17), ("x12y.tif", 12)],
)
def test_file_number(name, number, tmp_path):
    assert file_number(tmp_path / name) == number


def _write_tiff_pair(raw_dir, masks_dir, numbers, raw_fmt="t{:03d}.tif", mask_fmt="man_seg{:03d}.tif"):
    raw_dir.mkdir(exist_ok=True)
    masks_dir.mkdir(exist_ok=True)
    data = {}
    for n in numbers:
        image, mask = _image(), _mask(label=n + 1)
        tifffile.imwrite(raw_dir / raw_fmt.format(n), image, compression="zlib")
        tifffile.imwrite(masks_dir / mask_fmt.format(n), mask, compression="zlib")
        data[n] = (image, mask)
    return data


def test_tiff_items_pairs_by_last_number_and_follows_masks(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "some_masks"
    data = _write_tiff_pair(raw, masks, [0, 2, 5])
    tifffile.imwrite(raw / "t007.tif", _image())  # raw without mask: ignored
    items = tiff_items(raw, masks)
    assert [i.key for i in items] == [0, 2, 5]
    images, labels = materialize(items, progress=False)
    for n, image, mask in zip([0, 2, 5], images, labels):
        np.testing.assert_array_equal(image, data[n][0])
        np.testing.assert_array_equal(mask, data[n][1])


def test_tiff_items_mask_without_raw(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    _write_tiff_pair(raw, masks, [1])
    tifffile.imwrite(masks / "seg009.tif", _mask())
    with pytest.raises(DataError, match="have no raw image.*seg009.tif"):
        tiff_items(raw, masks)


def test_tiff_items_ambiguous_numbers(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    _write_tiff_pair(raw, masks, [1])
    tifffile.imwrite(raw / "other001.tif", _image())
    with pytest.raises(DataError, match="Ambiguous pairing"):
        tiff_items(raw, masks)


def test_tiff_items_missing_or_empty_folder(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataError, match="does not exist"):
        tiff_items(tmp_path / "nope", tmp_path / "empty")
    with pytest.raises(DataError, match="contains no .tif"):
        tiff_items(tmp_path / "empty", tmp_path / "empty")


def test_tiff_items_bad_content_fails_on_load(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir(), masks.mkdir()
    tifffile.imwrite(raw / "t000.tif", (_image() * 255).astype(np.uint8))
    tifffile.imwrite(masks / "m000.tif", _mask().astype(np.float32))
    (item,) = tiff_items(raw, masks)
    with pytest.raises(DataError, match=r"(?s)m000.tif.*mask must have an integer dtype"):
        item.load()


# ------------------------------------------------------------------ zarr


def _write_zarr(path, raw, labels: dict[str, np.ndarray]):
    dims = {2: ["y", "x"], 3: ["t", "y", "x"], 4: ["t", "z", "y", "x"]}[raw.ndim]
    nz.to_ngff_zarr(path, nz.to_multiscales(nz.to_ngff_image(raw, dims=dims)))
    for name, lab in labels.items():
        nz.to_ngff_zarr(path / "labels" / name, nz.to_multiscales(nz.to_ngff_image(lab, dims=dims)))


def test_zarr_items_skips_unannotated_planes(tmp_path):
    raw = _image((4, 32, 40))
    lab = np.zeros((4, 32, 40), np.uint16)
    lab[1], lab[3] = _mask(label=2), _mask(label=9)
    _write_zarr(tmp_path / "s.zarr", raw, {"anything": lab})
    items = zarr_items(tmp_path / "s.zarr", "anything")
    assert [i.key for i in items] == [1, 3]
    images, masks = materialize(items, progress=False)
    np.testing.assert_array_equal(images[1], raw[3])
    np.testing.assert_array_equal(masks[0], lab[1])


def test_zarr_items_series_of_3d_skips_unannotated(tmp_path):
    raw = (_image((3, 5, 32, 40)) * 4000).astype(np.uint16)
    lab = np.zeros((3, 5, 32, 40), np.uint16)
    lab[0, 2], lab[2, 4] = _mask(label=1), _mask(label=6)  # one annotated plane is enough
    _write_zarr(tmp_path / "s.zarr", raw, {"seg": lab})
    items = zarr_items(tmp_path / "s.zarr", "seg")
    assert [i.key for i in items] == [0, 2]
    images, masks = materialize(items, progress=False)
    assert images[1].shape == masks[1].shape == (5, 32, 40)
    np.testing.assert_array_equal(images[1], raw[2])
    np.testing.assert_array_equal(masks[1], lab[2])


def test_zarr_items_single_images_need_leading_axis(tmp_path):
    _write_zarr(tmp_path / "one2d.zarr", _image()[None], {"seg": _mask()[None]})
    (item,) = zarr_items(tmp_path / "one2d.zarr", "seg")
    assert item.load()[0].shape == (32, 40)
    _write_zarr(tmp_path / "one3d.zarr", _image((1, 4, 32, 40)), {"seg": np.stack([_mask()] * 4)[None]})
    (item,) = zarr_items(tmp_path / "one3d.zarr", "seg")
    assert item.load()[0].shape == (4, 32, 40)

    _write_zarr(tmp_path / "bare.zarr", _image(), {"seg": _mask()})
    with pytest.raises(DataError, match=r"expected 3 dims \(N, Y, X\).*4 dims \(N, Z, Y, X\)"):
        zarr_items(tmp_path / "bare.zarr", "seg")


def test_tiff_items_3d_and_mixed(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir(), masks.mkdir()
    volume = (_image((5, 32, 40)) * 255).astype(np.uint8)
    tifffile.imwrite(raw / "t000.tif", volume)
    tifffile.imwrite(masks / "m000.tif", _mask((5, 32, 40)))
    tifffile.imwrite(raw / "t001.tif", _image())
    tifffile.imwrite(masks / "m001.tif", _mask())
    images, labels = materialize(tiff_items(raw, masks), progress=False)
    assert [i.shape for i in images] == [(5, 32, 40), (32, 40)]
    np.testing.assert_array_equal(images[0], volume)


def test_train_refuses_3d_items(tmp_path):
    items = [
        TrainItem("flat", 0, _image, _mask),
        TrainItem("vol", 1, lambda: _image((4, 32, 40)), lambda: _mask((4, 32, 40))),
    ]
    with pytest.raises(DataError, match=r"2D images only.*1 training item\(s\) are 3D.*xy_planes.*vol"):
        train(None, items)  # fails before the model is used


def test_zarr_items_unknown_label_lists_available(tmp_path):
    _write_zarr(tmp_path / "s.zarr", _image((2, 32, 40)), {"seg_a": np.zeros((2, 32, 40), np.uint16) + 1})
    with pytest.raises(DataError, match=r"(?s)labels 'nope'.*seg_a"):
        zarr_items(tmp_path / "s.zarr", "nope")


def test_zarr_items_shape_mismatch_and_empty(tmp_path):
    _write_zarr(tmp_path / "a.zarr", _image((2, 32, 40)), {"seg": np.ones((2, 32, 41), np.uint16)})
    with pytest.raises(DataError, match="have shape"):
        zarr_items(tmp_path / "a.zarr", "seg")
    _write_zarr(tmp_path / "b.zarr", _image((2, 32, 40)), {"seg": np.zeros((2, 32, 40), np.uint16)})
    with pytest.raises(DataError, match="all zero"):
        zarr_items(tmp_path / "b.zarr", "seg")


def test_zarr_items_integer_raw_kept_and_nan_raw_fails(tmp_path):
    raw = (_image((2, 32, 40)) * 1000).astype(np.uint16)
    _write_zarr(tmp_path / "u.zarr", raw, {"seg": np.stack([_mask(), _mask()])})
    image, _ = zarr_items(tmp_path / "u.zarr", "seg")[1].load()
    assert image.dtype == np.uint16
    np.testing.assert_array_equal(image, raw[1])

    bad = _image((1, 32, 40))
    bad[0, 0, 0] = np.nan
    _write_zarr(tmp_path / "n.zarr", bad, {"seg": _mask()[None]})
    (item,) = zarr_items(tmp_path / "n.zarr", "seg")
    with pytest.raises(DataError, match=r"(?s)\[t=0\].*1 NaN/inf"):
        item.load()


# ------------------------------------------------------------------ common


def test_tiff_and_zarr_give_identical_arrays(tmp_path):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    data = _write_tiff_pair(raw, masks, [0, 1, 2])
    _write_zarr(
        tmp_path / "s.zarr",
        np.stack([data[n][0] for n in range(3)]),
        {"seg": np.stack([data[n][1] for n in range(3)])},
    )
    from_tiff = materialize(tiff_items(raw, masks), progress=False)
    from_zarr = materialize(zarr_items(tmp_path / "s.zarr", "seg"), progress=False)
    for a, b in zip(from_tiff[0] + from_tiff[1], from_zarr[0] + from_zarr[1]):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def test_materialize_empty():
    with pytest.raises(DataError, match="No training items"):
        materialize([])


def test_train_item_read_error_is_wrapped():
    def boom():
        raise OSError("disk gone")

    with pytest.raises(DataError, match="Failed to read training item src.*disk gone"):
        TrainItem("src", 0, boom, boom).load()


# ------------------------------------------------------------------ xy_planes


def _assert_same_cells(got, expected):
    """The same segmentation up to the label values (one-to-one between the labels)."""
    assert got.shape == expected.shape
    pairs = np.unique(np.stack([got.ravel(), expected.ravel()]), axis=1)
    assert len(set(pairs[0])) == len(set(pairs[1])) == pairs.shape[1]
    assert ((got == 0) == (expected == 0)).all()


def _volume_item(raw, mask, source="vol", calls=None):
    def load(what, array):
        if calls is not None:
            calls[what] = calls.get(what, 0) + 1
        return array.copy()

    return TrainItem(source, 7, lambda: load("raw", raw), lambda: load("mask", mask))


def test_xy_planes_slices_volumes_and_keeps_2d_items():
    raw = (_image((4, 32, 40)) * 4000).astype(np.uint16)
    mask = np.zeros((4, 32, 40), np.uint16)
    mask[1], mask[3] = _mask(label=2), _mask(label=5)
    flat = TrainItem("flat", 0, _image, _mask)
    planes = xy_planes([flat, _volume_item(raw, mask)], progress=False)

    assert planes[0] is flat
    assert [p.source for p in planes[1:]] == ["vol [z=1]", "vol [z=3]"]
    assert all(p.key == 7 for p in planes[1:])
    images, masks = materialize(planes[1:], progress=False)
    for z, image, m in zip([1, 3], images, masks):
        assert image.dtype == np.uint16
        np.testing.assert_array_equal(image, raw[z])
        _assert_same_cells(m, mask[z])


def test_xy_planes_reads_each_volume_once_when_loaded_in_order():
    calls = {}
    volume = np.stack([_mask(label=z + 1) for z in range(5)])
    items = [_volume_item(_image((5, 32, 40)), volume, f"v{i}", calls) for i in range(3)]
    planes = xy_planes(items, progress=False)
    assert len(planes) == 15
    materialize(planes, progress=False)
    # masks: once while slicing and once while loading; raw images: once per volume
    assert calls == {"mask": 6, "raw": 3}


def test_xy_planes_splits_disconnected_pieces_of_a_cell():
    mask = np.zeros((2, 32, 40), np.uint16)
    mask[1, 2:6, 2:6] = mask[1, 20:25, 20:30] = 4  # one cell cut into two pieces by the plane
    mask[1, 2:6, 6:9] = 9  # a different cell touching the first piece
    [plane] = xy_planes([_volume_item(_image((2, 32, 40)), mask)], progress=False)
    _, m = plane.load()
    assert len(np.unique(m)) - 1 == 3
    assert m[3, 3] != m[22, 22] and m[3, 7] not in (m[3, 3], m[22, 22])
    assert ((m == 0) == (mask[1] == 0)).all()


class _LazyVolume:
    """Stands in for a lazy (dask) zarr volume: counts how often it is read into NumPy."""

    def __init__(self, array, what, calls):
        self.array, self.what, self.calls = array, what, calls

    def __array__(self, dtype=None, copy=None):
        self.calls[self.what] = self.calls.get(self.what, 0) + 1
        return self.array


def _lazy_volume_item(raw, mask, source, calls):
    return TrainItem(source, 0, lambda: _LazyVolume(raw, "raw", calls), lambda: _LazyVolume(mask, "mask", calls))


@pytest.mark.parametrize("cut", ["xy", "ortho"])
def test_lazy_volumes_are_read_once_and_planes_do_not_share_their_memory(cut):
    from cellpose_data import ortho_planes

    calls = {}
    volume = np.stack([_mask(label=z + 1) for z in range(5)])
    items = [_lazy_volume_item(_image((5, 32, 40)), volume, f"v{i}", calls) for i in range(3)]
    planes = xy_planes(items, progress=False) if cut == "xy" else ortho_planes(items, progress=False)
    images, masks = materialize(planes, progress=False)
    # masks: once while slicing and once while loading; raw images: once per volume
    assert calls == {"mask": 6, "raw": 3}
    import cellpose_data

    assert cellpose_data._last_raw._volume is None and cellpose_data._last_mask._volume is None
    raws = [item.load_raw().array for item in items]
    for image, m in zip(images, masks):
        assert not any(np.shares_memory(image, raw) for raw in raws)
        assert not np.shares_memory(m, volume)


def test_xy_planes_raw_mask_shape_mismatch():
    plane = xy_planes([_volume_item(_image((3, 32, 40)), np.stack([_mask()] * 2))], progress=False)[0]
    with pytest.raises(DataError, match=r"vol.*raw image shape \(3, 32, 40\) differs from mask shape \(2, 32, 40\)"):
        plane.load()


def test_xy_planes_on_zarr_series_of_3d(tmp_path):
    raw = (_image((2, 3, 32, 40)) * 255).astype(np.uint8)
    lab = np.zeros((2, 3, 32, 40), np.uint16)
    lab[0, 0], lab[1, 2] = _mask(label=4), _mask(label=8)
    _write_zarr(tmp_path / "s.zarr", raw, {"seg": lab})
    planes = xy_planes(zarr_items(tmp_path / "s.zarr", "seg"), progress=False)
    assert [p.source.rsplit(" ", 1)[-1] for p in planes] == ["[z=0]", "[z=2]"]
    images, masks = materialize(planes, progress=False)
    np.testing.assert_array_equal(images[1], raw[1, 2])
    _assert_same_cells(masks[1], lab[1, 2])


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


cuda = pytest.importorskip("torch").cuda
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


# ------------------------------------------------------------------ ortho_planes


def _coded_volume(shape=(6, 20, 30)):
    """Raw volume whose voxel value encodes its (z, y, x) position; mask covering a box."""
    z, y, x = np.indices(shape)
    raw = (z * 10_000 + y * 100 + x).astype(np.float32)
    mask = np.zeros(shape, np.uint16)
    mask[1:5, 4:16, 5:25] = 9
    return raw, mask


def test_split_disconnected():
    from cellpose_data import split_disconnected

    m = np.zeros((10, 10), np.uint16)
    m[0:2, 0:2] = 5
    m[6:8, 6:8] = 5  # same label, separate piece
    m[2, 2] = 5  # diagonal neighbour of the first piece: 8-connected, stays with it
    m[0:2, 2:4] = 7  # touches label 5, but is a different cell
    out = split_disconnected(m)
    assert len(np.unique(out)) - 1 == 3
    assert out[0, 0] == out[2, 2] != out[6, 6]
    assert out[0, 2] not in (out[0, 0], out[6, 6])
    assert (out > 0).sum() == (m > 0).sum()


def test_ortho_planes_geometry_without_resize():
    from cellpose_data import ortho_planes

    raw, mask = _coded_volume()
    planes = ortho_planes([_volume_item(raw, mask)], planes_per_orientation=None, progress=False)
    by_name = {p.source.split("[")[1].rstrip("]"): p for p in planes}
    # annotated planes only: z 1..4, x 5..24, y 4..15
    assert sorted(by_name) == sorted(
        [f"YX z={i}" for i in range(1, 5)] + [f"ZY x={i}" for i in range(5, 25)] + [f"ZX y={i}" for i in range(4, 16)]
    )
    np.testing.assert_array_equal(by_name["YX z=2"].load()[0], raw[2])
    np.testing.assert_array_equal(by_name["ZY x=7"].load()[0], raw[:, :, 7])  # rows Z, cols Y
    np.testing.assert_array_equal(by_name["ZX y=10"].load()[0], raw[:, 10, :])  # rows Z, cols X
    image, m = by_name["ZX y=10"].load()
    assert image.shape == m.shape == (6, 30) and set(np.unique(m)) == {0, 1}


def test_ortho_planes_anisotropy_upsamples_z_only():
    from cellpose_data import ortho_planes

    raw, mask = _coded_volume()
    planes = ortho_planes([_volume_item(raw, mask)], anisotropy=2.5, progress=False)
    shapes = {p.source.split("[")[1].split()[0]: p.load()[0].shape for p in planes}
    assert shapes == {"YX": (20, 30), "ZY": (15, 20), "ZX": (15, 30)}
    zx = next(p for p in planes if "[ZX" in p.source)
    image, m = zx.load()
    assert image.dtype == np.float32 and m.shape == image.shape
    # nearest-neighbour mask: rows of the 6 original z-planes repeated, z=1..4 covered
    assert m[:2].max() == 0 and m[3:12].max() > 0 and m[13:].max() == 0


def test_ortho_planes_sampling_and_seed():
    from cellpose_data import ortho_planes

    raw, mask = _coded_volume((6, 40, 50))
    mask[:] = 0
    mask[:, 2:38, 2:48] = 3
    item = _volume_item(raw, mask)
    planes = ortho_planes([item], planes_per_orientation=3, progress=False)
    assert [p.source.split("[")[1].split()[0] for p in planes] == ["YX"] * 3 + ["ZY"] * 3 + ["ZX"] * 3
    shapes = {"YX": (40, 50), "ZY": (6, 40), "ZX": (6, 50)}  # whole planes, not cropped
    for p in planes:
        image, m = p.load()
        assert image.shape == m.shape == shapes[p.source.split("[")[1].split()[0]] and m.any()
    again = ortho_planes([item], planes_per_orientation=3, progress=False)
    assert [p.source for p in again] == [p.source for p in planes]
    for a, b in zip(again, planes):
        np.testing.assert_array_equal(a.load()[0], b.load()[0])


def test_ortho_planes_keeps_2d_items():
    from cellpose_data import ortho_planes

    raw, mask = _coded_volume((4, 64, 64))
    mask[:] = 0
    mask[1, 0:3, 0:3] = 1  # one tiny cell: one annotated YX plane
    flat = TrainItem("flat", 0, _image, _mask)
    planes = ortho_planes([flat, _volume_item(raw, mask)], orientations=("YX",), progress=False)
    assert planes[0] is flat
    assert [p.source for p in planes[1:]] == ["vol [YX z=1]"]


def test_ortho_planes_raw_mask_shape_mismatch():
    from cellpose_data import ortho_planes

    raw, mask = _coded_volume()
    plane = ortho_planes([_volume_item(raw[:5], mask)], progress=False)[0]
    with pytest.raises(DataError, match=r"raw image shape \(5, 20, 30\) differs from mask shape \(6, 20, 30\)"):
        plane.load()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"anisotropy": 0.5}, "anisotropy must be >= 1.0"),
        ({"orientations": ("XY",)}, "orientations must be"),
        ({"orientations": ()}, "orientations must be"),
        ({"planes_per_orientation": 0}, "planes_per_orientation must be"),
    ],
)
def test_ortho_planes_checks_parameters(kwargs, message):
    from cellpose_data import ortho_planes

    with pytest.raises(ValueError, match=message):
        ortho_planes([], **kwargs)
