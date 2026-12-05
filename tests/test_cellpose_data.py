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
    validate,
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
        (_image((3, 32, 40)), _mask(), "must be 2D"),
        (_image(), _mask((32, 41)), "differs from mask shape"),
        (_image(), _mask().astype(np.float32), "integer dtype"),
        (_image(), -_mask().astype(np.int32), "negative labels"),
    ],
)
def test_validate_rejects(image, mask, message):
    with pytest.raises(DataError, match="Invalid training item") as e:
        validate(image, mask, "test-item")
    assert message in str(e.value) and "test-item" in str(e.value)


def test_validate_reports_all_problems():
    with pytest.raises(DataError) as e:
        validate(np.zeros((2, 3, 4), bool), np.zeros((5, 5), np.float32))
    text = str(e.value)
    assert "must be 2D" in text and "floating point dtype" in text and "integer dtype" in text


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
    dims = ["y", "x"] if raw.ndim == 2 else ["t", "y", "x"]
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


def test_zarr_items_single_2d_plane(tmp_path):
    _write_zarr(tmp_path / "s.zarr", _image(), {"seg": _mask()})
    (item,) = zarr_items(tmp_path / "s.zarr", "seg")
    image, mask = item.load()
    assert image.shape == mask.shape == (32, 40)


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
