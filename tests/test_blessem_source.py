"""Synthetic checks for source geometry, label holes and radiometric fitting."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from ultralytics.data.utils import polygon2mask

from src.research.prepare_blessem import assign_blocks, convert, polygon_fidelity, polygon_segments, scale_rgb
from src.research.fetch_blessem import verify_file


@pytest.mark.parametrize("case", ["ring", "multiple_holes", "irregular", "empty"])
def test_water_holes_survive_actual_yolo_polygon_rasterization(case):
    mask = np.zeros((64, 64), np.uint8)
    if case != "empty":
        mask[3:61, 3:61] = 1
        mask[20:38, 20:38] = 0
    if case == "multiple_holes":
        mask[8:15, 40:49] = 0
        mask[44:52, 15:26] = 0
    if case == "irregular":
        mask[3:28, 3:15] = 0
        mask[40:61, 40:61] = 0
    result = np.zeros_like(mask)
    segments = polygon_segments(mask)
    for segment in segments:
        # Check serialized normalized coordinates, not just in-memory contours.
        normalized = np.array([float(f"{v / 64:.9f}") for v in segment.flatten()]) * 64
        result |= polygon2mask(mask.shape, [normalized], color=1, downsample_ratio=1)
    assert np.array_equal(result, mask)
    assert polygon_fidelity(mask, segments) == 1


def test_source_split_has_whole_blocks_and_a_spatial_gap():
    rows = [{"row": y, "col": x, "water_pixels": 100 if y % 2 else 0} for y in range(16) for x in range(16)]
    assign_blocks(rows, block_tiles=4, buffer_tiles=1, seed=42)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    assert train and val and any(r["split"] == "buffer_excluded" for r in rows)
    assert not {r["block_id"] for r in train} & {r["block_id"] for r in val}
    assert all(max(abs(a["row"] - b["row"]), abs(a["col"] - b["col"])) > 1 for a in train for b in val)


def test_uint16_radiometry_uses_frozen_training_limits():
    image = np.array([[[100, 200, 300], [600, 700, 800], [1000, 1100, 1200]]], np.uint16)
    limits = [[100, 200, 300], [600, 700, 800]]
    output = scale_rgb(image, limits)
    assert output.dtype == np.uint8
    assert (output[0, 0] == 0).all() and (output[0, 1:] == 255).all()
    with pytest.raises(ValueError, match="degenerate"):
        scale_rgb(image, [[10, 10, 10], [10, 10, 10]])


def test_download_checks_size_and_publisher_checksum_before_promotion(tmp_path):
    import hashlib
    path = tmp_path / "file.downloading"
    path.write_bytes(b"synthetic fixture")
    expected = {"bytes": len(b"synthetic fixture"), "publisher_md5": hashlib.md5(b"synthetic fixture").hexdigest()}
    result = verify_file(path, expected)
    assert result["publisher_md5_verified"]
    assert result["sha256"] == hashlib.sha256(b"synthetic fixture").hexdigest()
    with pytest.raises(ValueError, match="Incomplete"):
        verify_file(path, {**expected, "bytes": expected["bytes"] + 1})
    with pytest.raises(ValueError, match="checksum"):
        verify_file(path, {**expected, "publisher_md5": "0" * 32})


def test_full_small_geotiff_conversion_has_no_validation_fitted_scaling(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    rng = np.random.default_rng(5)
    size = 512
    rgb = rng.integers(200, 3500, (3, size, size), dtype=np.uint16)
    mask = np.zeros((size, size), np.int16)
    for y in range(0, size, 64):
        for x in range(0, size, 64):
            mask[y + 8:y + 58, x + 8:x + 58] = 1
            mask[y + 20:y + 32, x + 20:x + 32] = 0
    profile = dict(driver="GTiff", width=size, height=size, crs="EPSG:25832", transform=from_origin(341000, 5630000, .15, .15))
    rgb_path, mask_path = tmp_path / "rgb.tif", tmp_path / "mask.tif"
    with rasterio.open(rgb_path, "w", **profile, count=3, dtype="uint16", photometric="RGB") as ds:
        ds.write(rgb)
    with rasterio.open(mask_path, "w", **profile, count=1, dtype="int16") as ds:
        ds.write(mask, 1)
    result = convert(rgb_path, mask_path, tmp_path / "converted", tile_size=64, block_tiles=2, buffer_tiles=1)
    import csv
    with (tmp_path / "converted/tiles.csv").open() as stream:
        tiles = list(csv.DictReader(stream))
    samples = []
    for tile in tiles:
        if tile["split"] == "train":
            y, x = int(tile["row"]) * 64, int(tile["col"]) * 64
            samples.append(rgb[:, y:y+64:16, x:x+64:16].transpose(1, 2, 0).reshape(-1, 3))
    expected = np.percentile(np.concatenate(samples), [2, 98], axis=0)
    assert np.array_equal(result["radiometry"]["percentile_limits"], expected)
    assert result["minimum_polygon_iou"] == 1
    assert result["split_counts"]["train"] > 0 and result["split_counts"]["val"] > 0
    assert all(result["positive_tiles"][s] > 0 for s in ("train", "val"))
