import numpy as np
import SimpleITK as sitk

from src.data.annotations import geometry_mismatch, join_instances, load_info, mask_instances


def test_load_info_drops_background(tmp_path):
    p = tmp_path / "info.csv"
    p.write_text("public_id,label_id,label_code\nA,0,0\nA,1,-1\nA,2,3\nB,0,0\nB,1,1\n")
    assert load_info(p) == {"A": {1: -1, 2: 3}, "B": {1: 1}}


def test_mask_instances_bbox_and_centroid():
    m = np.zeros((10, 20, 30), np.uint8)
    m[2:4, 5:8, 10:20] = 1
    m[7, 1, 1] = 3  # id 2 absent on purpose
    insts = {d["label_id"]: d for d in mask_instances(m)}
    assert set(insts) == {1, 3}
    assert insts[1]["bbox_zyx"] == (2, 4, 5, 8, 10, 20)
    assert insts[1]["voxels"] == 2 * 3 * 10
    np.testing.assert_allclose(insts[1]["centroid_zyx"], (2.5, 6.0, 14.5))
    assert insts[3]["bbox_zyx"] == (7, 8, 1, 2, 1, 2)


def test_join_flags_mismatches_and_keeps_ignore():
    insts = [{"label_id": 1}, {"label_id": 3}]
    rows, problems = join_instances("A", insts, {1: -1, 2: 4})
    assert [r["label_code"] for r in rows] == [-1, None]
    assert problems == ["csv ids not in mask: [2]", "mask ids not in csv: [3]"]


def test_array_index_maps_to_physical_point():
    # zyx numpy index <-> xyz sitk index, with RibFrac-like flipped direction
    img = sitk.GetImageFromArray(np.zeros((4, 5, 6), np.int16))
    img.SetSpacing((0.8, 0.8, 1.25))
    img.SetOrigin((204.0, 211.5, -432.0))
    img.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    z, y, x = 3, 2, 1
    assert np.allclose(img.TransformIndexToPhysicalPoint((x, y, z)), (204 - 0.8, 211.5 - 1.6, -432 + 3.75))
    lbl = sitk.Image(img); lbl.SetOrigin((0, 0, 0))
    assert geometry_mismatch(img, img) == [] and geometry_mismatch(img, lbl)
