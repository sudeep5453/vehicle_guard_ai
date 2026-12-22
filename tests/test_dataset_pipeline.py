"""Tests for frame extraction, VIRAT/MEVA annotation conversion, and dataset validation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from scripts.convert_annotations import parse_meva_clip, parse_virat_clip
from scripts.extract_frames import extract_clip_frames
from scripts.validate_dataset import validate


def test_extract_frames_deduplicates_identical_frames():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_path = tmp / "sample.mp4"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        img_a = np.full((120, 160, 3), 40, dtype=np.uint8)
        cv2.rectangle(img_a, (20, 20), (80, 90), (200, 100, 50), -1)
        img_b = np.full((120, 160, 3), 40, dtype=np.uint8)
        cv2.rectangle(img_b, (60, 30), (140, 100), (50, 200, 180), -1)

        # Two identical frames followed by one distinct frame
        writer.write(img_a)
        writer.write(img_a)
        writer.write(img_b)
        writer.release()

        recs, corrupt, dup = extract_clip_frames(
            vid_path, out_dir=tmp / "frames", prefix="test", stride=1
        )
        assert corrupt == 0
        assert dup == 1
        assert len(recs) == 2


def test_virat_and_meva_annotation_conversion():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        img_rel = Path("datasets/demo/test_conv_tmp.jpg")
        abs_img = Path.cwd() / img_rel
        abs_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(abs_img), np.zeros((720, 1280, 3), dtype=np.uint8))

        try:
            # Test VIRAT objects.txt & events.txt
            obj_txt = tmp / "clip.viratdata.objects.txt"
            obj_txt.write_text("1 10 5 100 200 80 160 1\n2 10 5 300 300 200 120 2\n", encoding="utf-8")
            evt_txt = tmp / "clip.viratdata.events.txt"
            evt_txt.write_text("1 5 10 0 10 5 100 200 300 200\n", encoding="utf-8")

            frames_meta = [{"frame_idx": 5, "image_path": img_rel.as_posix(), "width": 1280, "height": 720}]
            res_v = parse_virat_clip(tmp, obj_txt, evt_txt, frames_meta)
            assert len(res_v) == 1
            assert res_v[0]["event_label"] == "Vehicle interaction"
            assert res_v[0]["annotation_origin"] == "dataset_original"
            lbl_lines = abs_img.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
            assert len(lbl_lines) == 2
            assert lbl_lines[0].startswith("0 ")
            assert lbl_lines[1].startswith("1 ")

            # Test MEVA KPF types.yml & geom.yml
            types_yml = tmp / "clip.types.yml"
            types_yml.write_text("- { types: { id1: 0, cset3: { Person: 1.0 } } }\n- { types: { id1: 1, cset3: { Vehicle: 1.0 } } }\n", encoding="utf-8")
            geom_yml = tmp / "clip.geom.yml"
            geom_yml.write_text("- { geom: { id1: 0, id0: 0, ts0: 5, ts1: 0.2, g0: 100 200 180 360, src: truth } }\n", encoding="utf-8")
            res_m = parse_meva_clip(tmp, types_yml, geom_yml, None, frames_meta)
            assert len(res_m) == 1
            assert res_m[0]["dataset_source"] == "MEVA"
        finally:
            abs_img.unlink(missing_ok=True)
            abs_img.with_suffix(".txt").unlink(missing_ok=True)


def test_dataset_validation_if_prepared():
    if not Path("datasets/dataset.yaml").exists():
        return
    rep = validate()
    assert rep["valid"] is True
