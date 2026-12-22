"""Download verified public surveillance datasets (VIRAT Release 2.0 & MEVA) with resume support.

Official Verified Sources:
- VIRAT Video Dataset Release 2.0:
  Portal: https://viratdata.org/
  Public Repository: https://data.kitware.com/#collection/56f56db28d777f753209ba9f
- MEVA (Multiview Extended Video with Activities):
  Portal: https://mevadata.org/
  AWS Open Data Registry: https://registry.opendata.aws/mevadata/
  Public S3 Bucket: https://mevadata-public-01.s3.us-east-1.amazonaws.com/
  Public KPF Annotations: https://gitlab.kitware.com/meva/meva-data-repo

Usage:
    python scripts/download_datasets.py --dataset demo --max-videos 3
    python scripts/download_datasets.py --dataset all --subset full --max-videos 25
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw"
DEMO_DIR = ROOT_DIR / "datasets" / "demo"
MANIFESTS_DIR = ROOT_DIR / "datasets" / "manifests"

VIRAT_VIDEOS_FOLDER_ID = "56f581ce8d777f753209ca43"
VIRAT_ANNS_FOLDER_ID = "56f57e748d777f753209bed8"
KITWARE_GIRDER_API = "https://data.kitware.com/api/v1"

MEVA_S3_BASE = "https://mevadata-public-01.s3.us-east-1.amazonaws.com"
MEVA_GITLAB_API = "https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo"
MEVA_GITLAB_RAW = "https://gitlab.kitware.com/meva/meva-data-repo/-/raw/master"


def check_disk_space(min_gb: float = 5.0) -> float:
    free_gb = shutil.disk_usage(ROOT_DIR).free / (1024**3)
    if free_gb < min_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB free (< {min_gb:.1f} GB).")
    return free_gb


def verify_url(url: str, timeout: int = 15) -> tuple[bool, int]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        if r.status_code in (200, 206):
            return True, int(r.headers.get("content-length") or 0)
        # Fallback to ranged GET if HEAD disabled
        r2 = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=timeout)
        r2.close()
        return r2.status_code in (200, 206), 0
    except Exception:
        return False, 0


def download_resumable(url: str, dest: Path, desc: str = "", max_retries: int = 4) -> Path:
    """Download a file with HTTP Range resume support, transient retry, and atomic rename."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    for attempt in range(max_retries):
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
                if resp.status_code == 416 and existing_bytes > 0:
                    part_path.rename(dest)
                    return dest
                resp.raise_for_status()

                is_resume = resp.status_code == 206 and existing_bytes > 0
                total_bytes = int(resp.headers.get("content-length") or 0) + (
                    existing_bytes if is_resume else 0
                )
                mode = "ab" if is_resume else "wb"
                initial = existing_bytes if is_resume else 0

                with open(part_path, mode) as f, tqdm(
                    total=total_bytes or None,
                    initial=initial,
                    unit="B",
                    unit_scale=True,
                    desc=desc or dest.name,
                    leave=False,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            part_path.rename(dest)
            return dest
        except Exception as exc:
            if attempt >= max_retries - 1:
                raise
            print(f"[Download] Transient error ({exc}); retrying {dest.name} ({attempt + 1}/{max_retries})...")
            time.sleep(2.0)

    return dest


def download_virat_subset(
    max_videos: int = 10,
    min_size_mb: float = 1.0,
    max_size_mb: float = 180.0,
) -> list[dict[str, Any]]:
    """Download matched VIRAT Release 2.0 ground videos + human annotations across scenes."""
    out_dir = RAW_DIR / "VIRAT"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[VIRAT] Querying official Kitware Girder catalog...")
    vids = requests.get(f"{KITWARE_GIRDER_API}/item?folderId={VIRAT_VIDEOS_FOLDER_ID}&limit=250", timeout=25).json()
    anns = requests.get(f"{KITWARE_GIRDER_API}/item?folderId={VIRAT_ANNS_FOLDER_ID}&limit=700", timeout=25).json()
    ann_by_name = {a["name"]: a for a in anns}

    # Select diverse scenes (group by VIRAT_S_XXYY scene prefix)
    candidates: list[dict[str, Any]] = []
    for v in vids:
        size_mb = float(v.get("size", 0)) / 1e6
        if not (min_size_mb <= size_mb <= max_size_mb):
            continue
        stem = v["name"].rsplit(".", 1)[0]
        obj_a = ann_by_name.get(f"{stem}.viratdata.objects.txt")
        evt_a = ann_by_name.get(f"{stem}.viratdata.events.txt")
        map_a = ann_by_name.get(f"{stem}.viratdata.mapping.txt")
        if obj_a is None:
            continue
        scene_id = "_".join(stem.split("_")[:3])  # e.g. VIRAT_S_010003 -> scene 0100xx
        candidates.append(
            {
                "stem": stem,
                "scene_group": scene_id[:12],
                "size_mb": round(size_mb, 2),
                "video_url": f"{KITWARE_GIRDER_API}/item/{v['_id']}/download",
                "objects_url": f"{KITWARE_GIRDER_API}/item/{obj_a['_id']}/download",
                "events_url": f"{KITWARE_GIRDER_API}/item/{evt_a['_id']}/download" if evt_a else None,
                "mapping_url": f"{KITWARE_GIRDER_API}/item/{map_a['_id']}/download" if map_a else None,
            }
        )

    # Sort across distinct scenes, preferring smaller/medium clips first for fast reliable download
    candidates.sort(key=lambda c: (c["size_mb"], c["scene_group"]))
    selected: list[dict[str, Any]] = []
    seen_scenes: dict[str, int] = {}
    for c in candidates:
        sc = c["scene_group"]
        if seen_scenes.get(sc, 0) >= 8 and len(candidates) > max_videos * 2:
            continue
        selected.append(c)
        seen_scenes[sc] = seen_scenes.get(sc, 0) + 1
        if len(selected) >= max_videos:
            break

    downloaded: list[dict[str, Any]] = []
    for item in selected:
        stem = item["stem"]
        ok, _ = verify_url(item["video_url"])
        if not ok:
            print(f"[VIRAT] Skipping unavailable URL for {stem}")
            continue

        vid_dest = out_dir / f"{stem}.mp4"
        obj_dest = out_dir / f"{stem}.viratdata.objects.txt"
        print(f"[VIRAT] Downloading {stem}.mp4 ({item['size_mb']} MB) + annotations...")
        download_resumable(item["video_url"], vid_dest, desc=f"VIRAT {stem}")
        download_resumable(item["objects_url"], obj_dest, desc=f"{stem}.objects")
        if item["events_url"]:
            download_resumable(item["events_url"], out_dir / f"{stem}.viratdata.events.txt", desc=f"{stem}.events")
        if item["mapping_url"]:
            download_resumable(item["mapping_url"], out_dir / f"{stem}.viratdata.mapping.txt", desc=f"{stem}.mapping")

        downloaded.append(
            {
                "dataset": "VIRAT",
                "clip_id": stem,
                "scene_id": item["scene_group"],
                "video_path": str(vid_dest.relative_to(ROOT_DIR).as_posix()),
                "objects_path": str(obj_dest.relative_to(ROOT_DIR).as_posix()),
                "source_url": item["video_url"],
                "license": "VIRAT Video Dataset Protection Agreement (Public Research Release 2.0)",
            }
        )
    return downloaded


def download_meva_examples(max_clips: int = 4) -> list[dict[str, Any]]:
    """Download lightweight MEVA public vehicle-interaction demo MP4s into datasets/demo."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    example_keys = [
        "examples/videos/ex013-enter-vehicle.mp4",
        "examples/videos/ex004-close-vehicle-door.mp4",
        "examples/videos/ex001-close-trunk.mp4",
        "examples/videos/ex014-enter-vehicle.mp4",
    ][:max_clips]
    results: list[dict[str, Any]] = []
    for key in example_keys:
        url = f"{MEVA_S3_BASE}/{key}"
        ok, _ = verify_url(url)
        if not ok:
            continue
        dest = DEMO_DIR / Path(key).name
        print(f"[MEVA Demo] Downloading {dest.name}...")
        download_resumable(url, dest, desc=dest.name)
        results.append({"dataset": "MEVA_DEMO", "clip_id": dest.stem, "video_path": str(dest.relative_to(ROOT_DIR).as_posix()), "source_url": url})
    return results


def download_meva_subset(max_videos: int = 6, max_size_mb: float = 300.0) -> list[dict[str, Any]]:
    """Download matched MEVA drops-123-r13 AVI clips + verified KPF annotations (S3 examples + GitLab)."""
    out_dir = RAW_DIR / "MEVA"
    out_dir.mkdir(parents=True, exist_ok=True)

    # First collect richly annotated clips listed directly in S3 examples/annotations/
    import xml.etree.ElementTree as ET
    candidate_entries: list[tuple[int, str, str, str, str, str]] = []
    try:
        s3_ex = requests.get(
            f"{MEVA_S3_BASE}/?list-type=2&prefix=examples/annotations/&max-keys=300",
            timeout=20,
        )
        if s3_ex.status_code == 200:
            root = ET.fromstring(s3_ex.text)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            for c in root.findall(".//s3:Contents", ns):
                key = c.find("s3:Key", ns).text
                sz = int(c.find("s3:Size", ns).text)
                if not key.endswith(".geom.yml") or sz < 50_000:
                    continue
                parts = key.split("/")
                date_dir, hour_dir, fname = parts[-3], parts[-2], parts[-1]
                stem = fname[: -len(".geom.yml")]
                base_url = f"{MEVA_S3_BASE}/examples/annotations/{date_dir}/{hour_dir}/{stem}"
                candidate_entries.append(
                    (
                        sz,
                        stem,
                        f"drops-123-r13/{date_dir}/{hour_dir}/{stem}.r13.avi",
                        f"{base_url}.geom.yml",
                        f"{base_url}.types.yml",
                        f"{base_url}.activities.yml",
                    )
                )
    except Exception:
        pass

    candidate_entries.sort(key=lambda x: x[0], reverse=True)

    print("[MEVA] Indexing additional public KPF annotations on GitLab...")
    for page in range(1, 5):
        resp = requests.get(
            f"{MEVA_GITLAB_API}/repository/tree?path=annotation/DIVA-phase-2/MEVA/kitware-meva-training&recursive=true&per_page=100&page={page}",
            timeout=25,
        )
        if resp.status_code != 200:
            break
        batch = resp.json()
        if not batch:
            break
        for x in batch:
            if x.get("type") == "blob" and x["path"].endswith(".geom.yml"):
                parts = x["path"].split("/")
                date_dir, hour_dir, fname = parts[-3], parts[-2], parts[-1]
                stem = fname[: -len(".geom.yml")]
                base_ann_dir = "/".join(parts[:-1])
                candidate_entries.append(
                    (
                        0,
                        stem,
                        f"drops-123-r13/{date_dir}/{hour_dir}/{stem}.r13.avi",
                        f"{MEVA_GITLAB_RAW}/{base_ann_dir}/{stem}.geom.yml",
                        f"{MEVA_GITLAB_RAW}/{base_ann_dir}/{stem}.types.yml",
                        f"{MEVA_GITLAB_RAW}/{base_ann_dir}/{stem}.activities.yml",
                    )
                )

    downloaded: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    seen_cameras: set[str] = set()

    for _, stem, s3_key, geom_url, types_url, act_url in candidate_entries:
        if stem in seen_stems:
            continue
        cam_id = stem.split(".")[-1] if "." in stem else stem
        if len(seen_cameras) < max_videos and cam_id in seen_cameras:
            continue

        video_url = f"{MEVA_S3_BASE}/{s3_key}"
        vid_dest = out_dir / f"{stem}.avi"
        geom_dest = out_dir / f"{stem}.geom.yml"
        types_dest = out_dir / f"{stem}.types.yml"
        act_dest = out_dir / f"{stem}.activities.yml"

        if not geom_dest.exists():
            try:
                g_probe = requests.get(geom_url, timeout=15)
                if (
                    g_probe.status_code != 200
                    or len(g_probe.content) < 20_000
                    or "marked empty" in g_probe.text[:250].lower()
                ):
                    continue
                geom_dest.write_bytes(g_probe.content)
            except Exception:
                continue

        ok, size_bytes = verify_url(video_url)
        if not ok:
            continue
        size_mb = size_bytes / 1e6
        if size_mb > max_size_mb or size_mb < 5.0:
            continue

        seen_stems.add(stem)
        seen_cameras.add(cam_id)
        print(f"[MEVA] Downloading {stem}.avi ({size_mb:.1f} MB) + KPF annotations ({geom_dest.stat().st_size // 1024} KB geom)...")
        download_resumable(video_url, vid_dest, desc=f"MEVA {cam_id}")
        if not types_dest.exists() and verify_url(types_url)[0]:
            download_resumable(types_url, types_dest, desc=f"{stem}.types")
        if not act_dest.exists() and verify_url(act_url)[0]:
            download_resumable(act_url, act_dest, desc=f"{stem}.activities")

        downloaded.append(
            {
                "dataset": "MEVA",
                "clip_id": stem,
                "camera_id": cam_id,
                "video_path": str(vid_dest.relative_to(ROOT_DIR).as_posix()),
                "geom_path": str(geom_dest.relative_to(ROOT_DIR).as_posix()),
                "source_url": video_url,
                "annotation_source": geom_url,
                "license": "CC-BY-4.0 (MEVA Public Dataset via AWS Open Data & Kitware)",
            }
        )
        if len(downloaded) >= max_videos:
            break

    return downloaded


def save_sources_manifest(records: list[dict[str, Any]]) -> None:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFESTS_DIR / "sources_manifest.json"
    existing: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("clips", [])
        except Exception:
            existing = []

    by_id = {r["clip_id"]: r for r in existing}
    for r in records:
        by_id[r["clip_id"]] = r

    payload = {
        "official_sources": {
            "VIRAT": {
                "homepage": "https://viratdata.org/",
                "repository": "https://data.kitware.com/#collection/56f56db28d777f753209ba9f",
                "license": "VIRAT Video Dataset Protection Agreement",
            },
            "MEVA": {
                "homepage": "https://mevadata.org/",
                "aws_registry": "https://registry.opendata.aws/mevadata/",
                "s3_bucket": "s3://mevadata-public-01/drops-123-r13",
                "annotations_repo": "https://gitlab.kitware.com/meva/meva-data-repo",
                "license": "CC-BY-4.0",
            },
        },
        "clips": list(by_id.values()),
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Manifest] Saved {len(payload['clips'])} source clip entries to {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download verified VIRAT and MEVA surveillance datasets.")
    parser.add_argument(
        "--dataset",
        choices=["demo", "virat", "meva", "all"],
        default="demo",
        help="Which dataset subset to acquire.",
    )
    parser.add_argument(
        "--subset",
        choices=["demo", "full"],
        default="demo",
        help="Download small demo subset or larger multi-clip subset.",
    )
    parser.add_argument("--max-videos", type=int, default=3, help="Max videos per dataset.")
    args = parser.parse_args()

    free_gb = check_disk_space(min_gb=5.0)
    print(f"[Disk] {free_gb:.2f} GB free.")

    records: list[dict[str, Any]] = []

    if args.dataset in ("demo", "all"):
        records.extend(download_meva_examples(max_clips=min(4, args.max_videos)))

    if args.dataset in ("virat", "all") or (args.dataset == "demo" and args.subset == "demo"):
        v_count = args.max_videos if args.subset == "full" else min(3, args.max_videos)
        v_max_mb = 18.0 if args.subset == "full" else 15.0
        records.extend(download_virat_subset(max_videos=v_count, max_size_mb=v_max_mb))

    if args.dataset in ("meva", "all") or (args.dataset == "demo" and args.subset == "demo"):
        m_count = args.max_videos if args.subset == "full" else min(2, args.max_videos)
        m_max_mb = 300.0 if args.subset == "full" else 160.0
        records.extend(download_meva_subset(max_videos=m_count, max_size_mb=m_max_mb))

    save_sources_manifest(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
