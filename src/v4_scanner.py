#!/usr/bin/env python3
"""
Clipfastt v2.0 — Stage 1: Adaptive Gameplay Visual Scanner (v4)

Runs on CPU (Google Colab or local machine) with zero API keys.
Scans every video recursively at fixed intervals (0.50s default), detects
adaptive visual-change peaks (MAD + percentile), captures +/-0.25s brackets
around peaks, renders timestamped 4x5 contact sheets, and writes crash-proof
atomic telemetry JSON + manifest CSV without modifying original videos.

CLI Example:
    python src/v4_scanner.py --source ./raw_videos --output ./output/MyCampaign
"""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

VERSION = "adaptive_v4"
DEFAULT_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

# Contact sheet layout constants (shared with v4max sheet_crop mode)
TILE_W, TILE_H = 300, 240
IMAGE_H = 205
COLS, ROWS = 4, 5
PAGE_SIZE = COLS * ROWS
JPEG_QUALITY = 88


def load_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return default


def atomic_json(path: Path, data) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def video_id_for(rel_path: str) -> str:
    return hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:20]


def file_signature(path: Path) -> dict:
    s = path.stat()
    return {
        "file_size_bytes": s.st_size,
        "source_mtime_ns": s.st_mtime_ns,
    }


def small_gray(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def change_score(previous: np.ndarray, current: np.ndarray) -> float:
    pixel_diff = float(cv2.absdiff(previous, current).mean())
    h1 = cv2.calcHist([previous], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([current], [0], None, [32], [0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    hist_dist = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    return 0.65 * pixel_diff + 35.0 * hist_dist


def read_frame_at(cap: cv2.VideoCapture, frame_index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    return frame if ok and frame is not None else None


def scan_video(
    cap: cv2.VideoCapture,
    fps: float,
    frame_count: int,
    duration: float,
    scan_interval: float = 0.50,
    absolute_threshold: float = 8.0,
    mad_multiplier: float = 2.5,
    max_events_per_video: int = 30,
    min_event_separation: float = 0.75,
):
    times = list(np.arange(0.0, duration + 1e-9, scan_interval))
    if not times or duration - times[-1] > 0.001:
        times.append(duration)

    indices = sorted(
        set(max(0, min(frame_count - 1, int(round(t * fps)))) for t in times)
    )

    scan_records = []
    previous_gray = None

    for idx in indices:
        frame = read_frame_at(cap, idx)
        if frame is None:
            continue

        gray = small_gray(frame)
        actual_t = idx / fps
        score = change_score(previous_gray, gray) if previous_gray is not None else None

        scan_records.append(
            {
                "frame_index": idx,
                "timestamp_seconds": round(actual_t, 4),
                "change_score": round(score, 4) if score is not None else None,
            }
        )
        previous_gray = gray

    scores = [r["change_score"] for r in scan_records if r["change_score"] is not None]
    if len(scores) < 3:
        return (
            scan_records,
            [],
            {"scan_points": len(scan_records), "threshold": None, "median_score": None},
        )

    median = float(np.median(scores))
    mad = float(np.median(np.abs(np.array(scores) - median)))
    percentile = float(np.percentile(scores, 75))
    threshold = max(absolute_threshold, median + mad_multiplier * mad, percentile)

    candidates = []
    for i in range(1, len(scan_records) - 1):
        score = scan_records[i]["change_score"]
        left = scan_records[i - 1]["change_score"]
        right = scan_records[i + 1]["change_score"]
        if (
            score is not None
            and left is not None
            and right is not None
            and score >= threshold
            and score >= left
            and score >= right
        ):
            candidates.append(
                {
                    "timestamp_seconds": scan_records[i]["timestamp_seconds"],
                    "frame_index": scan_records[i]["frame_index"],
                    "change_score": score,
                }
            )

    candidates.sort(key=lambda x: x["change_score"], reverse=True)
    selected = []
    for candidate in candidates:
        t = candidate["timestamp_seconds"]
        if all(
            abs(t - chosen["timestamp_seconds"]) >= min_event_separation
            for chosen in selected
        ):
            selected.append(candidate)
        if len(selected) >= max_events_per_video:
            break

    selected.sort(key=lambda x: x["timestamp_seconds"])
    stats = {
        "scan_points": len(scan_records),
        "candidate_peaks": len(candidates),
        "threshold": round(threshold, 4),
        "median_score": round(median, 4),
        "mad": round(mad, 4),
        "percentile_75": round(percentile, 4),
    }
    return scan_records, selected, stats


def build_samples(
    fps: float,
    frame_count: int,
    duration: float,
    scan_records: list,
    events: list,
    event_offsets=(-0.25, 0.0, 0.25),
):
    samples = {}

    def add(t: float, reason: str, score=None):
        t = max(0.0, min(float(t), duration))
        idx = max(0, min(frame_count - 1, int(round(t * fps))))
        actual_t = idx / fps

        if idx not in samples:
            samples[idx] = {
                "frame_index": idx,
                "timestamp_seconds": round(actual_t, 4),
                "reasons": [],
                "visual_change_score": None,
            }

        if reason not in samples[idx]["reasons"]:
            samples[idx]["reasons"].append(reason)

        if score is not None:
            old = samples[idx]["visual_change_score"]
            samples[idx]["visual_change_score"] = round(
                max(float(score), old or 0.0), 4
            )

    for r in scan_records:
        add(r["timestamp_seconds"], "regular_scan", r["change_score"])

    for event in events:
        for offset in event_offsets:
            if offset < 0:
                reason = "before_visual_change"
            elif offset > 0:
                reason = "visual_change_peak"
            else:
                reason = "visual_change"
            add(event["timestamp_seconds"] + offset, reason, event["change_score"])

    result = sorted(samples.values(), key=lambda x: x["frame_index"])
    for i, s in enumerate(result, 1):
        s["sample_id"] = i
    return result


def create_sheets(cap: cv2.VideoCapture, samples: list, vid: str, sheets_dir: Path):
    for old in sheets_dir.glob(f"{vid}_page_*.jpg"):
        try:
            old.unlink()
        except OSError:
            pass

    tiles = []
    failed_frames = []

    for sample in samples:
        frame = read_frame_at(cap, sample["frame_index"])
        if frame is None:
            sample["frame_read_ok"] = False
            failed_frames.append(sample["frame_index"])
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im = ImageOps.contain(Image.fromarray(rgb), (TILE_W - 12, IMAGE_H - 8))

        tile = Image.new("RGB", (TILE_W, TILE_H), (18, 18, 18))
        tile.paste(
            im,
            ((TILE_W - im.width) // 2, 3 + (IMAGE_H - im.height) // 2),
        )

        draw = ImageDraw.Draw(tile)
        t = sample["timestamp_seconds"]
        timestamp = f"{int(t // 60):02d}:{t % 60:05.2f}"
        draw.rectangle((0, IMAGE_H, TILE_W, TILE_H), fill=(32, 32, 32))
        draw.text(
            (6, IMAGE_H + 3),
            f"#{sample['sample_id']:04d}  {timestamp}  F{sample['frame_index']}",
            fill=(255, 255, 255),
        )
        reason = "+".join(sample["reasons"])
        draw.text((6, IMAGE_H + 20), reason[:43], fill=(190, 220, 255))

        sample["frame_read_ok"] = True
        tiles.append((sample, tile))

    sheet_paths = []
    for start in range(0, len(tiles), PAGE_SIZE):
        page = Image.new("RGB", (COLS * TILE_W, ROWS * TILE_H), (10, 10, 10))
        for j, (_, tile) in enumerate(tiles[start : start + PAGE_SIZE]):
            page.paste(tile, ((j % COLS) * TILE_W, (j // COLS) * TILE_H))

        page_no = start // PAGE_SIZE + 1
        out_path = sheets_dir / f"{vid}_page_{page_no:04d}.jpg"
        page.save(out_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
        sheet_paths.append(str(out_path))

    return sheet_paths, failed_frames


def write_manifest_csv(csv_path: Path, state: dict) -> None:
    fields = [
        "relative_path", "status", "duration_seconds", "fps",
        "width", "height", "frame_count", "file_size_bytes",
        "scan_interval_seconds", "scan_points",
        "change_events", "unique_samples", "sheet_count",
        "contact_sheets", "source_path", "error",
    ]
    tmp = Path(str(csv_path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rel, r in sorted(state["videos"].items()):
            writer.writerow(
                {
                    "relative_path": rel,
                    "status": r.get("status", ""),
                    "duration_seconds": r.get("duration_seconds", ""),
                    "fps": r.get("fps", ""),
                    "width": r.get("width", ""),
                    "height": r.get("height", ""),
                    "frame_count": r.get("frame_count", ""),
                    "file_size_bytes": r.get("file_size_bytes", ""),
                    "scan_interval_seconds": r.get("scan_interval_seconds", ""),
                    "scan_points": r.get("scan_points", ""),
                    "change_events": r.get("change_events_detected", ""),
                    "unique_samples": r.get("total_unique_samples", ""),
                    "sheet_count": len(r.get("contact_sheet_paths", [])),
                    "contact_sheets": " ; ".join(r.get("contact_sheet_paths", [])),
                    "source_path": r.get("source_path", ""),
                    "error": r.get("error", ""),
                }
            )
    os.replace(tmp, csv_path)


def run_v4_scanner(
    source_folder: str,
    output_folder: str = None,
    scan_interval: float = 0.50,
    max_events_per_video: int = 30,
    min_event_separation: float = 0.75,
    absolute_threshold: float = 8.0,
    mad_multiplier: float = 2.5,
) -> dict:
    source = Path(source_folder).resolve()
    if not source.exists():
        raise FileNotFoundError(f"Campaign source folder not found: {source}")

    slug = source.name.strip().replace(" ", "_") or "campaign"
    out = Path(output_folder).resolve() if output_folder else source.parent / f"{slug}_Output"

    sheets_dir = out / f"{slug}_contact_sheets_adaptive_v4"
    state_path = out / f"{slug}_telemetry_v4.json"
    csv_path = out / f"{slug}_manifest_v4.csv"
    error_path = out / f"{slug}_errors_v4.json"

    out.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    state = load_json(state_path, {"videos": {}})
    if not isinstance(state, dict) or not isinstance(state.get("videos"), dict):
        state = {"videos": {}}

    state["version"] = VERSION
    state["campaign_name"] = source.name
    state["source_root"] = str(source)
    state["settings"] = {
        "scan_interval_seconds": scan_interval,
        "event_offsets_seconds": [-0.25, 0.0, 0.25],
        "max_events_per_video": max_events_per_video,
        "min_event_separation_seconds": min_event_separation,
        "absolute_threshold": absolute_threshold,
        "mad_multiplier": mad_multiplier,
        "sheet_page_size": PAGE_SIZE,
    }

    errors = load_json(error_path, [])
    if not isinstance(errors, list):
        errors = []

    videos = sorted(
        (
            p
            for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in DEFAULT_EXTENSIONS
        ),
        key=lambda p: str(p).lower(),
    )

    print("=" * 72)
    print(f"CLIPFASTT v2.0 — STAGE 1 (v4 CPU SCANNER) | {source.name}")
    print(f"Videos found: {len(videos)} | Interval: {scan_interval}s | Output: {out}")
    print("=" * 72)

    started = time.time()
    newly_completed = 0
    skipped = 0
    failed_now = 0

    for n, path in enumerate(videos, 1):
        rel = path.relative_to(source).as_posix()
        vid = video_id_for(rel)

        try:
            sig = file_signature(path)
            old = state["videos"].get(rel, {})
            old_sheets = old.get("contact_sheet_paths", [])

            reusable = (
                old.get("status") == "complete"
                and old.get("version") == VERSION
                and old.get("file_size_bytes") == sig["file_size_bytes"]
                and old.get("source_mtime_ns") == sig["source_mtime_ns"]
                and old_sheets
                and all(Path(p).is_file() for p in old_sheets)
            )
            if reusable:
                skipped += 1
                print(f"[{n}/{len(videos)}] SKIP: {rel}")
                continue

            print(f"[{n}/{len(videos)}] SCANNING: {rel}")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError("Could not open video stream")

            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
                cap.release()
                raise RuntimeError(
                    f"Invalid metadata: fps={fps}, frame_count={frame_count}"
                )

            duration = (frame_count - 1) / fps
            scan_records, events, scan_stats = scan_video(
                cap,
                fps,
                frame_count,
                duration,
                scan_interval=scan_interval,
                absolute_threshold=absolute_threshold,
                mad_multiplier=mad_multiplier,
                max_events_per_video=max_events_per_video,
                min_event_separation=min_event_separation,
            )
            samples = build_samples(fps, frame_count, duration, scan_records, events)
            sheet_paths, failed_frames = create_sheets(cap, samples, vid, sheets_dir)
            cap.release()

            if not sheet_paths:
                raise RuntimeError("No contact sheets were generated")

            state["videos"][rel] = {
                "status": "complete",
                "version": VERSION,
                "relative_path": rel,
                "source_path": str(path),
                "video_id": vid,
                **sig,
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "fps": round(fps, 5),
                "frame_count": frame_count,
                "duration_seconds": round(duration, 4),
                "duration_mm_ss": f"{int(duration // 60):02d}:{duration % 60:05.2f}",
                "scan_interval_seconds": scan_interval,
                "scan_points": len(scan_records),
                "scan_stats": scan_stats,
                "change_events_detected": len(events),
                "change_events": events,
                "total_unique_samples": len(samples),
                "sample_read_failures": failed_frames,
                "contact_sheet_paths": sheet_paths,
                "samples": samples,
                "processed_unix_time": time.time(),
            }

            atomic_json(state_path, state)
            atomic_json(error_path, errors)
            write_manifest_csv(csv_path, state)
            newly_completed += 1

            print(
                f"  {duration:.1f}s | pts {len(scan_records)}"
                f" | peaks {len(events)} | samples {len(samples)}"
                f" | sheets {len(sheet_paths)}"
            )

        except Exception as exc:
            failed_now += 1
            errors = [e for e in errors if e.get("relative_path") != rel]
            errors.append(
                {
                    "relative_path": rel,
                    "source_path": str(path),
                    "error": repr(exc),
                    "time": time.time(),
                }
            )
            try:
                sig = file_signature(path)
            except OSError:
                sig = {}

            state["videos"][rel] = {
                "status": "failed",
                "version": VERSION,
                "relative_path": rel,
                "source_path": str(path),
                **sig,
                "error": repr(exc),
            }
            atomic_json(state_path, state)
            atomic_json(error_path, errors)
            write_manifest_csv(csv_path, state)
            print(f"  FAILED: {exc}")

    atomic_json(state_path, state)
    atomic_json(error_path, errors)
    write_manifest_csv(csv_path, state)

    summary = {
        "videos_found": len(videos),
        "newly_completed": newly_completed,
        "skipped": skipped,
        "failed_now": failed_now,
        "elapsed_minutes": round((time.time() - started) / 60.0, 2),
        "sheets_dir": str(sheets_dir),
        "telemetry_json": str(state_path),
        "manifest_csv": str(csv_path),
        "error_log": str(error_path),
    }

    print("\n" + "=" * 72)
    print(f"STAGE 1 (v4) FINISHED — {source.name}")
    print("=" * 72)
    for k, v in summary.items():
        print(f"  {k:18}: {v}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Clipfastt v2.0 — Stage 1: Adaptive Visual Scanner (v4)"
    )
    p.add_argument("--source", required=True, help="Path to raw gameplay videos folder")
    p.add_argument(
        "--output",
        default=None,
        help="Optional output directory (defaults to <source_name>_Output)",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=0.50,
        help="Regular scan interval in seconds (default: 0.50)",
    )
    p.add_argument(
        "--max-events",
        type=int,
        default=30,
        help="Max visual-change peaks per video (default: 30)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_v4_scanner(
        source_folder=args.source,
        output_folder=args.output,
        scan_interval=args.interval,
        max_events_per_video=args.max_events,
    )
