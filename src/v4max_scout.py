#!/usr/bin/env python3
"""
Clipfastt v2.0 — Stage 2: Fast Nemotron Visual Highlight Scout (v4max)

Companion to `v4_scanner.py`. Reads `<campaign>_telemetry_v4.json` without
modifying any Stage 1 contact sheets or original videos. Scores frames locally
with `nvidia/Nemotron-3.5-Rerank-1B-BF16` (OpenMDW-1.1) and exports:
  1. Ranked CSV (`*_rank.csv`)
  2. Rich Timeline JSON (`*_details.json`)
  3. NLE Marker CSV (`*_nle_markers.csv`) for Adobe After Effects, Premiere Pro, DaVinci Resolve
  4. Human + AI Edit Brief (`*_top25_for_ai.txt`)
  5. Visual Top-40 Gallery (`*_top_clips/top_clips_page_*.jpg`)

CLI Example:
    python src/v4max_scout.py --source ./raw_videos --preset fast --query-preset anime_action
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
from PIL import Image, ImageDraw, ImageOps

VERSION = "v4max_upgraded"
NEMOTRON_MODEL_ID = "nvidia/Nemotron-3.5-Rerank-1B-BF16"

PRESETS = {
    "fast": {
        "frame_source": "sheet_crop",
        "max_image_edge": 640,
        "anchor_interval_sec": 2.0,
        "max_scored_frames": 30,
        "batch_size": 12,
    },
    "balanced": {
        "frame_source": "video",
        "max_image_edge": 640,
        "anchor_interval_sec": 1.5,
        "max_scored_frames": 40,
        "batch_size": 4,
    },
    "max": {
        "frame_source": "video",
        "max_image_edge": 1120,
        "anchor_interval_sec": 0.5,
        "max_scored_frames": None,
        "batch_size": 1,
    },
}

# Must match Stage 1 (v4_scanner.py) layout
V4_TILE_W, V4_TILE_H = 300, 240
V4_IMAGE_H = 205
V4_COLS, V4_ROWS = 4, 5
V4_PAGE_SIZE = V4_COLS * V4_ROWS

OVERVIEW_TOP_VIDEOS = 40
OVERVIEW_COLS, OVERVIEW_ROWS = 4, 5
OVERVIEW_TILE_W, OVERVIEW_TILE_H = 340, 276
OVERVIEW_IMAGE_H = 212
OVERVIEW_JPEG_QUALITY = 90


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


def fmt_mm_ss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def fmt_smpte(sec: float, fps: int = 60) -> str:
    """Formats seconds into NLE SMPTE-style HH:MM:SS:FF timecode."""
    total_frames = max(0, int(round(float(sec) * fps)))
    ff = total_frames % fps
    total_sec = total_frames // fps
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def get_category(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    if len(parts) == 2:
        return parts[0]
    return "root"


def matches_subfolders(rel_path: str, include_list) -> bool:
    if not include_list:
        return True
    low = rel_path.lower()
    return any(
        low.startswith(prefix.strip("/").lower() + "/")
        or low == prefix.strip("/").lower()
        for prefix in include_list
    )


def load_query_preset(preset_name: str, config_path: Path = None) -> list:
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "queries_presets.json"
    data = load_json(config_path, {})
    presets = data.get("presets", {})
    if preset_name not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise ValueError(
            f"Unknown query preset '{preset_name}'. Available presets: {available}"
        )
    return list(presets[preset_name])


def select_candidate_samples(
    v4_rec: dict, max_scored_frames, anchor_interval_sec: float
) -> list:
    raw_samples = v4_rec.get("samples", [])
    ok_samples = [s for s in raw_samples if s.get("frame_read_ok", True)]
    if not ok_samples:
        return []

    sheet_paths = v4_rec.get("contact_sheet_paths", [])
    indexed = []
    for tile_pos, s in enumerate(ok_samples):
        page_idx = tile_pos // V4_PAGE_SIZE
        slot_idx = tile_pos % V4_PAGE_SIZE
        sheet_path = sheet_paths[page_idx] if page_idx < len(sheet_paths) else ""
        indexed.append(
            {
                "sample_id": s.get("sample_id", tile_pos + 1),
                "frame_index": int(s["frame_index"]),
                "timestamp_seconds": float(s["timestamp_seconds"]),
                "reasons": list(s.get("reasons", [])),
                "visual_change_score": s.get("visual_change_score"),
                "v4_page_idx": page_idx,
                "v4_slot_idx": slot_idx,
                "v4_sheet_path": sheet_path,
            }
        )

    if max_scored_frames is None or len(indexed) <= max_scored_frames:
        return indexed

    picked = {}
    for item in (indexed[0], indexed[-1]):
        picked[item["frame_index"]] = item

    peaks = [
        item
        for item in indexed
        if "visual_change" in item["reasons"]
        or "visual_change_peak" in item["reasons"]
    ]
    peaks.sort(key=lambda x: float(x.get("visual_change_score") or 0.0), reverse=True)
    peak_budget = max(8, max_scored_frames // 2)
    for item in peaks:
        if len(picked) >= peak_budget + 2:
            break
        picked[item["frame_index"]] = item

    last_t = -1e9
    for item in indexed:
        if len(picked) >= max_scored_frames:
            break
        if item["timestamp_seconds"] - last_t >= anchor_interval_sec:
            picked[item["frame_index"]] = item
            last_t = item["timestamp_seconds"]

    if len(picked) < max_scored_frames:
        step = max(1, len(indexed) // max_scored_frames)
        for item in indexed[::step]:
            if len(picked) >= max_scored_frames:
                break
            picked[item["frame_index"]] = item

    return sorted(picked.values(), key=lambda x: x["frame_index"])


def crop_from_v4_sheet(sheet_cache: dict, sheet_path: str, slot_idx: int):
    if not sheet_path or not Path(sheet_path).is_file():
        return None
    if sheet_path not in sheet_cache:
        with Image.open(sheet_path) as im:
            sheet_cache[sheet_path] = im.convert("RGB")
    page = sheet_cache[sheet_path]
    col = slot_idx % V4_COLS
    row = slot_idx // V4_COLS
    x0 = col * V4_TILE_W + 6
    y0 = row * V4_TILE_H + 3
    x1 = x0 + (V4_TILE_W - 12)
    y1 = y0 + (V4_IMAGE_H - 8)
    return page.crop((x0, y0, x1, y1))


def load_frame_from_video(cap: cv2.VideoCapture, frame_index: int, max_edge: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    w, h = im.size
    longest = max(w, h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        im = im.resize(
            (int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS
        )
    return im


class NemotronScorer:
    """Persistent GPU scorer with safe BF16/FP32 precision and OOM auto-tuning."""

    def __init__(self, model_id: str = NEMOTRON_MODEL_ID, batch_size: int = 12):
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoProcessor

        transformers.logging.set_verbosity_error()
        self.torch = torch
        self.batch_size = max(1, int(batch_size))
        self.batch_mode = "auto"

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            # Never use FP16 — Ministral3 overflows to NaN in FP16.
            self.dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            )
        else:
            self.dtype = torch.float32
            print("WARNING: No CUDA GPU detected. Stage 2 runs much faster on a GPU.")

        print(f"Loading {model_id} on {self.device} ({self.dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None and tok.pad_token is None:
            tok.pad_token = tok.eos_token

        kwargs = {"trust_remote_code": True, "attn_implementation": "sdpa"}
        if self.device == "cuda":
            kwargs["device_map"] = "auto"
        try:
            m = AutoModelForSequenceClassification.from_pretrained(
                model_id, dtype=self.dtype, **kwargs
            )
        except TypeError:
            kwargs.pop("attn_implementation", None)
            try:
                m = AutoModelForSequenceClassification.from_pretrained(
                    model_id, torch_dtype=self.dtype, **kwargs
                )
            except TypeError:
                m = AutoModelForSequenceClassification.from_pretrained(
                    model_id, dtype=self.dtype, trust_remote_code=True
                )
        if self.device == "cpu":
            m = m.to("cpu")
        m.eval()
        self.model = m
        print("Nemotron-3.5-Rerank-1B ready!\n")

    def _score_single(self, pil_image: Image.Image, query_text: str) -> float:
        messages = [
            {"role": "query", "content": [{"type": "text", "text": query_text}]},
            {"role": "document", "content": [{"type": "image", "image": pil_image}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt"
        )
        inputs = {
            k: v.to(self.model.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            val = float(outputs.logits.reshape(-1)[0].float().item())
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite logit ({val}) detected")
            return val

    def _build_batched_inputs(self, conversations: list):
        if self.batch_mode in ("auto", "processor_kwargs"):
            try:
                inp = self.processor.apply_chat_template(
                    conversations,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True},
                )
                self.batch_mode = "processor_kwargs"
                return inp
            except (TypeError, ValueError):
                if self.batch_mode == "processor_kwargs":
                    raise
        if self.batch_mode in ("auto", "direct"):
            inp = self.processor.apply_chat_template(
                conversations,
                tokenize=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            )
            self.batch_mode = "direct"
            return inp
        raise RuntimeError("Single-pair mode active")

    def score_pairs(self, pairs: list) -> list:
        all_scores = []
        idx = 0
        total = len(pairs)

        while idx < total:
            cur_bs = max(1, int(self.batch_size))
            chunk = pairs[idx : idx + cur_bs]

            if cur_bs == 1 or self.batch_mode == "single":
                for im, q in chunk:
                    all_scores.append(self._score_single(im, q))
                idx += len(chunk)
                continue

            conversations = [
                [
                    {"role": "query", "content": [{"type": "text", "text": q}]},
                    {"role": "document", "content": [{"type": "image", "image": im}]},
                ]
                for im, q in chunk
            ]
            try:
                inputs = self._build_batched_inputs(conversations)
                inputs = {
                    k: v.to(self.model.device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }
                with self.torch.inference_mode():
                    outputs = self.model(**inputs)
                    logits = outputs.logits.reshape(-1).float().cpu().tolist()
                if len(logits) != len(chunk) or any(
                    not math.isfinite(x) for x in logits
                ):
                    raise RuntimeError("Batch output mismatch or non-finite logit")
                all_scores.extend(float(x) for x in logits)
                idx += len(chunk)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                self.batch_size = max(1, cur_bs // 2)
                print(
                    f"  [VRAM] Auto-tuned batch size permanently to {self.batch_size}"
                )
            except Exception as exc:
                print(
                    f"  [Note] Switching to single-pair scoring ({type(exc).__name__}: {exc})"
                )
                self.batch_mode = "single"
                for im, q in chunk:
                    all_scores.append(self._score_single(im, q))
                idx += len(chunk)

        return all_scores


def analyze_video(
    v4_rec: dict,
    queries: list,
    scorer: NemotronScorer,
    frame_source: str,
    max_image_edge: int,
    anchor_interval_sec: float,
    max_scored_frames,
    top_moments_per_video: int = 5,
    min_moment_gap_sec: float = 2.0,
    edit_window_pad_sec: float = 2.0,
    target_edit_fps: int = 60,
) -> dict:
    candidates = select_candidate_samples(
        v4_rec, max_scored_frames=max_scored_frames, anchor_interval_sec=anchor_interval_sec
    )
    if not candidates:
        raise RuntimeError("No readable v4 samples found")

    source_path = v4_rec.get("source_path", "")
    duration = float(v4_rec.get("duration_seconds", 0.0))
    num_q = len(queries)
    scored_frames = []
    per_query_best = {}

    sheet_cache = {}
    cap = None

    def get_cap():
        nonlocal cap
        if cap is None and source_path and Path(source_path).is_file():
            c = cv2.VideoCapture(source_path)
            if c.isOpened():
                cap = c
            else:
                c.release()
        return cap

    chunk_frames = 15 if frame_source == "sheet_crop" else 8
    try:
        for start in range(0, len(candidates), chunk_frames):
            sub = candidates[start : start + chunk_frames]
            loaded = []
            for cand in sub:
                im = None
                if frame_source == "sheet_crop":
                    im = crop_from_v4_sheet(
                        sheet_cache, cand["v4_sheet_path"], cand["v4_slot_idx"]
                    )
                if im is None:
                    c = get_cap()
                    if c is not None:
                        im = load_frame_from_video(c, cand["frame_index"], max_image_edge)
                if im is not None:
                    loaded.append((cand, im))
            if not loaded:
                continue

            pairs = [(im, q) for _, im in loaded for q in queries]
            flat_scores = scorer.score_pairs(pairs)

            for i, (cand, _) in enumerate(loaded):
                q_scores = {}
                for qi, q in enumerate(queries):
                    val = round(flat_scores[i * num_q + qi], 4)
                    q_scores[q] = val
                    prev = per_query_best.get(q)
                    if prev is None or val > prev["score"]:
                        per_query_best[q] = {
                            "score": val,
                            "timestamp_seconds": round(cand["timestamp_seconds"], 3),
                            "timestamp_mm_ss": fmt_mm_ss(cand["timestamp_seconds"]),
                            "smpte_tc": fmt_smpte(cand["timestamp_seconds"], target_edit_fps),
                            "frame_index": cand["frame_index"],
                            "timeline_frame": int(
                                round(cand["timestamp_seconds"] * target_edit_fps)
                            ),
                            "v4_sample_id": cand["sample_id"],
                            "v4_sheet_path": cand["v4_sheet_path"],
                        }

                best_q = max(q_scores, key=q_scores.get)
                best_s = q_scores[best_q]
                t = cand["timestamp_seconds"]
                scored_frames.append(
                    {
                        "timestamp_seconds": round(t, 3),
                        "timestamp_mm_ss": fmt_mm_ss(t),
                        "smpte_tc": fmt_smpte(t, target_edit_fps),
                        "frame_index": cand["frame_index"],
                        "timeline_frame": int(round(t * target_edit_fps)),
                        "best_query": best_q,
                        "best_query_idx": queries.index(best_q),
                        "best_score": best_s,
                        "all_query_scores": q_scores,
                        "v4_reasons": cand["reasons"],
                        "v4_sample_id": cand["sample_id"],
                        "v4_sheet_path": cand["v4_sheet_path"],
                        "v4_slot_idx": cand["v4_slot_idx"],
                    }
                )
    finally:
        if cap is not None:
            cap.release()
        sheet_cache.clear()

    if not scored_frames:
        raise RuntimeError("Could not load any frames from v4 sheets or source video")

    ranked_frames = sorted(scored_frames, key=lambda x: x["best_score"], reverse=True)
    top_moments = []
    for item in ranked_frames:
        t = item["timestamp_seconds"]
        if all(abs(t - m["timestamp_seconds"]) >= min_moment_gap_sec for m in top_moments):
            win_start = max(0.0, t - edit_window_pad_sec)
            win_end = (
                min(duration, t + edit_window_pad_sec)
                if duration > 0
                else t + edit_window_pad_sec
            )
            moment = dict(item)
            moment["recommended_cut_window"] = {
                "in_mm_ss": fmt_mm_ss(win_start),
                "out_mm_ss": fmt_mm_ss(win_end),
                "in_smpte": fmt_smpte(win_start, target_edit_fps),
                "out_smpte": fmt_smpte(win_end, target_edit_fps),
                "in_frame": int(round(win_start * target_edit_fps)),
                "out_frame": int(round(win_end * target_edit_fps)),
            }
            top_moments.append(moment)
        if len(top_moments) >= top_moments_per_video:
            break

    score_timeline = [
        [f["timestamp_seconds"], f["timeline_frame"], f["best_query_idx"], f["best_score"]]
        for f in scored_frames
    ]

    overall_best = top_moments[0]
    return {
        "scored_frames_count": len(scored_frames),
        "overall_top_score": overall_best["best_score"],
        "dominant_query": overall_best["best_query"],
        "per_query_best": per_query_best,
        "top_moments": top_moments,
        "score_timeline": score_timeline,
    }


def write_ranked_csv(csv_path: Path, state: dict, target_fps: int = 60) -> None:
    fields = [
        "rank", "category", "relative_path", "status",
        "overall_top_score", "dominant_query", "best_moment_mm_ss",
        "best_moment_smpte", f"best_moment_f{target_fps}", "top_moments_summary",
        "duration_mm_ss", "fps", "resolution", "scored_frames",
        "v4_sheet_count", "best_v4_sheet_path", "source_path", "error",
    ]
    rows = []
    for rel, r in state["videos"].items():
        score = r.get("overall_top_score")
        sort_val = float(score) if isinstance(score, (int, float)) else -1e9
        rows.append((sort_val, rel, r))

    rows.sort(key=lambda x: (-x[0], x[1]))
    tmp = Path(str(csv_path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank_idx, (_, rel, r) in enumerate(rows, 1):
            moments = r.get("top_moments", [])
            summary = " | ".join(
                f"{m['timestamp_mm_ss']} ({m['best_score']:+.2f}: {m['best_query'][:24]})"
                for m in moments[:3]
            )
            best_m = moments[0] if moments else {}
            writer.writerow(
                {
                    "rank": rank_idx if r.get("status") == "complete" else "",
                    "category": r.get("category", get_category(rel)),
                    "relative_path": rel,
                    "status": r.get("status", ""),
                    "overall_top_score": r.get("overall_top_score", ""),
                    "dominant_query": r.get("dominant_query", ""),
                    "best_moment_mm_ss": best_m.get("timestamp_mm_ss", ""),
                    "best_moment_smpte": best_m.get("smpte_tc", ""),
                    f"best_moment_f{target_fps}": best_m.get("timeline_frame", ""),
                    "top_moments_summary": summary,
                    "duration_mm_ss": r.get("duration_mm_ss", ""),
                    "fps": r.get("fps", ""),
                    "resolution": r.get("resolution", ""),
                    "scored_frames": r.get("scored_frames_count", ""),
                    "v4_sheet_count": len(r.get("v4_contact_sheet_paths", [])),
                    "best_v4_sheet_path": best_m.get("v4_sheet_path", ""),
                    "source_path": r.get("source_path", ""),
                    "error": r.get("error", ""),
                }
            )
    os.replace(tmp, csv_path)


def write_nle_markers_csv(markers_path: Path, state: dict, top_n: int = 50, target_fps: int = 60) -> None:
    """Exports NLE-friendly marker rows (After Effects, Premiere Pro, DaVinci Resolve)."""
    completed = [
        (rel, r)
        for rel, r in state["videos"].items()
        if r.get("status") == "complete" and r.get("top_moments")
    ]
    completed.sort(key=lambda x: float(x[1].get("overall_top_score", -1e9)), reverse=True)

    fields = [
        "clip_rank", "category", "clip_path", "marker_id",
        "peak_mm_ss", "peak_smpte", f"peak_frame_{target_fps}fps",
        "in_smpte", "out_smpte", f"in_frame_{target_fps}fps", f"out_frame_{target_fps}fps",
        "nemotron_score", "matched_query", "v4_sheet_file",
    ]
    tmp = Path(str(markers_path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank_idx, (rel, r) in enumerate(completed[:top_n], 1):
            for mi, m in enumerate(r["top_moments"], 1):
                w = m["recommended_cut_window"]
                sheet_name = (
                    Path(m["v4_sheet_path"]).name if m.get("v4_sheet_path") else ""
                )
                writer.writerow(
                    {
                        "clip_rank": rank_idx,
                        "category": r.get("category", get_category(rel)),
                        "clip_path": rel,
                        "marker_id": f"R{rank_idx:02d}_M{mi}",
                        "peak_mm_ss": m["timestamp_mm_ss"],
                        "peak_smpte": m["smpte_tc"],
                        f"peak_frame_{target_fps}fps": m["timeline_frame"],
                        "in_smpte": w["in_smpte"],
                        "out_smpte": w["out_smpte"],
                        f"in_frame_{target_fps}fps": w["in_frame"],
                        f"out_frame_{target_fps}fps": w["out_frame"],
                        "nemotron_score": m["best_score"],
                        "matched_query": m["best_query"],
                        "v4_sheet_file": sheet_name,
                    }
                )
    os.replace(tmp, markers_path)


def write_ai_edit_brief(
    brief_path: Path, state: dict, campaign_name: str, speed_preset: str,
    top_n: int = 25, target_fps: int = 60,
) -> None:
    """Compact human + AI readable brief for instant After Effects / Premiere / Resolve scripting."""
    completed = [
        (rel, r)
        for rel, r in state["videos"].items()
        if r.get("status") == "complete" and r.get("top_moments")
    ]
    completed.sort(key=lambda x: float(x[1].get("overall_top_score", -1e9)), reverse=True)

    lines = [
        f"=== CLIPFASTT v2.0 AI EDIT BRIEF: {campaign_name} (Preset: {speed_preset} | {target_fps}fps) ===",
        f"Total scored clips: {len(completed)} | Showing Top {min(top_n, len(completed))}",
        "Note: Scores are raw Nemotron-3.5-Rerank-1B logits (higher = stronger visual match).",
        "Share this brief + the listed v4 contact sheet JPG(s) with an AI assistant to generate",
        "a frame-accurate Adobe After Effects, Premiere Pro, or DaVinci Resolve timeline.\n",
    ]
    for rank_idx, (rel, r) in enumerate(completed[:top_n], 1):
        best_m = r["top_moments"][0]
        sheet_name = (
            Path(best_m["v4_sheet_path"]).name if best_m.get("v4_sheet_path") else "N/A"
        )
        lines.append(
            f"#{rank_idx:02d} | {rel} ({r.get('duration_mm_ss', '?')}, {r.get('resolution', '?')}) "
            f"| Top Logit: {r['overall_top_score']:+.2f}"
        )
        lines.append(
            f"    Best v4 sheet: {sheet_name} (Total v4 sheets: {len(r.get('v4_contact_sheet_paths', []))})"
        )
        for mi, m in enumerate(r["top_moments"][:3], 1):
            w = m["recommended_cut_window"]
            lines.append(
                f"    M{mi}: Peak {m['timestamp_mm_ss']} ({m['smpte_tc']} / F{target_fps}:{m['timeline_frame']}) "
                f"| Cut Window {w['in_mm_ss']}-{w['out_mm_ss']} (F{target_fps}:{w['in_frame']}->{w['out_frame']}) "
                f"| Score {m['best_score']:+.2f} | {m['best_query']}"
            )
        lines.append("")

    tmp = Path(str(brief_path) + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, brief_path)


def build_top_clips_overview(overview_dir: Path, state: dict, target_fps: int = 60) -> list:
    overview_dir.mkdir(parents=True, exist_ok=True)
    for old in overview_dir.glob("top_clips_page_*.jpg"):
        try:
            old.unlink()
        except OSError:
            pass

    completed = [
        (rel, r)
        for rel, r in state["videos"].items()
        if r.get("status") == "complete" and r.get("top_moments")
    ]
    completed.sort(key=lambda x: float(x[1].get("overall_top_score", -1e9)), reverse=True)
    top_entries = completed[:OVERVIEW_TOP_VIDEOS]
    if not top_entries:
        return []

    sheet_cache = {}
    tiles = []
    for rank_idx, (rel, r) in enumerate(top_entries, 1):
        best_m = r["top_moments"][0]
        im = crop_from_v4_sheet(
            sheet_cache, best_m.get("v4_sheet_path", ""), best_m.get("v4_slot_idx", 0)
        )
        if im is None:
            src = r.get("source_path", "")
            if src and Path(src).is_file():
                cap = cv2.VideoCapture(src)
                if cap.isOpened():
                    im = load_frame_from_video(cap, best_m["frame_index"], 540)
                cap.release()
        if im is None:
            continue

        thumb = ImageOps.contain(im, (OVERVIEW_TILE_W - 12, OVERVIEW_IMAGE_H - 8))
        tile = Image.new("RGB", (OVERVIEW_TILE_W, OVERVIEW_TILE_H), (18, 18, 18))
        tile.paste(
            thumb,
            (
                (OVERVIEW_TILE_W - thumb.width) // 2,
                3 + (OVERVIEW_IMAGE_H - thumb.height) // 2,
            ),
        )
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, OVERVIEW_IMAGE_H, OVERVIEW_TILE_W, OVERVIEW_TILE_H), fill=(26, 26, 32))

        short_name = Path(rel).name[:38]
        draw.text((6, OVERVIEW_IMAGE_H + 4), f"#{rank_idx:02d} {short_name}", fill=(255, 255, 255))
        draw.text(
            (6, OVERVIEW_IMAGE_H + 22),
            f"Score {best_m['best_score']:+.2f} @ {best_m['timestamp_mm_ss']} (F{target_fps}:{best_m['timeline_frame']})",
            fill=(120, 255, 170),
        )
        cat_label = r.get("category", get_category(rel))[:44]
        draw.text((6, OVERVIEW_IMAGE_H + 40), cat_label, fill=(185, 215, 255))
        tiles.append(tile)

    sheet_cache.clear()
    page_size = OVERVIEW_COLS * OVERVIEW_ROWS
    saved_pages = []
    for start in range(0, len(tiles), page_size):
        page = Image.new(
            "RGB",
            (OVERVIEW_COLS * OVERVIEW_TILE_W, OVERVIEW_ROWS * OVERVIEW_TILE_H),
            (10, 10, 10),
        )
        for j, tile in enumerate(tiles[start : start + page_size]):
            page.paste(
                tile,
                ((j % OVERVIEW_COLS) * OVERVIEW_TILE_W, (j // OVERVIEW_COLS) * OVERVIEW_TILE_H),
            )
        page_no = start // page_size + 1
        out_path = overview_dir / f"top_clips_page_{page_no:04d}.jpg"
        page.save(out_path, "JPEG", quality=OVERVIEW_JPEG_QUALITY, optimize=True)
        saved_pages.append(str(out_path))

    return saved_pages


def run_v4max_scout(
    source_folder: str,
    queries: list,
    v4_output_folder: str = None,
    speed_preset: str = "fast",
    include_subfolders: list = None,
    target_edit_fps: int = 60,
    top_moments_per_video: int = 5,
    edit_window_pad_sec: float = 2.0,
) -> dict:
    if speed_preset not in PRESETS:
        raise ValueError(
            f"Invalid preset '{speed_preset}'. Choose from: fast, balanced, max."
        )
    if not queries:
        raise ValueError("Provide at least one query in `queries`.")

    cfg = PRESETS[speed_preset]
    source = Path(source_folder).resolve()
    slug = source.name.strip().replace(" ", "_") or "campaign"
    out = (
        Path(v4_output_folder).resolve()
        if v4_output_folder
        else source.parent / f"{slug}_Output"
    )
    if not out.exists():
        raise FileNotFoundError(
            f"Stage 1 output folder not found: {out}. Run src/v4_scanner.py first."
        )

    expected_json = out / f"{slug}_telemetry_v4.json"
    if expected_json.is_file():
        v4_state_path = expected_json
    else:
        matches = sorted(out.glob("*telemetry_v4.json"))
        if not matches:
            raise FileNotFoundError(f"No *_telemetry_v4.json found inside {out}.")
        v4_state_path = matches[0]

    v4max_state_path = out / f"{slug}_v4max_{speed_preset}_details.json"
    v4max_csv_path = out / f"{slug}_v4max_{speed_preset}_rank.csv"
    v4max_markers_path = out / f"{slug}_v4max_{speed_preset}_nle_markers.csv"
    v4max_brief_path = out / f"{slug}_v4max_{speed_preset}_top25_for_ai.txt"
    v4max_error_path = out / f"{slug}_v4max_{speed_preset}_errors.json"
    v4max_overview_dir = out / f"{slug}_v4max_{speed_preset}_top_clips"
    v4max_overview_dir.mkdir(parents=True, exist_ok=True)

    query_hash = hashlib.sha256(
        json.dumps(
            {
                "version": VERSION,
                "preset": speed_preset,
                "model": NEMOTRON_MODEL_ID,
                "queries": queries,
                "frame_source": cfg["frame_source"],
                "max_image_edge": cfg["max_image_edge"],
                "anchor_interval": cfg["anchor_interval_sec"],
                "max_scored": cfg["max_scored_frames"],
                "target_fps": target_edit_fps,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]

    v4_state = load_json(v4_state_path, {"videos": {}})
    v4_videos = v4_state.get("videos", {})
    if not isinstance(v4_videos, dict) or not v4_videos:
        raise RuntimeError(f"No video entries found inside {v4_state_path}")

    state = load_json(v4max_state_path, {"videos": {}})
    if not isinstance(state, dict) or not isinstance(state.get("videos"), dict):
        state = {"videos": {}}

    state["version"] = VERSION
    state["preset"] = speed_preset
    state["campaign_name"] = source.name
    state["source_v4_telemetry"] = str(v4_state_path)
    state["settings"] = {
        "nemotron_model": NEMOTRON_MODEL_ID,
        "speed_preset": speed_preset,
        "rerank_queries": queries,
        "frame_source": cfg["frame_source"],
        "max_image_edge": cfg["max_image_edge"],
        "anchor_interval_sec": cfg["anchor_interval_sec"],
        "max_scored_frames_per_video": cfg["max_scored_frames"],
        "include_subfolders": include_subfolders,
        "top_moments_per_video": top_moments_per_video,
        "edit_window_pad_sec": edit_window_pad_sec,
        "target_edit_fps": target_edit_fps,
        "query_config_hash": query_hash,
    }

    errors = load_json(v4max_error_path, [])
    if not isinstance(errors, list):
        errors = []

    eligible = sorted(
        [
            (rel, rec)
            for rel, rec in v4_videos.items()
            if rec.get("status") == "complete"
            and matches_subfolders(rel, include_subfolders)
        ],
        key=lambda x: x[0].lower(),
    )

    scorer = NemotronScorer(model_id=NEMOTRON_MODEL_ID, batch_size=cfg["batch_size"])

    print("=" * 72)
    print(f"CLIPFASTT v2.0 — STAGE 2 (v4max {speed_preset.upper()}) | {source.name}")
    print(
        f"Clips: {len(eligible)} | Source: {cfg['frame_source']} "
        f"| Max frames: {cfg['max_scored_frames'] or 'ALL'} | Target FPS: {target_edit_fps}"
    )
    print("=" * 72)

    started = time.time()
    newly_done = 0
    skipped = 0
    failed_now = 0
    scoring_time_total = 0.0

    for n, (rel, v4_rec) in enumerate(eligible, 1):
        cat = get_category(rel)
        try:
            old = state["videos"].get(rel, {})
            reusable = (
                old.get("status") == "complete"
                and old.get("version") == VERSION
                and old.get("query_config_hash") == query_hash
                and old.get("file_size_bytes") == v4_rec.get("file_size_bytes")
                and old.get("source_mtime_ns") == v4_rec.get("source_mtime_ns")
            )
            if reusable:
                skipped += 1
                print(f"[{n}/{len(eligible)}] SKIP: {rel}")
                continue

            t0 = time.time()
            print(f"[{n}/{len(eligible)}] SCORING ({cat}): {rel}")
            details = analyze_video(
                v4_rec=v4_rec,
                queries=queries,
                scorer=scorer,
                frame_source=cfg["frame_source"],
                max_image_edge=cfg["max_image_edge"],
                anchor_interval_sec=cfg["anchor_interval_sec"],
                max_scored_frames=cfg["max_scored_frames"],
                top_moments_per_video=top_moments_per_video,
                edit_window_pad_sec=edit_window_pad_sec,
                target_edit_fps=target_edit_fps,
            )

            state["videos"][rel] = {
                "status": "complete",
                "version": VERSION,
                "preset": speed_preset,
                "category": cat,
                "query_config_hash": query_hash,
                "relative_path": rel,
                "source_path": v4_rec.get("source_path", ""),
                "video_id": v4_rec.get("video_id", ""),
                "file_size_bytes": v4_rec.get("file_size_bytes"),
                "source_mtime_ns": v4_rec.get("source_mtime_ns"),
                "resolution": v4_rec.get("resolution", ""),
                "fps": v4_rec.get("fps"),
                "duration_seconds": v4_rec.get("duration_seconds"),
                "duration_mm_ss": v4_rec.get("duration_mm_ss", ""),
                "v4_contact_sheet_paths": v4_rec.get("contact_sheet_paths", []),
                **details,
                "processed_unix_time": time.time(),
            }

            atomic_json(v4max_state_path, state)
            atomic_json(v4max_error_path, errors)
            write_ranked_csv(v4max_csv_path, state, target_fps=target_edit_fps)
            newly_done += 1

            dt = time.time() - t0
            scoring_time_total += dt
            eta_min = ((scoring_time_total / newly_done) * (len(eligible) - n)) / 60.0
            best_m = details["top_moments"][0]
            print(
                f"  Done in {dt:.1f}s (bs={scorer.batch_size}, ETA ~{eta_min:.1f}m)"
                f" | {details['scored_frames_count']} frames"
                f" | top {details['overall_top_score']:+.2f} @ {best_m['timestamp_mm_ss']}"
                f" ({details['dominant_query'][:32]})"
            )

            if scorer.device == "cuda" and (newly_done % 15 == 0):
                scorer.torch.cuda.empty_cache()

        except Exception as exc:
            failed_now += 1
            errors = [e for e in errors if e.get("relative_path") != rel]
            errors.append(
                {
                    "relative_path": rel,
                    "source_path": v4_rec.get("source_path", ""),
                    "error": repr(exc),
                    "time": time.time(),
                }
            )
            state["videos"][rel] = {
                "status": "failed",
                "version": VERSION,
                "preset": speed_preset,
                "category": cat,
                "query_config_hash": query_hash,
                "relative_path": rel,
                "source_path": v4_rec.get("source_path", ""),
                "file_size_bytes": v4_rec.get("file_size_bytes"),
                "source_mtime_ns": v4_rec.get("source_mtime_ns"),
                "error": repr(exc),
            }
            atomic_json(v4max_state_path, state)
            atomic_json(v4max_error_path, errors)
            write_ranked_csv(v4max_csv_path, state, target_fps=target_edit_fps)
            print(f"  FAILED: {exc}")

    atomic_json(v4max_state_path, state)
    atomic_json(v4max_error_path, errors)
    write_ranked_csv(v4max_csv_path, state, target_fps=target_edit_fps)
    write_nle_markers_csv(v4max_markers_path, state, top_n=50, target_fps=target_edit_fps)
    write_ai_edit_brief(
        v4max_brief_path,
        state,
        campaign_name=source.name,
        speed_preset=speed_preset,
        top_n=25,
        target_fps=target_edit_fps,
    )
    pages = build_top_clips_overview(v4max_overview_dir, state, target_fps=target_edit_fps)

    summary = {
        "clips_eligible": len(eligible),
        "newly_done": newly_done,
        "skipped": skipped,
        "failed_now": failed_now,
        "elapsed_minutes": round((time.time() - started) / 60.0, 2),
        "ranked_csv": str(v4max_csv_path),
        "nle_markers_csv": str(v4max_markers_path),
        "ai_edit_brief": str(v4max_brief_path),
        "details_json": str(v4max_state_path),
        "overview_pages": len(pages),
        "overview_dir": str(v4max_overview_dir),
    }

    print("\n" + "=" * 72)
    print(f"STAGE 2 (v4max {speed_preset.upper()}) FINISHED — {source.name}")
    print("=" * 72)
    for k, v in summary.items():
        print(f"  {k:18}: {v}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Clipfastt v2.0 — Stage 2: Nemotron Visual Highlight Scout (v4max)"
    )
    p.add_argument("--source", required=True, help="Same campaign folder passed to Stage 1")
    p.add_argument("--output", default=None, help="Optional Stage 1 output directory")
    p.add_argument(
        "--preset",
        choices=["fast", "balanced", "max"],
        default="fast",
        help="Speed/resolution preset (default: fast)",
    )
    p.add_argument(
        "--query-preset",
        default="anime_action",
        help="Named preset from configs/queries_presets.json",
    )
    p.add_argument(
        "--queries",
        nargs="+",
        default=None,
        help="Custom visual highlight queries (overrides --query-preset)",
    )
    p.add_argument(
        "--subfolders",
        nargs="+",
        default=None,
        help="Optional subfolder prefixes to include",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target NLE timeline framerate for SMPTE & frame numbers (default: 60)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    q_list = args.queries if args.queries else load_query_preset(args.query_preset)
    run_v4max_scout(
        source_folder=args.source,
        queries=q_list,
        v4_output_folder=args.output,
        speed_preset=args.preset,
        include_subfolders=args.subfolders,
        target_edit_fps=args.fps,
    )
