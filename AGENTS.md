# AGENTS.md — AI Agent & Editing Assistant Guide

This file is designed for **AI coding agents** maintaining Clipfastt v2.0 and **multimodal AI assistants** reading Clipfastt v2.0 outputs to build professional video edits (Adobe After Effects, Premiere Pro, DaVinci Resolve, Sony Vegas, Final Cut Pro).

---

## 1. Repository Mental Model

Clipfastt v2.0 separates **complete visual indexing** from **semantic highlight scouting**:

1. **Stage 1 (`src/v4_scanner.py` — CPU, permanent index):**
   - Scans every video recursively every `0.50s` + final frame.
   - Computes combined grayscale pixel diff + 32-bin histogram Bhattacharyya distance.
   - Selects up to 30 local peaks above `max(8.0, median + 2.5 * MAD, p75)` separated by `>= 0.75s` and samples `[-0.25s, 0.0s, +0.25s]` around each peak.
   - Renders 4×5 JPEG contact sheets (`1200×1200px`, tile `300×240px`, image `288×197px`) and saves `<slug>_telemetry_v4.json`.
   - **Never mutate Stage 1 files or original MP4s from Stage 2.**

2. **Stage 2 (`src/v4max_scout.py` — GPU, re-runnable scouting layer):**
   - Reads `<slug>_telemetry_v4.json` and scores candidate frames locally via `nvidia/Nemotron-3.5-Rerank-1B-BF16` (`transformers>=5.12.0`).
   - Supports three presets:
     - `fast`: crops `288×197` tiles directly from Stage 1 contact sheets (no MP4 decoding), up to 30 frames/clip (`batch_size=12`).
     - `balanced`: decodes raw MP4 frames at `640px` longest edge, up to 40 frames/clip (`batch_size=4`).
     - `max`: decodes raw MP4 frames at native `1120px` longest edge, 100% of Stage 1 samples (`batch_size=1`).
   - Exports ranked CSV, NLE Marker CSV (`HH:MM:SS:FF` + 60fps frames), rich details JSON, Top-40 visual gallery, and a compact `*_top25_for_ai.txt` brief.

---

## 2. Rules for Multimodal AI Assistants Building an Edit

When a user provides Clipfastt v2.0 outputs and asks for an **After Effects / Premiere Pro / DaVinci Resolve** timeline:

1. **Use `v4max` to select *which* clips and *where* peaks occur**, then **use `v4` contact sheets to set exact In/Out cuts.** Never guess visual transitions across blind gaps if the `v4` sheet is available.
2. **Treat Nemotron scores as relative raw logits.** A score of `-1.8` is stronger than `-4.2` within the same query set.
3. **Ground every cut in visible timestamps.** Each tile footer on a `v4` sheet displays `#sample_id  MM:SS.cc  F<source_frame>`. Use `MM:SS.cc` and convert cleanly to the user's target NLE framerate (default `60fps`).
4. **Always include lead-in and follow-through.** Keep 0.3s–1.0s of buildup before an impact frame unless designing a rapid beat-sync montage, and check adjacent `v4` tiles to avoid cutting into HUD menus or loading screens.
5. **Acknowledge audio limits transparently.** Contact sheets are visual-only; request BPM, song drop timestamps, or voiceover notes when syncing audio-driven cuts.

---

## 3. Rules for Coding Agents Modifying This Repo

* **Precision Guard:** Never introduce `torch.float16` for `Nemotron-3.5-Rerank-1B-BF16`. Its Ministral3 backbone overflows to `NaN` in FP16. Always keep `bfloat16` (if `torch.cuda.is_bf16_supported()`) with `float32` fallback.
* **Transformers 5.x Batching Guard:** Always pass a fresh dict `processor_kwargs={"padding": True}` per `apply_chat_template()` call (never reuse a shared dict, as newer `transformers` releases may mutate kwargs in place).
* **Persistent OOM Halving:** `NemotronScorer.batch_size` must remain persistent across chunks and videos so OOM halving happens at most once per run.
* **Atomic Writes:** Every checkpoint JSON/CSV/TXT file must write to `*.tmp` first and swap via `os.replace()`.
* **Privacy Hygiene:** Never commit personal Drive folder names, API keys, raw `.mp4` clips, or generated `.jpg` contact sheets.
