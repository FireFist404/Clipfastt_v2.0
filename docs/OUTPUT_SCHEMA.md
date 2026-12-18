# Clipfastt v2.0 — Output Schema Reference (Human & AI)

Every campaign run writes into `<CampaignName>_Output/` without modifying source footage.

## 1. Stage 1 (`v4`) Artifacts

| File | Purpose |
|---|---|
| `<slug>_contact_sheets_adaptive_v4/<video_id>_page_XXXX.jpg` | 4×5 grid (20 tiles/page, `1200×1200px`, each tile `300×240px`, image area `288×197px`). Each footer shows `#sample_id`, `MM:SS.cc`, source frame `F<idx>`, and sampling reason (`regular_scan`, `before_visual_change`, `visual_change`, `visual_change_peak`). |
| `<slug>_telemetry_v4.json` | Master Stage 1 state with per-video metadata (`resolution`, `fps`, `duration_seconds`, `change_events`, `samples`, `contact_sheet_paths`). |
| `<slug>_manifest_v4.csv` | Spreadsheet overview of all scanned videos, durations, peak counts, and sheet paths. |
| `<slug>_errors_v4.json` | Failed-file log (empty `[]` on clean runs). |

## 2. Stage 2 (`v4max`) Artifacts

| File | Purpose |
|---|---|
| `<slug>_v4max_<preset>_rank.csv` | All clips sorted highest-to-lowest by `overall_top_score` (raw Nemotron logit), with `category`, best timestamp (`MM:SS.cc`, SMPTE `HH:MM:SS:FF`, and timeline frame), and direct path to the winning `v4` sheet. |
| `<slug>_v4max_<preset>_nle_markers.csv` | Ready-to-reference marker table for **Adobe After Effects, Premiere Pro, and DaVinci Resolve** containing `peak_smpte`, `in_smpte`, `out_smpte`, and exact frame numbers at target timeline FPS (default 60fps). |
| `<slug>_v4max_<preset>_top25_for_ai.txt` | Compact text brief of the Top 25 clips designed to be pasted directly into an AI assistant alongside the winning `v4` contact sheet(s). |
| `<slug>_v4max_<preset>_details.json` | Full structured telemetry including `per_query_best`, `top_moments` (with `recommended_cut_window`), and `score_timeline` (`[t_sec, timeline_frame, best_query_idx, best_score]`). |
| `<slug>_v4max_<preset>_top_clips/top_clips_page_XXXX.jpg` | Visual Top-40 gallery displaying the #1 scored frame from each top clip. |

## 3. Interpreting Nemotron Scores
* `nvidia/Nemotron-3.5-Rerank-1B-BF16` outputs **raw logits**, not probabilities.
* Negative numbers (e.g., `-2.10` vs `-4.80`) are completely normal.
* Always compare **relative rank within the same query run**: higher logit = stronger visual match (`-2.10` beats `-4.80`).
