# Clipfastt v2.0

**Two-stage, API-key-free video visual analyzer & highlight scout for professional short-form editors (Adobe After Effects, Premiere Pro, DaVinci Resolve) and AI-assisted editing pipelines.**

Turn hundreds of raw gameplay or footage clips into timestamped contact sheets, Nemotron-ranked highlight tables, NLE marker CSVs, and AI-ready edit briefs — with crash-proof resume on Google Colab or local hardware.

---

## Why Two Stages? (`v4` + `v4max`)

Most automated highlight tools either throw away surrounding context (leaving editors with awkward blind cuts) or force heavy vision models to decode hours of 4K MP4s from scratch. **Clipfastt v2.0 decouples indexing from scouting:**

```text
Raw Footage Folder (300+ clips, never modified)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 1: v4_scanner.py (Fast CPU · Run Once)             │
│ • Adaptive 0.50s scan + MAD/percentile peak detection    │
│ • ±0.25s peak brackets + 4×5 timestamped contact sheets  │
│ • Atomic telemetry JSON + manifest CSV                   │
└──────────────────────────┬───────────────────────────────┘
                           │ (Stage 1 files stay 100% untouched)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 2: v4max_scout.py (Local GPU · Re-run Anytime)     │
│ • nvidia/Nemotron-3.5-Rerank-1B-BF16 (zero API keys)     │
│ • fast (sheet-crop) / balanced (640px) / max (1120px)    │
│ • Outputs: Ranked CSV · NLE Markers CSV · AI Edit Brief  │
│            Top-40 Visual Gallery · Rich 60fps JSON       │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
     Adobe After Effects / Premiere Pro / DaVinci Resolve
        (Direct NLE Markers OR AI-Assisted 60fps Timeline)
```

---

## Key Features

* **Zero API Keys Required:** Runs 100% locally or on free Google Colab (CPU for Stage 1, T4/L4/A100 GPU for Stage 2).
* **Universal & Campaign-Agnostic:** Point `SOURCE_FOLDER` (or `--source`) at any footage folder—all outputs auto-organize into `<Campaign>_Output/`.
* **Three Built-In `v4max` Presets:** Switch between ultra-fast sheet-crop scouting and 100% full-resolution MP4 analysis with one setting.
* **Pro NLE Ready:** Exports SMPTE timecodes (`HH:MM:SS:FF`), exact frame numbers (`60fps` / `30fps` / `24fps`), and `±2.0s` cut windows in `*_nle_markers.csv` for **Adobe After Effects, Premiere Pro, and DaVinci Resolve**.
* **AI-Native Repository & Outputs:** Ships with [`llms.txt`](llms.txt), [`AGENTS.md`](AGENTS.md), [`docs/OUTPUT_SCHEMA.md`](docs/OUTPUT_SCHEMA.md), [`docs/AI_EDIT_PROMPT.md`](docs/AI_EDIT_PROMPT.md), and auto-generated `*_top25_for_ai.txt` briefs so any multimodal AI can read your footage accurately.
* **Crash-Proof Checkpointing:** Atomic `.tmp -> os.replace()` saves after every single clip. If Colab disconnects, press Run again and completed clips are skipped automatically.
* **Safe Precision & VRAM Handling:** Enforces `BF16` (or `FP32` fallback — never `FP16` NaNs on Ministral3) and permanently auto-halves batch size on CUDA OOM.

---

## `v4max` Speed & Quality Presets

| Preset | Frame Source | Max Edge | Frames Scored / Clip | Default Batch | Best For |
|---|---|---|---:|---:|---|
| **`fast`** *(Recommended)* | Stage 1 `v4` contact sheets (`288×197` crops) | `640px` fallback | Up to `30` (peaks + `2.0s` anchors) | `12` | Fast scouting across 200–500+ clips when pairing with `v4` sheets for editing |
| **`balanced`** | Raw MP4 frames | `640px` | Up to `40` (peaks + `1.5s` anchors) | `4` | Reading smaller HUD text, kill feeds, or rarity badges |
| **`max`** *(100% Full Power)* | Raw MP4 frames | `1120px` (native Nemotron default) | **100%** of every `v4` sample | `1` | Maximum visual accuracy on long or detail-heavy clips |

---

## Quickstart

### Option A: Google Colab (Recommended)
1. Upload your campaign footage folder to Google Drive (e.g. `MyDrive/MyCampaign`).
2. Open [`colab/01_v4_Scanner.ipynb`](colab/01_v4_Scanner.ipynb) on a **CPU** runtime, set `SOURCE_FOLDER`, and run all cells.
3. Open [`colab/02_v4max_Nemotron_Scout.ipynb`](colab/02_v4max_Nemotron_Scout.ipynb) on a **T4 / L4 / A100 GPU** runtime, set `SOURCE_FOLDER`, `SPEED_PRESET`, and `RERANK_QUERIES`, and run all cells.

### Option B: Local CLI
```bash
pip install -r requirements.txt

# Stage 1 (CPU): Build permanent v4 contact sheets & telemetry
python src/v4_scanner.py --source ./raw_videos

# Stage 2 (GPU): Scout highlights with Nemotron-3.5-Rerank-1B
python src/v4max_scout.py \
  --source ./raw_videos \
  --preset fast \
  --query-preset anime_action \
  --fps 60
```

Custom queries from CLI:
```bash
python src/v4max_scout.py \
  --source ./raw_videos \
  --preset balanced \
  --queries "intense boss fight" "glowing ultimate attack" "victory screen"
```

---

## Editing Workflow (Human + AI Copilot)

1. Open `<Campaign>_v4max_<preset>_top_clips/top_clips_page_0001.jpg` and `<Campaign>_v4max_<preset>_rank.csv` to spot your highest-scoring clips instantly.
2. **Direct NLE Import:** Use `<Campaign>_v4max_<preset>_nle_markers.csv` to jump straight to exact SMPTE In/Out points and 60fps frames inside **Adobe After Effects, Premiere Pro, or DaVinci Resolve**.
3. **AI-Assisted Edit Sheet:** Drop `<Campaign>_v4max_<preset>_top25_for_ai.txt` + the winning clips' Stage 1 `v4` contact sheet JPGs into any multimodal AI using [`docs/AI_EDIT_PROMPT.md`](docs/AI_EDIT_PROMPT.md) to generate a complete cut list, speed-ramp map, and SFX cue sheet.

---

## Repository Structure

```text
Clipfastt_v2.0/
├── README.md                          # Human-friendly overview & quickstart
├── llms.txt                           # Machine-readable LLM index
├── AGENTS.md                          # Instructions for AI coding & editing agents
├── LICENSE                            # MIT License + NVIDIA OpenMDW-1.1 notice
├── requirements.txt                   # Core Python dependencies
├── .gitignore                         # Keeps raw videos, outputs & secrets out of Git
├── src/
│   ├── __init__.py
│   ├── v4_scanner.py                  # Stage 1: CPU adaptive visual scanner
│   └── v4max_scout.py                 # Stage 2: GPU Nemotron highlight scout
├── colab/
│   ├── 01_v4_Scanner.ipynb            # One-click Stage 1 Colab notebook
│   └── 02_v4max_Nemotron_Scout.ipynb  # One-click Stage 2 Colab notebook
├── configs/
│   └── queries_presets.json           # Plug-and-play query packs by game genre
├── docs/
│   ├── OUTPUT_SCHEMA.md               # Complete JSON/CSV/marker schema guide
│   └── AI_EDIT_PROMPT.md              # Copy-paste AI timeline prompt for AE/Premiere/Resolve
├── raw_videos/                        # Drop local footage here (gitignored)
└── output/                            # Generated outputs (gitignored)
```

---

## License & Model Attribution

* **Clipfastt v2.0 Code:** Released under the [MIT License](LICENSE).
* **Nemotron Weights:** Downloaded directly from Hugging Face at runtime (`nvidia/Nemotron-3.5-Rerank-1B-BF16`) and governed by NVIDIA's **OpenMDW-1.1** license (with Ministral-3 base components under Apache 2.0). No model weights are bundled in this repository.
