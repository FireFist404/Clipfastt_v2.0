# AI-Assisted NLE Timeline Prompt Template

Use this prompt with **any multimodal AI** (Gemini, Claude, ChatGPT, etc.) after running Clipfastt v2.0.

## What to Attach
1. `<slug>_v4max_<preset>_top25_for_ai.txt` (or paste its contents)
2. `<slug>_v4max_<preset>_top_clips/top_clips_page_0001.jpg` (optional overview)
3. The Stage 1 `v4` contact sheet JPG(s) for the 3–8 clips you want in your edit

## Copy-Paste Prompt

```text
You are a senior short-form video editor working in Adobe After Effects / Premiere Pro / DaVinci Resolve (60fps, 9:16 vertical).

I am providing:
1. A Clipfastt v2.0 v4max AI Edit Brief (ranked highlights, SMPTE timecodes, 60fps frames, and ±2s cut windows).
2. Continuous v4 contact sheets (0.50s intervals + ±0.25s around action peaks) for the selected source clips.

Build a complete, frame-accurate 60fps edit sheet for a [25–35s] vertical edit with the following style:
- Target NLE: [Adobe After Effects / Premiere Pro / DaVinci Resolve]
- Vibe / Pacing: [e.g., high-contrast anime hype montage / snappy gaming breakdown / clean trailer]
- Music / BPM: [e.g., 140 BPM phonk / upbeat track with drop at 00:08.50]

Deliver:
1. **Master Cut Table**: Sequence #, Source Clip, Source In/Out (MM:SS.cc & 60fps frames), Timeline In/Out, Visual Action (grounded strictly in what is visible on the v4 contact sheets), and Exact Cut Rationale.
2. **NLE Polish Layer**: Time-remapping / speed ramps (e.g., 200% build -> 40% impact), keyframe camera punch-ins, impact flashes, motion blur, and transition cues.
3. **Audio & SFX Cue Sheet**: Riser, whoosh, hit-stop impact, and beat-drop sync timestamps.
4. **Hook & Retention Notes**: Exact first 1.5 seconds visual hook + closing loop/CTA frame.

Rules:
- Never invent frames not visible on the v4 contact sheets.
- Respect exact lead-in and follow-through frames so cuts never clip into menus or dead air.
```
