# Pipeline

The command line runs these notebooks headless (only the ones a request needs). They live in `notebooks/` and can also be run by hand for debugging (each one switches to the project folder itself).

## Input
- `config/campaign.json` - the creative path, new number (with dashes), sponsor domain, disclaimer wording,
  target length (`"auto"` = nearest of 89 / 119 s), qualifiers, talent consent.
- `config/guidelines.json` - the guideline thresholds (from the CTV best-practices doc). Tune them here, not in code.
- Batch override: `ADSWAP_VIDEO=... ADSWAP_NEW_NUMBER=...` environment variables.
Later this input will come from a prompt / form; the notebooks only read it through `adswap/config.py`.

## Run order
| # | Notebook | What it does |
|---|---|---|
| 01 | `01_ingest` | creates the job from the creative + campaign: metadata, audio, scenes, sampled frames |
| 02 | `02_audit` | **checks every guideline** -> scorecard, verdict, fix plan, HTML report. Changes nothing |
| 02b | `02b_conform` | fixes from the audit's fix plan that change the timeline: 30 fps, 1920x1080, exact 89/119 s + end card 10-15 s (planned together). Then **run `02_audit` again** |
| 03 | `03_video_detect` | finds + tracks the phone number on screen |
| 04 | `04_video_replace` | replaces it on screen (new number from `config/campaign.json`) |
| 05 | `05_audio_detect` | finds the spoken number + voice profile |
| 06 | `06_audio_replace` | replaces it in the voice (presenter: voice bake-off, her rhythm) |
| 06b | `06b_lipsync` | lip sync for an on-camera presenter (Mac or Kaggle 2x T4) |
| 06c | `06c_finish` | overlay + voice items of the fix plan: **copies the ad's own number bar** where the number is missing, disclaimer strip under the bar, extra "Call <number> now." on the end card in the presenter's voice |
| 07 | `07_qa_export` | **mastering** (-16 LUFS, range < 5 LU, true peak <= -1 dBTP) + final QA + export |

Each notebook picks up the most recent job (or `ADSWAP_JOB=job_...`). Run by hand, 02b and 06c follow the audit's fix plan; from the command line they do only what was asked.

## Audit output (`workspace/<job>/audit/`)
- `audit_report.html` - open in a browser: verdict, timeline, every check with evidence (timestamps) and fix
- `scorecard.json` - all checks, machine-readable
- `fix_plan.json` - what the next stages change automatically (`auto`), what needs a person (`review`),
  what needs a rebuild (`reject`), grouped by stage: conform / number_swap / overlay / voice / master
- `timeline.png`, `audit_report.md`, `ocr.json` + `transcript.json` (caches: re-runs are fast)

Verdicts: **CAMPAIGN READY** · **AUTO-FIXABLE** · **NEEDS REVIEW** · **REJECT** (e.g. blurred pillarbox = re-wrapped vertical video).

## Conform (02b) - how length is fixed
The exact length is a hard rule, the end card's 10-15 s comes next. Time is taken, in this order, from: pauses that
contain a scene cut (the edit hides in the cut) -> pauses where nothing moves -> a uniform speed change of max 2 %
(pitch kept) -> a shorter end-card extension. Speech is never cut; a long pause keeps at least 40 % of its length.
If it still does not fit, the job is marked needs_review. The original stays in `input/`; the conformed video
(`input/conformed.mov`) becomes the job's source and audio, scenes and frames are re-made from it.

## Finish (06c) - number bar, disclaimer, extra mention
- **Number bar:** the ad's own bar is found (the box around the number that stays the same across scenes), its
  see-through look is measured from a frame just before and just after it appears, and it is drawn where the number
  is missing (live picture behind it, same transparency; text and lines copied from a frame showing the full new
  number). While the ad types the number in, the full number is shown. If the ad has no usable bar it is copied opaque.
  If the added bar would cover other on-screen text (e.g. a name super), the job is flagged for review.
- **Disclaimer strip:** only when a disclaimer check fails. Wording from `config/campaign.json` `disclaimers`;
  under the bar (above it if no room), same colour, white text >= 40 px; never on the end card.
- **Extra spoken mention:** only when the number is said too few times. ElevenLabs voice from 06 (or `EXTRA_LINE_WAV`),
  0.5 s into the end card and never over her own speech, level-matched, the rest ducked 6 dB.
- Outputs `video/overlay_video.mp4` and `audio/audio_final.wav`; 07 picks them up automatically.

## Logging
- `workspace/<job>/logs/<notebook>.log` - everything a notebook printed, every step with its duration,
  every warning, and the full traceback of any error (also still shown in the notebook)
- `logs/adswap.log` - one running log across all notebooks and jobs
- the first lines of each run record the library versions (to reproduce a run)

## Plan-file edits (no notebooks)

`python3 -m adswap edit` does not use the notebooks: `adswap/render.py` decodes the video once in its own YUV format,
applies the edits frame by frame, encodes with the original's settings and runs the checks. Removals and text
replacement are in `adswap/fill.py`, the on-screen text map in `adswap/admap.py`.
