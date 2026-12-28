# AdSwap CTV

Edits pay-per-call CTV creatives automatically. AdSwap checks an ad against the CTV pay-per-call creative
guidelines, makes the change that was asked for (plus the changes that must go with it), and checks the result
again before saving it.

**What it can do today**

| | |
|---|---|
| **Number change** | new phone number on screen, in the presenter's voice (ElevenLabs) and on her lips (parked) |
| **Guideline fixes** | number bar from the first frame, disclaimers, extra spoken mention, exact 89 / 119 s + end card, 30 fps / 1080p, TV loudness |
| **Edits from a plan** | add text or a bar (any size, colour, position, timing), change on-screen text in the same look, restyle or move existing text, remove a tag or banner, burned-in captions, swap in an end card |
| **Test sets** | several versions from one creative in one run, each identical to the original except for its own edit (same codec, bitrate, frame rate, length, sound) |

Every run is saved as a new version (`output/<name>/<name>_vN.mp4`) with a before/after preview and a
plain-language change log. The original is never touched.

**First real test:** the Tubi guideline test, 8 versions (control, sponsor line 2x, CALL NOW -> "Call toll free to
learn more", urgency tag removed, BREAKING NEWS banner removed, new end card, AI-performer disclosure, all combined),
made in about 16 minutes and compared with a manual edit.

## Quick start

```bash
git clone https://github.com/manantandel-kayzen/AdSwap-CTV.git adswap-ctv
cd adswap-ctv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # + requirements-voice.txt for voice changes
brew install ffmpeg                        # if not installed
cp .env.example .env                       # add your ElevenLabs (and later Anthropic) key
```

Put a creative in `creatives/`, then (always from the project folder):

```bash
# number change + guideline fixes, from a plain request
python3 -m adswap creatives/my_ad.mp4 "change the number to 1-800-555-0100, no lip sync"
python3 -m adswap creatives/my_ad.mp4 "make it campaign ready" --plan-only

# edits from a plan file
python3 -m adswap map  creatives/my_ad.mp4                                    # all on-screen text, times, position
python3 -m adswap edit creatives/my_ad.mp4 plans/examples/tubi_test.json --plan-only
python3 -m adswap edit creatives/my_ad.mp4 plans/examples/tubi_test.json --yes

# batch testing
caffeinate -i python3 -m adswap batch creatives/ --tests T5,T3
```

## Project layout

```
adswap/        the tool: command line, request reader, planner, edit engine, checks, versioning
notebooks/     pipeline steps the command line runs (01 ingest ... 07 QA + export); also runnable by hand
config/        campaign.json (campaign settings), guidelines.json (guideline thresholds)
plans/         plan files for edits; examples/ has the Tubi test plan
docs/          setup, usage, plan format, pipeline, roadmap, changelog
creatives/     your input videos (not in git)
```

Created when you run it, and never committed: `workspace/` (jobs), `output/` (versions), `batch_runs/`, `logs/`,
`models/` (downloaded models).

## Docs

- [Setup](docs/setup.md): install, keys, Mac notes
- [Usage](docs/usage.md): prompt runs, versions, plan-file edits, batch testing, where outputs go
- [Plan format](docs/plan-format.md): every edit and field, with examples
- [Pipeline](docs/pipeline.md): what each notebook does, audit output, conform, finish, logging
- [Roadmap](docs/roadmap.md): what comes next
- [Changelog](docs/changelog.md): what has been built so far

## Working on it

- `main` is the version that works. Make changes on a branch and merge when tested:
  ```bash
  git checkout -b feature/captions
  # ... change, test ...
  git add -A && git commit -m "Add burned-in captions"
  git push -u origin feature/captions        # then open a pull request on GitHub
  ```
- Never commit keys (`.env`), creatives, or outputs; `.gitignore` already excludes them.
- After changing the prompt reader, run `python3 -m adswap test-prompts`. After changing the edit engine, run a
  plan with `--plan-only`, then on a short test creative.

## Status

Prototype; Mac (Apple Silicon) for now, moving to a cloud GPU later. Lip sync is parked. The AI request reader is
built and waits for an Anthropic API key. Until then prompts are read by a rules reader, and edits beyond the
number workflow are given as plan files.
