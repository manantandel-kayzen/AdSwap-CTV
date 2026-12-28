# AdSwap CTV

Edits pay-per-call CTV creatives automatically. It checks an ad against the CTV pay-per-call creative guidelines,
makes the change that was asked for (and the changes that must go with it), and checks the result again.

- **Number change:** new phone number on screen, in the presenter's voice and on her lips.
- **Guideline fixes:** number bar, disclaimers, extra spoken mention, exact length / end card, 30 fps / 1080p,
  TV loudness.
- **Edits from a plan:** add text or a bar (any size, colour, position, timing), change on-screen text, remove a tag
  or banner, swap in an end card - one or many versions at once, each identical to the original except for its edit.

Every run is saved as a new version (`output/<name>/<name>_vN.mp4`) with a before/after preview and a plain-language
change log. The original is never touched.

## Quick start

```bash
git clone <repo> adswap-ctv && cd adswap-ctv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # + requirements-voice.txt for voice changes
brew install ffmpeg                      # if not installed
cp .env.example .env                     # add your ElevenLabs (and later Anthropic) key

# put a creative in creatives/, then:
python3 -m adswap creatives/my_ad.mp4 "change the number to 1-800-555-0100, no lip sync"
python3 -m adswap map  creatives/my_ad.mp4                                   # all on-screen text
python3 -m adswap edit creatives/my_ad.mp4 plans/examples/tubi_test.json --plan-only
```

Always run from the project folder.

## Layout

```
adswap/        the tool (command line, planner, edit engine, checks, versioning)
notebooks/     the pipeline steps the command line runs (01 ingest ... 07 QA + export); also runnable by hand
config/        campaign.json (campaign settings), guidelines.json (guideline thresholds)
plans/         plan files for edits (examples/ has the Tubi test plan)
docs/          setup, usage, pipeline, plan format, roadmap, changelog
creatives/     your input videos (not in git)
workspace/ output/ batch_runs/ logs/ models/   created when you run it (not in git)
```

## Docs

- [Setup](docs/setup.md) - install, keys, Mac notes
- [Usage](docs/usage.md) - prompt runs, versions, batch testing, plan-file edits, ad map
- [Plan format](docs/plan-format.md) - every edit and field, with examples
- [Pipeline](docs/pipeline.md) - what each notebook does, audit output, conform, finish, logging
- [Roadmap](docs/roadmap.md) - what comes next
- [Changelog](docs/changelog.md) - what has been built so far

## Status

Prototype, Mac (Apple Silicon) only for now; moving to a cloud GPU later. Lip sync is parked. The AI request reader
is built and waits for an Anthropic API key; without it, prompts are read by the rules reader and edits beyond the
number workflow are given as plan files.
