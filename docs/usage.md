# Usage

Run everything from the project folder, in the project's venv.

## 1. Prompt runs (number change and guideline fixes)
Run from the project folder, in the same venv as the notebooks:

```
python3 -m adswap creatives/Medicare_Ruth.mp4 "change the number to 1-800-555-0100"
python3 -m adswap creatives/Medicare_Ruth.mp4 "now add the number bar"          # builds on the latest version
python3 -m adswap creatives/Medicare_Ruth.mp4 "make it campaign ready" --from v1
```
Options: `--from vN|original` (default: latest version), `--fix-format` (30 fps / 1920x1080), `--yes` (don't ask),
`--plan-only` (check + plan, change nothing).

Every run:
1. **Checks** the creative (or the version it builds on) against the pay-per-call CTV creative guidelines.
2. **Reads the prompt** (rules, no AI model) and makes a **plan**: what you asked for, what must go with it
   (marked `+ added: ...`, e.g. a number change also re-voices the number and re-syncs the lips), TV loudness (always).
3. Lists everything else that is missing per the guidelines as **suggestions** (with what to ask for), then asks to proceed.
4. Runs **only** the needed notebooks (headless; the executed copies are kept in `workspace/<job>/runs/`).
5. **Checks the result** again and saves `output/<name>/<name>_vN.mp4` + a plain entry at the top of
   `output/<name>/CHANGELOG.md` (asked / done / added automatically / still missing / needs a look / status).

What it understands: a new number · "add the number bar" / "show the number from the start" · "add the paid
advertisement disclaimer" / "the government disclaimer" / `add a disclaimer "..."` / "add the disclaimers" · "say the
number one more time" / "mention it 4 times" · "fix the length" / "make it 119 seconds" · "fix the format" ·
"make it campaign ready". Also "on screen only / keep her voice", "no lip sync". Anything else is reported as not
understood / needs a person (sponsor, qualifiers, social CTAs ...).

Versions: the original is never changed. A follow-up prompt on the same creative builds on its latest version and
re-uses that version's check (no repeat of the swap / lip sync). Files are recognised by their content, so a renamed
copy, or a `_vN.mp4` file itself, continues the same history.

## 2. Edits from a plan file

For changes beyond the number workflow, and for test sets with several versions, describe the versions in a
plan file and run:

```bash
python3 -m adswap map creatives/<ad>.mp4                               # every piece of on-screen text, times, position
python3 -m adswap edit creatives/<ad>.mp4 plans/<plan>.json --plan-only  # show what will be made
python3 -m adswap edit creatives/<ad>.mp4 plans/<plan>.json --yes        # make every version
python3 -m adswap edit creatives/<ad>.mp4 plans/<plan>.json --only 2,7   # only some versions
```

- Every version is made from the same starting file (the original by default) and changes only its own edits.
- Same codec, profile, bitrate, frame rate, size, colour tags and frame count as the original. The sound is
  copied untouched (no loudness change) unless an inserted clip asks for its own sound or silence.
- Each version: `output/<name>/<name>_vN.mp4`, `<name>_vN_preview.jpg` (before | after), an entry in
  `CHANGELOG.md`, and `workspace/<job>/qa_report.md`. The whole plan: `output/<name>/<plan>_versions.md`.
- Checks on every version: same length / size / frame rate / codec, sound untouched, picture outside the edits
  unchanged, every edit present, added text readable (OCR), added text not covering other text (ad map).
- Ops: `restyle` / `move` (change an existing element's size, colour, font, words or place), `captions`
  (burned-in captions from the speech or a .srt), `add_text` (text / bar with exact size, colour, box, position or "over" an on-screen element, and
  times), `insert_clip` (replace a time range with a clip or picture, keeping the length), `remove` (erase an
  element - the text and the tag / box behind it - or a box of pixels, optionally only one colour) and
  `replace_text` (new words in the matched font, colour and size; longer text is made smaller / put on two lines).
- Removal fills: a still background is filled once (no flicker); a moving one frame by frame with LaMa
  (`pip3 install torch`; the 206 MB model downloads to `models/` on first use; uses the Mac GPU when it can),
  blended in so its edges match. Such versions are marked "check the removal by eye".
- A removal that fails its check (old text still readable, or the fill flickers) is not saved; the options are
  printed. `--keep-failed` saves it anyway to judge by eye.
- Full field list: `python3 -m adswap edit --help`. Example: `plans/examples/tubi_test.json` (field list: [plan format](plan-format.md)).

## 3. Batch testing
```
python3 -m adswap batch creatives/ --tests T0              # check + plan on every creative (~3 min each)
python3 -m adswap batch creatives/ --tests T1,T2,T3,T4     # bar, disclaimer strip, extra mention, length + format
python3 -m adswap batch creatives/ --tests T5,T6,T7        # number change (no lip sync), everything, follow-up chain
python3 -m adswap batch --resume batch_runs/<folder>       # continue after a stop (finished rows are skipped)
python3 -m adswap test-prompts --csv prompts.csv           # how well typed requests are understood
```
Every test starts from the original creative (except T7, a chain). Results go to `batch_runs/<time>/`:
`results.csv` (Runs tab of the test record sheet), `check_accuracy.csv` (Check accuracy tab), `review.md` (what to
watch in each output), `runs.jsonl`, `batch.log`. A batch never stops on a failure; a notebook cell that hangs is
stopped after 90 min (`--cell-timeout`).

## 4. Where things end up

| Path | What |
|---|---|
| `output/<name>/<name>_vN.mp4` | every finished version |
| `output/<name>/<name>_vN_preview.jpg` | before / after stills of each edit (plan-file edits) |
| `output/<name>/CHANGELOG.md` | plain-language history: asked, done, added automatically, still missing, needs a look |
| `output/<name>/<plan>_versions.md` | summary of a plan run (which file is which version) |
| `workspace/<job>/` | everything a run produced: executed notebooks, logs, QA reports |
| `batch_runs/<time>/` | batch results (csv, review list, log) |
| `logs/adswap.log` | one running log of everything |
