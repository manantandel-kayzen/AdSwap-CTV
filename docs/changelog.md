# Changelog

Development history of the framework (the per-creative change logs are in `output/<name>/CHANGELOG.md`).

## 0.5 - restyle, captions, smarter overlap check (Dec 2026)
- `restyle` (also `move`, `resize`, `recolor`): change size, colour, font, words or place of existing on-screen
  text; its own tag / box moves with it, or gets a new box / none. Growing in place stays clear of its neighbours.
- `captions`: burned-in captions from the ad's speech (reuses the audit's transcript, or the same speech engines) or a
  .srt file; short cards split at pauses / sentence ends; placed clear of other on-screen and added text.
- Overlap check now sees inside inserted clips: the original's text counts as hidden while a clip plays, and the
  clip's own text (e.g. an end card's heading and fine print) is read and checked against (the Tubi T8 issue).

## 0.4 - edits from plan files (Dec 2026)
- `adswap edit` + plan files: several versions from one creative, each changing only its own edits.
- Identical-encode mode: same codec / bitrate / frame rate / colour tags / frame count as the original, sound
  copied untouched; checks prove nothing changed outside the edit.
- Edits: `add_text` (exact size, colour, box, position or over an on-screen element, times), `insert_clip` (end card,
  length kept), `remove` (text + its tag / box; still background filled once, moving footage with LaMa or mirrored
  footage; colour-limited boxes), `replace_text` (matched font, colour, size; fits longer text).
- `adswap map`: every piece of on-screen text with times and position.
- Before/after previews; "check by eye" flag for AI fills; a failed removal is not saved (`--keep-failed`).
- First real test: Tubi guideline test, 8 versions, compared with a manual edit.

## 0.3 - AI request reader (built, waiting for an API key)
- `adswap/reader.py`: Claude reads any request into the fixed request form; code checks it (only known changes, the
  number must be in the prompt, values in range). Several versions from one prompt. Falls back to the rules reader.
- `adswap test-prompts --reader both`: 63 basic + 19 harder phrasings.

## 0.2 - batch testing (Dec 2026)
- `adswap batch` with tests T0-T7, results csv / review list for the test record sheet, `--resume`.
- Fixes from the first batches: number bar placement, disclaimer clash avoidance, fine-print OCR, end-card length
  rules, no-op runs no longer saved as versions, single font for the replaced number (typing animation), ElevenLabs
  format fallback.

## 0.1 - prompt-based command line
- `python3 -m adswap <creative> "<prompt>"`: check -> plan (asked + linked changes + loudness) -> confirm -> run only the
  needed notebooks -> check again -> `<name>_vN.mp4` + plain change log. Suggestions for everything else the
  guidelines say is missing.
- Pipeline notebooks 01-07: ingest, audit, conform, on-screen number swap, voice swap, lip sync, finish, QA + export.
