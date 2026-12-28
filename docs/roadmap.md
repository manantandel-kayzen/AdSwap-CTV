# Roadmap

Goal: any **minor** edit a pay-per-call ad needs (the kind of change in the Tubi test) from a plain request, with the
number swap (screen + voice) at the core. Big creative changes stay with an editor.

## Next

1. **AI request reader live** (`adswap/reader.py`, built; needs `ANTHROPIC_API_KEY`): any message -> plan file, shown
   for confirmation. Then plan-file edits no longer need hand-written JSON.
2. **AI preview review**: the before/after previews are sent to Claude to flag what a person would notice (overlaps,
   smudges) before anyone opens the file.
3. ~~Clash check inside inserted clips~~ (done in 0.5)
4. **More minor edits**:
   - ~~move / resize / restyle an existing element~~ (done in 0.5)
   - ~~burned-in captions~~ (done in 0.5)
   - change any spoken word or line (generalise the number re-voice)
   - add / remove a spoken line, music level
   - 9:16 / 1:1 versions
   - cut / reorder a scene
5. **Ad map v2**: scenes, transcript with word timings, people / faces, so requests can say "the second scene" or
   "when she says today".

## Later (cloud GPU)

- Lip sync (parked), removing people / objects, background changes.
- Batch / queue service; Slack channel as the front end once the framework runs in the cloud.

## Known limits

- Removal over moving footage is AI-filled: always check by eye before use.
- Mac memory limits long batches; run one creative at a time or resume (`--resume`).
