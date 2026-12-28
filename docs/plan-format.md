# Plan format

A plan file lists versions to make from one creative. Every version starts from the same file (the original unless
`"from": "vN"`) and changes only its own edits.

```json
{
  "from": "original",
  "versions": [
    {"label": "control", "edits": []},
    {"label": "bigger sponsor line",
     "edits": [{"op": "add_text", "text": "Sponsored by: example.com", "height_px": 40, "box": "solid dark",
                "position": {"over": "Sponsored by"}, "when": "all"}]},
    {"label": "no urgency tag", "edits": [{"op": "remove", "target": "ENDS FRIDAY 6PM"}]},
    {"label": "new call to action", "edits": [{"op": "replace_text", "target": "CALL NOW", "text": "Call toll free to learn more"}]},
    {"label": "new end card", "edits": [{"op": "insert_clip", "file": "creatives/endcard.mp4", "range": "1:24-end"}]},
    {"label": "bigger yellow CALL NOW", "edits": [{"op": "restyle", "target": "CALL NOW", "scale": 1.2, "color": "yellow"}]},
    {"label": "number moved up", "edits": [{"op": "move", "target": "1-888-672-0990", "position": {"dx": 0, "dy": -150}}]},
    {"label": "captions", "edits": [{"op": "captions"}]}
  ]
}
```

- Find the words to use for `over` / `target`: `python3 -m adswap map creatives/<ad>.mp4`.
- Times: `1:24`, `84`, `84.5`, `end`; ranges `0:56-1:20`, `1:22-end`.
- A version with a mistake (missing file, text not on screen) is skipped with the reason; the others still run.
- A version using an edit that is not supported yet is skipped as "can't do yet" (or made without it with
  `"allow_partial": true` at the top).

## Edits and fields
```
add_text   put text (optionally on a box) on screen
  text        the words; "@same" = the text of the element named in position.over (read by OCR - check the plan)
  height_px   height of the capital letters / digits in pixels on the 1080p picture (default 40)
  color       white | black | yellow | ... | "#RRGGBB"                          (default white)
  font        a font name, e.g. "Arial Bold", "Helvetica"                       (default Arial Bold)
  box         "none" | "solid dark" | "#RRGGBB" | {"color": "#111111", "opacity": 0.85, "padding_px": 14}
  box_width   "fit" (text + padding) | "full" (whole picture width) | pixels   (default fit; "over" = at least the element)
  position    top | bottom | center | top-left | ... | {"x": px, "y": px} (top-left of the box) |
              {"over": "words of an on-screen element"} (covers that element) ; margin_px (default 60) from the edge
  align       left | center | right (text inside the box; default center)
  when        "all" | ["0:00-0:13", "1:22-end", "56-80.5"] | "element" (whenever the "over" element is on screen)
remove      erase an on-screen element and fill in what is behind it
  target      words of the element as the map shows them ("ENDS FRIDAY 6PM", "BREAKING NEWS")
  box         instead of target: [x0, y0, x1, y1] pixels of an area to erase (needs range)
  only_color  with box: erase only pixels of this colour inside the box ("#06129C"), e.g. a banner peeking out
              from behind another graphic
  range       only at these times, e.g. "0:56-1:20" (default: whenever the element is on screen)
  what        graphic (the text and the tag / box behind it; default) | text (only the letters)
  fill        auto (default) | lama | opencv
replace_text  change on-screen text, in the same look (font, colour, size matched to the original)
  target      words of the old text as the map shows them ("CALL NOW")
  text        the new words
  fit         auto (default: smaller or two lines if it does not fit the space) | one_line
  case        as_written (default) | upper | lower
  color, font optional: override the matched colour / font
restyle     change how existing on-screen text looks or where it sits (aliases: move, resize, recolor)
  target      words of the element as the map shows them ("CALL NOW", "Sponsored by")
  height_px   new letter height, or scale: 1.5 (x the original)      (default: as it is)
  color, font new colour / font                                      (default: matched to the original)
  position    where to put it: {"dx": 0, "dy": -120} (move by) | {"x": px, "y": px} | top / bottom / ...
              (default: where it is)
  box         keep (default: the element keeps its own tag / box) | none | "solid dark" | {"color":..,"opacity":..}
  text        new words (default: the same words, read from the screen - check the plan)
  range       only at these times (default: whenever it shows)
captions    burned-in captions of what is said
  source      speech (default: from the ad's sound - reuses the audit's transcript) | a .srt file
  height_px   letter height (default 34) ; color (white) ; font (Arial Bold)
  box         behind the text (default: 65% see-through black) | none | "solid dark" | {...}
  max_chars   per line (default 32) ; lines per caption (default 2)
  position    bottom (default) | top ; margin_px (default 60) ; moved up / down automatically to stay
              clear of other on-screen text (avoid: false to keep the position exactly)
  case        as_written (default) | upper ; range: only at these times
insert_clip  replace a time range with a clip or picture (an end card), keeping the length
  file        path to a video or image
  range       "1:24-end" (or "84-89")
  audio       keep (the ad's own sound, default) | clip | silence
  fit         contain (whole clip visible, dark bars if needed; default) | cover (fill, crop edges)
```

## Examples
- `plans/examples/tubi_test.json` - the Tubi guideline test: control + 7 versions (sponsor 2x, CALL NOW text, remove
  urgency tag, remove news banner, new end card, AI disclosure, all combined).
- `plans/examples/disclosure_and_end_card.json` - a small two-version example.
- `plans/examples/restyle_and_captions.json` - restyle in place, move an element, captions from speech or a .srt.

## Checks that come with every edit
- Added / changed text is readable (OCR) and does not cover other text - including text inside an inserted end card
  (the original ad's text is treated as hidden while an inserted clip plays).
- Text made bigger in place stays inside the free space between its neighbours on the same line (noted if it can't).
- Captions are placed at the requested edge and moved up / down card by card to keep a clear margin from other
  on-screen text and from other added text.
