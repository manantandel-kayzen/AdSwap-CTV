"""Plan files: what to make, as data. (Later the AI reader writes these from a prompt.)

    {
      "from": "original",                       # optional: original (default) | vN
      "versions": [
        {"label": "control", "edits": []},
        {"label": "AI disclosure",
         "edits": [{"op": "add_text", "text": "This advertisement contains an AI-generated performer",
                    "height_px": 40, "color": "white", "box": "solid dark", "position": "top",
                    "when": ["0:00-0:13", "1:22-end"]}]}
      ]
    }

Every version is made from the same starting file, changes only what its edits say, and is encoded with the
same settings as the original (no loudness change). See PLAN_HELP for every field.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

OPS_NOW = {"add_text", "insert_clip", "remove", "remove_text", "replace_text", "restyle", "move", "resize",
           "recolor", "recolour", "captions"}
OPS_LATER = {"change_voice": "changing spoken words (later)"}
POSITIONS = {"top", "bottom", "center", "top-left", "top-right", "bottom-left", "bottom-right", "left", "right"}
COLORS = {"white": "#FFFFFF", "black": "#000000", "yellow": "#FFD200", "red": "#D62828", "dark": "#111111",
          "grey": "#808080", "gray": "#808080", "navy": "#0B1F3A", "blue": "#1F4E9A", "green": "#1E8E3E"}

PLAN_HELP = """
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
"""


class PlanError(ValueError):
    pass


def parse_time(s, duration):
    """'1:24' | '84' | '84.5' | '0:56.5' | 'end' | 'start' -> seconds"""
    s = str(s).strip().lower()
    if s in ("end", "the end"):
        return float(duration)
    if s in ("start", "0"):
        return 0.0
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(\d+):(\d{1,2}(?:\.\d+)?)", s)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    raise PlanError(f"can't read the time '{s}' (use 1:24, 84, 84.5 or end)")


def parse_range(s, duration):
    parts = re.split(r"\s*(?:-|–|—|to)\s*", str(s).strip(), maxsplit=1) if not str(s).startswith("-") else None
    if not parts or len(parts) != 2:
        raise PlanError(f"can't read the time range '{s}' (use 0:56-1:20 or 1:22-end)")
    a, b = parse_time(parts[0], duration), parse_time(parts[1], duration)
    if b <= a:
        raise PlanError(f"time range '{s}' ends before it starts")
    if a >= duration - 1e-6:
        raise PlanError(f"time range '{s}' starts after the ad ends ({fmt_t(duration)})")
    return a, min(b, float(duration))


def fmt_t(t):
    m, s = divmod(round(float(t), 1), 60)
    return f"{int(m)}:{int(s):02d}" if abs(s - round(s)) < 0.05 else f"{int(m)}:{s:04.1f}"


def color(c, what="color"):
    if c is None:
        return None
    c = str(c).strip().lower()
    c = COLORS.get(c, c).lower()
    if not re.fullmatch(r"#[0-9a-f]{6}", c):
        raise PlanError(f"{what} '{c}' not understood (use white, black, ... or #RRGGBB)")
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


@dataclass
class Edit:
    op: str
    spec: dict
    text: str | None = None
    height_px: int = 40
    color: tuple = (255, 255, 255)
    font: str = "Arial Bold"
    box: dict | None = None             # {"color": (r,g,b), "opacity": 0-1, "padding_px": n}
    box_width: object = "fit"
    position: object = "bottom"
    margin_px: int = 60
    align: str = "center"
    when: list = field(default_factory=list)   # [(t0, t1)] ; resolved "element" later
    when_element: bool = False
    over: str | None = None
    target: str | None = None
    rbox: list | None = None
    only_color: tuple | None = None
    what: str = "graphic"
    fill: str = "auto"
    fit_mode: str = "auto"
    case: str = "as_written"
    color_override: tuple | None = None
    font_override: str | None = None
    scale: float | None = None
    move: dict | None = None                 # {"dx","dy"} | {"x","y"} | {"named": "top"}
    box_mode: str = "keep"                   # keep | none | new
    source: str = "speech"
    max_chars: int = 32
    max_lines: int = 2
    avoid: bool = True
    file: str | None = None
    range: tuple | None = None
    audio: str = "keep"
    fit: str = "contain"
    height_px_set: bool = False

    def describe(self):
        if self.op == "add_text":
            where = (f"over \"{self.over}\"" if self.over else
                     f"at x={self.position['x']}, y={self.position['y']}" if isinstance(self.position, dict) else
                     f"{self.position}")
            if not self.box:
                box = "no box"
            else:
                op_ = self.box["opacity"]
                look = "solid" if op_ >= 0.99 else str(int(op_ * 100)) + "% see-through"
                hexc = "#" + "".join("%02X" % v for v in self.box["color"])
                box = f"on a {look} {hexc} box" + (", full width" if self.box_width == "full" else "")
            when = ("whenever that element is on screen" if self.when_element else
                    ", ".join(f"{fmt_t(a)}-{fmt_t(b)}" for a, b in self.when))
            txt = "(the element's own text)" if self.text == "@same" else f"\"{self.text}\""
            return f"Add text {txt}, {self.height_px} px tall, #{''.join(f'{v:02X}' for v in self.color)}, {box}, {where}, {when}"
        if self.op == "remove":
            what = f"\"{self.target}\"" + (" (letters only)" if self.what == "text" else " (text + its graphic)") \
                if self.target else f"the area x{self.rbox[0]}-{self.rbox[2]}, y{self.rbox[1]}-{self.rbox[3]}"
            when = f", {fmt_t(self.range[0])}-{fmt_t(self.range[1])}" if self.range else ", whenever it shows"
            col = f", only #{''.join(f'{v:02X}' for v in self.only_color)} pixels" if self.only_color else ""
            return f"Remove {what}{col}{when}" + (f" [fill: {self.fill}]" if self.fill != "auto" else "")
        if self.op == "replace_text":
            return (f"Replace \"{self.target}\" with \"{self.text}\" in the same look"
                    + (f", {fmt_t(self.range[0])}-{fmt_t(self.range[1])}" if self.range else ""))
        if self.op == "restyle":
            ch = []
            if self.text: ch.append(f"text \"{self.text}\"")
            if self.height_px_set: ch.append(f"{self.height_px} px")
            if self.scale: ch.append(f"x{self.scale:g} size")
            if self.color_override: ch.append("#" + "".join(f"{v:02X}" for v in self.color_override))
            if self.font_override: ch.append(f"font {self.font_override}")
            if self.move: ch.append("moved " + ", ".join(f"{k} {v}" for k, v in self.move.items()))
            if self.box_mode != "keep": ch.append("box " + ("removed" if self.box_mode == "none" else "changed"))
            return f"Restyle \"{self.target}\": " + (", ".join(ch) or "no change given") + \
                (f", {fmt_t(self.range[0])}-{fmt_t(self.range[1])}" if self.range else "")
        if self.op == "captions":
            src = "from the ad's speech" if self.source == "speech" else f"from {Path(self.source).name}"
            when = f", {fmt_t(self.range[0])}-{fmt_t(self.range[1])}" if self.range else ""
            return (f"Captions {src}, {self.height_px} px #{''.join(f'{v:02X}' for v in self.color)}, "
                    f"{'no box' if not self.box else 'on a box'}, {self.position}{when}")
        if self.op == "insert_clip":
            return (f"Replace {fmt_t(self.range[0])}-{fmt_t(self.range[1])} with {Path(self.file).name} "
                    f"({self.fit}; sound: {self.audio})")
        return self.op


@dataclass
class Version:
    label: str
    edits: list
    unsupported: list = field(default_factory=list)   # (op, why)
    problem: str | None = None                        # a mistake in this version (the others still run)

    @property
    def control(self):
        return not self.edits and not self.unsupported and not self.problem


@dataclass
class Plan:
    source: Path
    base: str
    versions: list
    notes: list = field(default_factory=list)


def _edit(e, duration, root):
    if not isinstance(e, dict) or "op" not in e:
        raise PlanError(f"each edit needs an \"op\": {e!r}")
    op = str(e["op"]).strip().lower()
    E = Edit(op=op, spec=e)
    if op == "add_text":
        E.text = e.get("text")
        pos = e.get("position", "bottom")
        if isinstance(pos, dict) and "over" in pos:
            E.over = str(pos["over"]).strip()
        elif isinstance(pos, dict):
            if not {"x", "y"} <= set(pos):
                raise PlanError("position as a dict needs x and y (pixels), or \"over\"")
            E.position = {"x": int(pos["x"]), "y": int(pos["y"])}
        elif str(pos).lower() in POSITIONS:
            E.position = str(pos).lower()
        else:
            raise PlanError(f"position '{pos}' not understood ({', '.join(sorted(POSITIONS))}, x/y or over)")
        if not E.text:
            raise PlanError("add_text needs \"text\"")
        if E.text == "@same" and not E.over:
            raise PlanError("text \"@same\" needs position {\"over\": ...}")
        E.height_px = int(e.get("height_px", 40))
        if not 10 <= E.height_px <= 300:
            raise PlanError(f"height_px {E.height_px} out of range (10-300)")
        E.color = color(e.get("color", "white"))
        E.font = e.get("font", "Arial Bold")
        b = e.get("box", "none")
        if b in (None, "none", False):
            E.box = None
        elif isinstance(b, str) and b.lower().startswith("solid"):
            E.box = {"color": color(b.split(None, 1)[1] if " " in b else "dark", "box colour"), "opacity": 1.0,
                     "padding_px": int(e.get("padding_px", max(8, E.height_px // 3)))}
        elif isinstance(b, str):
            E.box = {"color": color(b, "box colour"), "opacity": 1.0, "padding_px": int(e.get("padding_px", max(8, E.height_px // 3)))}
        elif isinstance(b, dict):
            E.box = {"color": color(b.get("color", "dark"), "box colour"), "opacity": float(b.get("opacity", 1.0)),
                     "padding_px": int(b.get("padding_px", max(8, E.height_px // 3)))}
            if not 0 < E.box["opacity"] <= 1:
                raise PlanError("box opacity must be between 0 and 1")
        else:
            raise PlanError(f"box '{b}' not understood")
        E.box_width = e.get("box_width", "fit")
        if E.box_width not in ("fit", "full") and not isinstance(E.box_width, int):
            raise PlanError("box_width: fit | full | pixels")
        E.margin_px = int(e.get("margin_px", 60))
        E.align = e.get("align", "center")
        if E.align not in ("left", "center", "right"):
            raise PlanError("align: left | center | right")
        w = e.get("when", "all")
        if w == "all":
            E.when = [(0.0, float(duration))]
        elif w == "element":
            if not E.over:
                raise PlanError("when \"element\" needs position {\"over\": ...}")
            E.when_element = True
        else:
            ws = [w] if isinstance(w, str) else list(w)
            E.when = sorted(parse_range(x, duration) for x in ws)
    elif op in ("remove", "remove_text"):
        E.op = "remove"
        E.target = (e.get("target") or "").strip() or None
        E.rbox = e.get("box")
        if not E.target and not E.rbox:
            raise PlanError("remove needs \"target\" (words on screen) or \"box\" [x0, y0, x1, y1]")
        if E.rbox is not None:
            if not (isinstance(E.rbox, list) and len(E.rbox) == 4 and E.rbox[2] > E.rbox[0] and E.rbox[3] > E.rbox[1]):
                raise PlanError("box must be [x0, y0, x1, y1] in pixels")
            E.rbox = [int(v) for v in E.rbox]
            if not e.get("range"):
                raise PlanError("remove with a box needs \"range\"")
        if e.get("range"):
            E.range = parse_range(e["range"], duration)
        if e.get("only_color"):
            if E.rbox is None:
                raise PlanError("only_color goes with a box")
            E.only_color = color(e["only_color"], "only_color")
        E.what = "text" if op == "remove_text" else e.get("what", "graphic")
        if E.what not in ("graphic", "text"):
            raise PlanError("what: graphic | text")
        E.fill = {"opencv": "telea"}.get(e.get("fill", "auto"), e.get("fill", "auto"))
        if E.fill not in ("auto", "lama", "telea"):
            raise PlanError("fill: auto | lama | opencv")
    elif op == "replace_text":
        E.target = (e.get("target") or "").strip()
        E.text = (e.get("text") or "").strip()
        if not E.target or not E.text:
            raise PlanError("replace_text needs \"target\" (the old words) and \"text\" (the new words)")
        if e.get("range"):
            E.range = parse_range(e["range"], duration)
        E.fit_mode = e.get("fit", "auto")
        if E.fit_mode not in ("auto", "one_line"):
            raise PlanError("fit: auto | one_line")
        E.case = e.get("case", "as_written")
        if E.case not in ("as_written", "upper", "lower"):
            raise PlanError("case: as_written | upper | lower")
        E.text = E.text.upper() if E.case == "upper" else E.text.lower() if E.case == "lower" else E.text
        E.color_override = color(e["color"]) if e.get("color") else None
        E.font_override = e.get("font")
        E.fill = "auto"
    elif op in ("restyle", "move", "resize", "recolor", "recolour"):
        E.op = "restyle"
        E.target = (e.get("target") or "").strip()
        if not E.target:
            raise PlanError("restyle needs \"target\" (words of the element as the map shows them)")
        E.text = (e.get("text") or "").strip() or None
        if "height_px" in e:
            E.height_px, E.height_px_set = int(e["height_px"]), True
            if not 8 <= E.height_px <= 300:
                raise PlanError("height_px out of range (8-300)")
        if "scale" in e:
            E.scale = float(e["scale"])
            if not 0.3 <= E.scale <= 4:
                raise PlanError("scale out of range (0.3-4)")
        E.color_override = color(e["color"]) if e.get("color") else None
        E.font_override = e.get("font")
        pos = e.get("position")
        if isinstance(pos, dict) and ({"dx", "dy"} & set(pos)):
            E.move = {"dx": int(pos.get("dx", 0)), "dy": int(pos.get("dy", 0))}
        elif isinstance(pos, dict) and {"x", "y"} <= set(pos):
            E.move = {"x": int(pos["x"]), "y": int(pos["y"])}
        elif isinstance(pos, str) and pos.lower() in POSITIONS:
            E.move = {"named": pos.lower()}
        elif pos is not None:
            raise PlanError("restyle position: {\"dx\":..,\"dy\":..} | {\"x\":..,\"y\":..} | top / bottom / ...")
        E.margin_px = int(e.get("margin_px", 60))
        b = e.get("box", "keep")
        if b in ("keep", None):
            E.box_mode = "keep"
        elif b in ("none", False):
            E.box_mode, E.box = "none", None
        else:
            E.box_mode = "new"
            if isinstance(b, str) and b.lower().startswith("solid"):
                E.box = {"color": color(b.split(None, 1)[1] if " " in b else "dark", "box colour"), "opacity": 1.0}
            elif isinstance(b, str):
                E.box = {"color": color(b, "box colour"), "opacity": 1.0}
            else:
                E.box = {"color": color(b.get("color", "dark"), "box colour"), "opacity": float(b.get("opacity", 1.0))}
            E.box["padding_px"] = int(e.get("padding_px", 12))
        if e.get("range"):
            E.range = parse_range(e["range"], duration)
        if not (E.text or E.height_px_set or E.scale or E.color_override or E.font_override or E.move or E.box_mode != "keep"):
            raise PlanError("restyle: say what to change (height_px / scale, color, font, position, box or text)")
        E.fill = "auto"
    elif op == "captions":
        E.source = e.get("source", "speech")
        if E.source != "speech":
            p = Path(E.source)
            if not p.is_absolute():
                p = (root / p) if (root / p).exists() else Path.cwd() / p
            if not p.exists():
                raise PlanError(f"captions: file not found: {E.source}")
            E.source = str(p)
        E.height_px = int(e.get("height_px", 34))
        E.color = color(e.get("color", "white"))
        E.font = e.get("font", "Arial Bold")
        b = e.get("box", {"color": "#000000", "opacity": 0.65})
        if b in (None, "none", False):
            E.box = None
        elif isinstance(b, str):
            E.box = {"color": color(b.split(None, 1)[1] if b.lower().startswith("solid ") else ("dark" if b.lower() == "solid" else b), "box colour"),
                     "opacity": 1.0, "padding_px": int(e.get("padding_px", 10))}
        else:
            E.box = {"color": color(b.get("color", "#000000"), "box colour"), "opacity": float(b.get("opacity", 0.65)),
                     "padding_px": int(b.get("padding_px", e.get("padding_px", 10)))}
        E.max_chars = int(e.get("max_chars", 32))
        E.max_lines = int(e.get("lines", 2))
        E.position = str(e.get("position", "bottom")).lower()
        if E.position not in ("bottom", "top"):
            raise PlanError("captions position: bottom | top")
        E.margin_px = int(e.get("margin_px", 60))
        E.avoid = bool(e.get("avoid", True))
        E.case = e.get("case", "as_written")
        if e.get("range"):
            E.range = parse_range(e["range"], duration)
    elif op == "insert_clip":
        f = e.get("file")
        if not f:
            raise PlanError("insert_clip needs \"file\"")
        p = Path(f)
        if not p.is_absolute():
            p = (root / p) if (root / p).exists() else Path.cwd() / p
        if not p.exists():
            raise PlanError(f"insert_clip: file not found: {f}")
        E.file = str(p)
        E.range = parse_range(e.get("range", ""), duration)
        E.audio = e.get("audio", "keep")
        if E.audio not in ("keep", "clip", "silence"):
            raise PlanError("insert_clip audio: keep | clip | silence")
        E.fit = e.get("fit", "contain")
        if E.fit not in ("contain", "cover"):
            raise PlanError("insert_clip fit: contain | cover")
    return E


def load(plan_path, source, duration):
    """plan file (or dict) -> Plan. Raises PlanError with a plain message."""
    if isinstance(plan_path, dict):
        data, root = plan_path, Path.cwd()
    else:
        p = Path(plan_path)
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise PlanError(f"{p.name} is not valid JSON: line {e.lineno}, column {e.colno}: {e.msg}")
        root = p.parent
    if "versions" not in data:
        data = {"versions": [data]} if "edits" in data else {"versions": [{"label": "version 1", "edits": data.get("edits", [])}]}
    vs = []
    for i, v in enumerate(data["versions"], 1):
        label = str(v.get("label") or f"version {i}")
        edits, unsupported, problem = [], [], None
        for e in v.get("edits", []):
            op = str(e.get("op", "")).lower() if isinstance(e, dict) else ""
            if op in OPS_LATER:
                unsupported.append((op, OPS_LATER[op]))
                continue
            if op not in OPS_NOW:
                problem = problem or f"unknown op '{op}' (can do: {', '.join(sorted(OPS_NOW))})"
                continue
            try:
                edits.append(_edit(e, duration, root))
            except PlanError as err:
                problem = problem or str(err)
        ins = [e for e in edits if e.op == "insert_clip"]
        for a in range(len(ins)):
            for b in range(a + 1, len(ins)):
                if ins[a].range[0] < ins[b].range[1] and ins[b].range[0] < ins[a].range[1]:
                    problem = problem or "two insert_clip ranges overlap"
        vs.append(Version(label=label, edits=edits, unsupported=unsupported, problem=problem))
    if not vs:
        raise PlanError("the plan has no versions")
    return Plan(source=Path(source), base=str(data.get("from", "original")), versions=vs)
