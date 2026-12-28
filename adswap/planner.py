"""Request + audit -> plan: what runs, what is added automatically (and why), what is only suggested.

Rules:
  - only what was asked is changed; everything else the audit found is listed as a suggestion
  - changes that belong together are added automatically ("added because ..."), so the ad never contradicts itself
  - TV loudness is always fixed; 30 fps / 1080p only with --fix-format (or "make it campaign ready")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import CHANGE_LABEL, CHECK_TO_CHANGE, STEP_TIME, dashed, hint, plain

STEP_ORDER = ["02b_conform", "02_audit", "03_video_detect", "04_video_replace", "05_audio_detect",
              "06_audio_replace", "06b_lipsync", "06c_finish", "07_qa_export"]
BAD = ("fail", "warn")


@dataclass
class Plan:
    items: list = field(default_factory=list)        # (change, reason)  reason: "requested" | "added: ..." | "always"
    skipped: list = field(default_factory=list)      # requested but nothing to do (with why)
    blockers: list = field(default_factory=list)     # can't do it
    notes: list = field(default_factory=list)        # warnings for the person
    suggestions: list = field(default_factory=list)  # (problem, hint)
    steps: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    seconds: int = 0

    def changes(self):
        return [c for c, _ in self.items]

    def has(self, c):
        return any(x == c or x.startswith(c + ":") for x in self.changes())


def _checks(score):
    return {c["id"]: c for c in score.get("checks", [])}


def _bad(chk, cid):
    return cid in chk and chk[cid]["status"] in BAD


def build(req, score, lineage=None, fix_format=False):
    """req: prompt.Request, score: the audit's scorecard.json, lineage: what earlier versions left (number, voice)."""
    lineage = lineage or {}
    chk = _checks(score)
    P = Plan()
    shown = [n["number"] for n in score.get("numbers_on_screen", [])]
    spoken = score.get("numbers_spoken") or []
    transcript_ok = chk.get("number_spoken", {}).get("status") != "not_checked"
    current = lineage.get("number") or (shown[0] if shown else (spoken[0]["digits"] if spoken else None))
    presenter = 0.0
    m = re.search(r"(\d+)%", chk.get("presenter", {}).get("measured", ""))
    if m: presenter = int(m.group(1)) / 100

    def add(c, why):
        if c not in P.changes():
            P.items.append((c, why))

    # ---- 1. what was asked ----
    asked = list(req.changes)
    if req.everything:                                   # campaign-ready: every automatic fix the audit found
        for cid, ch in CHECK_TO_CHANGE.items():
            if _bad(chk, cid) and ch not in ("master", "swap"):
                asked.append(ch)
        if req.new_number:
            asked.append("swap")
        fix_format = fix_format or any(_bad(chk, c) for c in ("fps", "resolution"))
    if fix_format and "format" not in asked:
        asked.append("format")
    for c in asked:
        if c == "disclaimer:missing":
            miss = [f"disclaimer:{k}" for k in ("not_government", "paid_ad") if _bad(chk, f"disclaimer_{k}")]
            if not miss:
                P.skipped.append("disclaimers: both are already there")
            for x in miss:
                add(x, "requested")
            continue
        add(c, "requested")

    # ---- 2. requested, but already fine ----
    for c in list(P.changes()):
        if c.startswith("disclaimer:") and c != "disclaimer:custom":
            k = c.split(":")[1]
            if chk.get(f"disclaimer_{k}", {}).get("status") == "pass" and not req.everything:
                P.items = [x for x in P.items if x[0] != c]
                P.skipped.append(f"{CHANGE_LABEL[c]}: already there ({chk[f'disclaimer_{k}']['measured']})")
        if c == "bar" and not _bad(chk, "number_first") and not _bad(chk, "number_coverage") and shown:
            P.items = [x for x in P.items if x[0] != c]
            P.skipped.append("number bar: the number is already on screen the whole ad")
        if c == "format" and not _bad(chk, "fps") and not _bad(chk, "resolution"):
            P.items = [x for x in P.items if x[0] != c]
            if "format" in req.changes: P.skipped.append("format: already 30 fps / 1920x1080")
        if c == "length" and not _bad(chk, "length") and not _bad(chk, "end_card") and not req.target_length:
            P.items = [x for x in P.items if x[0] != c]
            P.skipped.append("length: already 89/119 s with a 10-15 s end card")

    # ---- 3. linked changes (the ad must not contradict itself) ----
    new = req.new_number
    if new and current and new[-10:] == current[-10:] and "swap" in P.changes():
        P.items = [x for x in P.items if x[0] != "swap"]
        P.skipped.append(f"number change: the ad already uses {dashed(new)}")
        new = None
    if new and "swap" not in P.changes() and (P.has("bar") or P.has("mention") or P.has("disclaimer")):
        add("swap", f"added: the ad shows {dashed(current) if current else 'no number'}, you asked for {dashed(new)}")
    if "swap" in P.changes() and not new:
        P.blockers.append("number change: no new number given (e.g. \"change the number to 1-800-555-0100\")")
    if (P.has("bar") or P.has("disclaimer")) and not shown and "swap" not in P.changes():
        P.blockers.append("number bar / disclaimer strip: the ad has no number bar on screen to copy the style from "
                          "(a designed bar is not automated yet)")
    if "length" in P.changes() or "format" in P.changes():
        P.notes.append("the timeline / format changes first - every later step works on the new version")
    add("master", "always")

    # ---- 4. steps ----
    steps = []
    if "format" in P.changes() or "length" in P.changes():
        steps += ["02b_conform", "02_audit"]
        P.env["ADSWAP_CONFORM"] = ",".join(x for x in ("format", "length") if x in P.changes())
        if req.target_length:
            P.env["ADSWAP_TARGET_LENGTH"] = str(req.target_length)
    if "swap" in P.changes():
        screen = not req.voice_only
        voice = not req.screen_only
        if screen and shown:
            steps += ["03_video_detect", "04_video_replace"]
        elif screen and not shown:
            P.notes.append("number change: the number is not on screen anywhere - only the voice is changed")
        if voice and (spoken or not transcript_ok):
            steps += ["05_audio_detect", "06_audio_replace"]
            where = ", ".join(f"{int(s['start']) // 60}:{int(s['start']) % 60:02d}" for s in spoken[:4])
            if screen:
                P.items.insert(P.changes().index("swap") + 1,
                               ("voice", f"added: she says the number{' at ' + where if where else ''} - screen and voice must match"))
            if not req.no_lipsync and presenter >= 0.3:
                steps += ["06b_lipsync"]
                P.items.insert(P.changes().index("voice") + 1 if "voice" in P.changes() else len(P.items),
                               ("lips", f"added: the speaker is on camera ({presenter:.0%} of the ad) - lips must match the new number"))
        elif voice and transcript_ok and not spoken:
            P.notes.append("number change: the number is not spoken - only the screen is changed")
        if req.screen_only and spoken:
            P.notes.append("WARNING: the voice keeps the old number - viewers will hear a different number than they see")
        if req.voice_only and shown:
            P.notes.append("WARNING: the screen keeps the old number - viewers will see a different number than they hear")
        if req.no_lipsync and spoken and presenter >= 0.3:
            P.notes.append("WARNING: lip sync skipped - her lips will still say the old number")
        P.env["ADSWAP_NEW_NUMBER"] = dashed(new) if new else ""
    finish = []
    if P.has("bar"): finish.append("bar")
    for c in P.changes():
        if c.startswith("disclaimer:"): finish.append(c)
    if P.has("mention"):
        n = req.mentions
        if req.mentions_total:
            said = re.search(r"said (\d+)", chk.get("number_spoken", {}).get("measured", ""))
            n = max(1, req.mentions_total - int(said.group(1))) if said else 1
        finish.append(f"mention:{n}" if n else "mention")
        said = re.search(r"said (\d+)", chk.get("number_spoken", {}).get("measured", ""))
        if said:
            total = int(said.group(1)) + (n or 1)
            if total > 6:
                P.notes.append(f"WARNING: the number is already said {said.group(1)} times - with this it will be {total} "
                               f"(guideline: 3-6)")
        if not new and not lineage.get("voice_id") and not spoken and transcript_ok:
            P.notes.append("extra mention: the voice is cloned from her speech in this ad")
    if finish:
        if "03_video_detect" not in steps and (P.has("bar") or P.has("disclaimer")):
            steps.append("03_video_detect")
        steps.append("06c_finish")
        P.env["ADSWAP_FINISH"] = ",".join(finish)
        if req.disclaimer_text:
            P.env["ADSWAP_DISCLAIMER_TEXT"] = req.disclaimer_text
    steps.append("07_qa_export")
    P.steps = [s for s in STEP_ORDER if s in steps]
    if not new and current:
        P.env.setdefault("ADSWAP_NEW_NUMBER", dashed(current))       # the number the ad already uses
    if lineage.get("spoken_text") and not new:
        P.env["ADSWAP_SPOKEN_TEXT"] = lineage["spoken_text"]
    if lineage.get("voice_id") and not new:
        P.env["ADSWAP_ELEVEN_VOICE"] = lineage["voice_id"]
    P.seconds = sum(STEP_TIME[s] for s in P.steps) + STEP_TIME["01_ingest"] + STEP_TIME["02_audit"]   # + check of the result

    # ---- 5. suggestions: everything the audit found that this run does not fix ----
    fixed = set(P.changes())
    for c in score.get("checks", []):
        if c["status"] not in BAD:
            continue
        ch = CHECK_TO_CHANGE.get(c["id"])
        if ch and (ch in fixed or ch == "master"):
            continue
        if ch == "format" and not fix_format:
            P.suggestions.append((plain(c), 'run again with --fix-format, or ask: "fix the format"'))
            continue
        P.suggestions.append((plain(c), hint(c)))
    return P


def requested_nothing(req, P):
    """True if, after skipping what is already fine, nothing the person asked for is left to do."""
    return not any(c not in ("master",) for c in P.changes())
