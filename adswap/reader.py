"""Prompt -> request(s), read by an AI model (Claude), checked by code.

    from adswap.reader import read
    r = read("change the number to 1-800-555-0100 and add the bar", summary=None)
    r.versions      -> [Request(changes=["swap", "bar"], new_number="18005550100", ...)]
    r.understood_as -> ["Change the number to 1-800-555-0100 on screen and in the voice, and add the number bar."]
    r.cannot_do     -> [("remove the BREAKING NEWS banner", "removing elements is not supported yet")]
    r.questions     -> ["Which number should it change to?"]

The model only fills in a fixed form (the same Request the rules reader makes), so the planner and every step
after it are unchanged. Code then checks the form: only known changes, the new number must be one written in the
prompt, values in range. Anything the model gets wrong in a way code can catch is dropped and reported.

Which reader:  ADSWAP_READER=ai (default when ANTHROPIC_API_KEY is set) | rules
Model:         ADSWAP_AI_MODEL (default claude-sonnet-5-6)
In ai mode the rules reader also runs and every disagreement is logged to logs/reader_compare.jsonl.
If the API fails, the rules reader is used and the output says so.
"""
from __future__ import annotations

import json
import os
import ssl
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .prompt import Request, find_numbers, parse

MODEL = os.environ.get("ADSWAP_AI_MODEL", "claude-sonnet-5-6")
API_URL = "https://api.anthropic.com/v1/messages"
CHANGES = ["swap", "bar", "disclaimer:paid_ad", "disclaimer:not_government", "disclaimer:custom",
           "disclaimer:missing", "mention", "length", "format"]
MAX_VERSIONS = 8


@dataclass
class Reading:
    prompt: str
    versions: list = field(default_factory=list)       # [Request]
    labels: list = field(default_factory=list)         # short name per version
    understood_as: list = field(default_factory=list)  # one plain sentence per version
    cannot_do: list = field(default_factory=list)      # [(what, why)]
    warnings: list = field(default_factory=list)
    questions: list = field(default_factory=list)      # must be answered before anything runs
    source: str = "rules"                              # ai | rules | rules (ai failed: ...)
    dropped: list = field(default_factory=list)        # what code removed from the model's answer, and why
    disagreements: list = field(default_factory=list)  # ai vs rules (first version only)
    seconds: float = 0.0

    def ok(self):
        return bool(self.versions) and not self.questions


# ----------------------------------------------------------------------------------------------- the instructions
SYSTEM = """You read requests for AdSwap CTV, a tool that edits pay-per-call insurance TV ads (CTV creatives).
Turn the request into the fixed form (the edit_request tool). You never edit anything yourself.

WHAT THE TOOL CAN DO (the only allowed "changes"):
- swap: change the phone number to a new one. It changes the number everywhere it appears on screen, in the
  presenter's voice and on the lips (lip sync), so one "swap" covers all of that. Options:
    screen_only = true  -> only on screen, the voice keeps the old number ("on screen only", "keep her voice")
    voice_only  = true  -> only in the voice ("only in the audio")
    no_lipsync  = true  -> change the voice but do not redo the lips ("no lip sync")
  new_number: the number exactly as written in the request. A swap needs a number written in the request.
- bar: add a number bar - a copy of the ad's own on-screen number bar - from the first frame wherever the
  number is missing ("show the number from the start / the whole time", "persistent number", "lower third").
- disclaimer:paid_ad          add a "Paid Advertisement" strip
- disclaimer:not_government   add "Not affiliated with or endorsed by any government agency" (CMS / Medicare / federal)
- disclaimer:custom           add a strip with the user's own text -> disclaimer_text (their words, lightly tidied)
- disclaimer:missing          "add the disclaimers" with no specific one -> whichever the ad is missing
  (the strip sits under the number bar, in the ad's own style; size, colour, position and timing are NOT choosable)
- mention: the presenter says the number again on the end card ("Call <number> now."), in her own voice.
    mentions = how many EXTRA times ("one more time" = 1, "twice more" = 2)
    mentions_total = how many times in total ("say it 4 times" = 4). Use one of the two, not both.
- length: make the ad exactly 89 or 119 seconds and the end card 10-15 s. target_length 89 or 119 only if said
  (90 -> 89, 120 -> 119); otherwise null = the nearest guideline length.
- format: convert to 30 fps and 1920x1080.
- everything = true: "make it campaign ready / compliant / fix everything" = every automatic fix the ad needs.
  Can be combined with swap if a number is given.
ALWAYS DONE (never list as a change or as cannot_do): TV loudness (-16 LUFS), re-encode, final checks.

WHAT IT CANNOT DO YET - put these in cannot_do with a short reason, never squeeze them into a change:
removing anything (banners, tags, text, logos); changing any text other than the phone number (e.g. "CALL NOW",
sponsor lines, prices); choosing size / colour / position / timing of added text; adding text other than the
disclaimer strip; inserting or replacing clips / end cards; music, logo, font, colour, caption edits; changing
spoken words other than the number; qualifiers or claims (need approval); keeping audio levels / encode identical
to the original. If a request mixes doable and not-doable parts, do the doable parts and list the rest.

WARNINGS: add one when the request goes against the pay-per-call CTV guidelines, e.g. adding "tap the link /
visit our website / scan the QR" (the phone number must be the only response on TV), more than 6 spoken
mentions, or a length other than 89/119 s.

VERSIONS: normally one version. Only when the user explicitly asks for several separate versions / variants /
A-B options, return one entry per version, each listing ALL its changes relative to the same starting creative
(a "control" / "as it is" version has no changes: changes = [], everything = false). At most 8.

QUESTIONS: ask only when nothing sensible can be done without the answer (e.g. a number change with no number).
Never ask about things you can leave to the tool's defaults.

understood_as: one short plain-English sentence per version saying what will be done, e.g.
"Change the number to 1-800-555-0100 on screen and in the voice (no lip sync) and add the number bar."
Never invent phone numbers, text or facts that are not in the request."""

TOOL = {
    "name": "edit_request",
    "description": "The structured form of the user's request.",
    "input_schema": {
        "type": "object",
        "properties": {
            "versions": {
                "type": "array", "maxItems": MAX_VERSIONS,
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "description": "short name, e.g. 'control', 'bar only'"},
                        "understood_as": {"type": "string"},
                        "changes": {"type": "array", "items": {"type": "string", "enum": CHANGES}},
                        "new_number": {"type": ["string", "null"]},
                        "target_length": {"type": ["integer", "null"], "enum": [89, 119, None]},
                        "mentions": {"type": ["integer", "null"]},
                        "mentions_total": {"type": ["integer", "null"]},
                        "disclaimer_text": {"type": ["string", "null"]},
                        "screen_only": {"type": "boolean"},
                        "voice_only": {"type": "boolean"},
                        "no_lipsync": {"type": "boolean"},
                        "everything": {"type": "boolean"},
                    },
                    "required": ["understood_as", "changes", "everything"],
                },
            },
            "cannot_do": {"type": "array", "items": {"type": "object", "properties": {
                "what": {"type": "string"}, "why": {"type": "string"}}, "required": ["what", "why"]}},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["versions", "cannot_do", "warnings", "questions"],
    },
}


# ----------------------------------------------------------------------------------------------- the ad, in short
def summarize(score):
    """The audit scorecard -> a few lines the model can use ("fix whatever is missing", "the number")."""
    if not score:
        return None
    lines = [f"verdict: {score.get('verdict')}"]
    shown = [n.get("number") for n in score.get("numbers_on_screen", []) if n.get("number")]
    spoken = [n.get("digits") for n in (score.get("numbers_spoken") or []) if isinstance(n, dict)]
    lines.append(f"number on screen: {', '.join(dict.fromkeys(shown)) or 'none'}")
    lines.append(f"number spoken: {len(spoken)} time(s)" + (f" ({spoken[0]})" if spoken else ""))
    bad = [c for c in score.get("checks", []) if c.get("status") in ("fail", "warn")]
    if bad:
        lines.append("guideline checks not passing:")
        lines += [f"  - {c.get('id')}: {c.get('status')} ({c.get('measured', '')})" for c in bad[:25]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- calling the model
def _ssl():
    """python.org Python on macOS has no system certificates until 'Install Certificates' is run: use certifi."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _call(prompt, summary, timeout=60):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    user = f"Request:\n<<<\n{prompt}\n>>>"
    if summary:
        user += f"\n\nWhat the check of this ad found (for context only):\n{summary}"
    body = {"model": MODEL, "max_tokens": 2000, "system": SYSTEM, "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": "edit_request"},
            "messages": [{"role": "user", "content": user}]}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST", headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                data = json.loads(r.read())
            for block in data.get("content", []):
                if block.get("type") == "tool_use":
                    return block["input"]
            raise RuntimeError("the model returned no form")
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            if e.code not in (429, 500, 502, 503, 529):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(last or "API call failed")


# ----------------------------------------------------------------------------------------------- checking its answer
def _words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _to_request(prompt, v, dropped, prompt_numbers):
    R = Request(prompt=prompt)
    for c in v.get("changes") or []:
        if c in CHANGES:
            R.add(c)
        else:
            dropped.append(f"unknown change '{c}'")
    R.everything = bool(v.get("everything"))
    for k in ("screen_only", "voice_only", "no_lipsync"):
        setattr(R, k, bool(v.get(k)))
    if R.screen_only and R.voice_only:
        R.screen_only = R.voice_only = False
        dropped.append("both 'screen only' and 'voice only' - ignored both")
    # the number: must be one actually written in the prompt
    num = v.get("new_number")
    if num:
        got = find_numbers(num) or ([re.sub(r"\D", "", num)] if len(re.sub(r"\D", "", num)) in (10, 11) else [])
        d = got[0] if got else None
        if d and len(d) == 10:
            d = "1" + d
        if d and d in prompt_numbers:
            R.new_number = d
        else:
            dropped.append(f"number '{num}' is not in the request - ignored")
    if "swap" in R.changes and not R.new_number:
        if len(prompt_numbers) == 1:
            R.new_number = prompt_numbers[0]
        else:
            R.changes.remove("swap")
            R.warnings.append("a number change was asked for but no new number was given")
            R.needs_number = True
    # values in range
    tl = v.get("target_length")
    R.target_length = float(tl) if tl in (89, 119) else None
    m, mt = v.get("mentions"), v.get("mentions_total")
    if isinstance(m, int) and 1 <= m <= 5:
        R.mentions = m
    elif m is not None:
        dropped.append(f"extra mentions = {m} out of range (1-5)")
    if isinstance(mt, int) and 1 <= mt <= 6:
        R.mentions_total = mt
    elif mt is not None:
        dropped.append(f"total mentions = {mt} out of range (1-6)")
    if R.mentions and R.mentions_total:
        R.mentions = None
    if (R.mentions or R.mentions_total) and "mention" not in R.changes:
        R.add("mention")
    # custom disclaimer: the user's own words, not the model's
    txt = (v.get("disclaimer_text") or "").strip()
    if "disclaimer:custom" in R.changes:
        pw = _words(prompt)
        tw = _words(txt)
        if not txt:
            R.changes.remove("disclaimer:custom")
            dropped.append("custom disclaimer without text")
        elif len(txt) > 160:
            R.changes.remove("disclaimer:custom")
            dropped.append("custom disclaimer longer than 160 characters")
        elif tw and len(tw & pw) / len(tw) < 0.8:
            R.changes.remove("disclaimer:custom")
            dropped.append(f"custom disclaimer text '{txt}' is not the user's wording - ignored")
        else:
            R.disclaimer_text = txt
    return R


def _from_ai(prompt, out):
    rd = Reading(prompt=prompt, source="ai")
    nums = find_numbers(prompt)
    for v in (out.get("versions") or [])[:MAX_VERSIONS]:
        R = _to_request(prompt, v, rd.dropped, nums)
        if getattr(R, "needs_number", False):                # asked for a number change, gave no number: ask
            q = "Which phone number should it change to?"
            if q not in rd.questions:
                rd.questions.append(q)
        rd.versions.append(R)
        rd.labels.append((v.get("label") or "").strip() or f"version {len(rd.versions)}")
        rd.understood_as.append((v.get("understood_as") or "").strip())
    rd.cannot_do = [(c.get("what", ""), c.get("why", "")) for c in out.get("cannot_do") or [] if c.get("what")]
    rd.warnings = [w for w in out.get("warnings") or [] if w]
    rd.questions = [q for q in out.get("questions") or [] if q] + rd.questions    # model's + code's
    for R in rd.versions:                         # the request objects carry the same notes as the rules reader's
        R.not_automated = [w for w, _ in rd.cannot_do]
        R.warnings = list(dict.fromkeys(R.warnings + rd.warnings))
    # a version that ended up empty (and is not an intended control) is dropped
    keep = [i for i, R in enumerate(rd.versions)
            if R.changes or R.everything or re.search(r"control|baseline|as it is|original|unchanged", rd.labels[i], re.I)]
    rd.versions = [rd.versions[i] for i in keep]
    rd.labels = [rd.labels[i] for i in keep]
    rd.understood_as = [rd.understood_as[i] for i in keep]
    return rd


def _from_rules(prompt, note="rules"):
    R = parse(prompt)
    rd = Reading(prompt=prompt, source=note, warnings=list(R.warnings),
                 cannot_do=[(x, "needs a person") for x in R.not_automated])
    if R.changes or R.everything:
        rd.versions = [R]
        rd.labels = ["version 1"]
        rd.understood_as = [""]
    return rd


def _compare(ai, rules):
    if len(ai.versions) != 1:
        return [f"ai made {len(ai.versions)} versions, rules 1"] if ai.versions else []
    a = ai.versions[0]
    r = rules.versions[0] if rules.versions else Request(prompt=ai.prompt)
    out = []
    if set(a.changes) != set(r.changes):
        out.append(f"changes ai {sorted(a.changes)} vs rules {sorted(r.changes)}")
    for k in ("new_number", "target_length", "mentions", "mentions_total", "disclaimer_text",
              "screen_only", "voice_only", "no_lipsync", "everything"):
        if getattr(a, k) != getattr(r, k):
            out.append(f"{k} ai {getattr(a, k)!r} vs rules {getattr(r, k)!r}")
    return out


def mode():
    m = os.environ.get("ADSWAP_READER")
    if m in ("ai", "rules"):
        return m
    return "ai" if os.environ.get("ANTHROPIC_API_KEY") else "rules"


def read(prompt, summary=None, reader=None, log_dir=Path("logs")):
    """Prompt -> Reading. reader: 'ai' | 'rules' | None (= ADSWAP_READER / key present)."""
    t = time.time()
    reader = reader or mode()
    rules = _from_rules(prompt)
    if reader == "rules":
        rules.seconds = round(time.time() - t, 2)
        return rules
    try:
        rd = _from_ai(prompt, _call(prompt, summary))
    except Exception as e:
        rules.source = f"rules (AI reader failed: {str(e)[:200]})"
        rules.seconds = round(time.time() - t, 2)
        return rules
    rd.seconds = round(time.time() - t, 2)
    rd.disagreements = _compare(rd, rules)
    try:
        log_dir.mkdir(exist_ok=True)
        with open(log_dir / "reader_compare.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "model": MODEL,
                                "ai": [asdict(v) for v in rd.versions], "labels": rd.labels,
                                "understood_as": rd.understood_as, "cannot_do": rd.cannot_do,
                                "questions": rd.questions, "dropped": rd.dropped,
                                "rules": [asdict(v) for v in rules.versions],
                                "disagreements": rd.disagreements, "seconds": rd.seconds}) + "\n")
    except Exception:
        pass
    return rd


def show(rd, say=print):
    """Print what was understood (before the plan)."""
    src = "AI reader" if rd.source == "ai" else rd.source
    say(f"\nUnderstood ({src}, {rd.seconds:.1f} s):")
    if len(rd.versions) > 1:
        for i, (lab, u) in enumerate(zip(rd.labels, rd.understood_as), 1):
            say(f"  {i}. {lab}: {u}")
    elif rd.versions and rd.understood_as[0]:
        say(f"  {rd.understood_as[0]}")
    elif rd.versions:
        say(f"  {', '.join(rd.versions[0].changes) or '-'}" + ("  (+ everything the ad needs)" if rd.versions[0].everything else ""))
    for what, why in rd.cannot_do:
        say(f"  x can't do: {what}" + (f" - {why}" if why else ""))
    for w in rd.warnings:
        say(f"  ! {w}")
    for d in rd.dropped:
        say(f"  ? ignored: {d}")
    for q in rd.questions:
        say(f"  ? {q}")
