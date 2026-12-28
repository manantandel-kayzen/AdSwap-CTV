"""What the tool can change, how audit checks map to changes, and plain-language wording for people.

A *change* is something a request can ask for:
    swap                 new number on screen + in the voice + on the lips (+ end card, wherever it appears)
    bar                  copy of the ad's own number bar wherever the number is missing / still typing in
    disclaimer:<key>     small strip under the bar  (key: not_government | paid_ad | custom)
    mention              extra "Call <number> now." on the end card, in the presenter's voice
    length               exact 89 / 119 s + end card 10-15 s
    format               30 fps + 1920x1080
    master               TV loudness (-16 LUFS, range < 5 LU, true peak <= -1 dBTP) - ALWAYS done
"""
from __future__ import annotations

import re

# audit check id -> change that fixes it automatically (None = needs a person)
CHECK_TO_CHANGE = {
    "fps": "format", "resolution": "format",
    "length": "length", "end_card": "length", "static_end": "length",
    "loudness": "master", "loudness_range": "master", "true_peak": "master",
    "number_first": "bar", "number_coverage": "bar",
    "disclaimer_not_government": "disclaimer:not_government", "disclaimer_paid_ad": "disclaimer:paid_ad",
    "number_spoken": "mention",
    "number_unique": "swap", "number_dashes": "swap", "number_spoken_other": "swap",
}

# plain wording for the change log / suggestions: check id -> (what is wrong, what to ask for, or None if it needs a person)
PLAIN = {
    "resolution": ("Picture is {measured} (guideline: 1920x1080)", "fix the format"),
    "fps": ("Frame rate is {measured} (guideline: 30 fps)", "fix the format"),
    "length": ("Length is {measured} (guideline: 89 or 119 s)", "fix the length"),
    "end_card": ("End card is {measured} (guideline: 10-15 s)", "fix the length"),
    "static_end": ("Still picture at the end is too long ({measured}, guideline: at most 15 s)", "fix the length"),
    "aspect": ("Picture shape is {measured} (guideline: 16:9)", None),
    "real_width": ("Side bars / pillarbox: {measured}", None),
    "loudness": ("Loudness is {measured} (TV standard: -16 LUFS)", None),
    "loudness_range": ("Loudness range is {measured} (TV standard: under 5 LU)", None),
    "true_peak": ("Peak level is {measured} (TV standard: -1 dBTP or lower)", None),
    "number_unique": ("More than one phone number: {measured}", "change the number to <number>"),
    "number_dashes": ("Number not written with dashes: {measured}", "change the number to <number>"),
    "campaign_number_format": ("Campaign number format: {measured}", None),
    "number_first": ("Number is not on screen from the start ({measured})", "add the number bar"),
    "number_coverage": ("Number is not on screen the whole ad ({measured})", "add the number bar"),
    "call_now": ("'CALL NOW' is not next to the number ({measured})", None),
    "number_size": ("Number text is too small ({measured})", None),
    "sponsor_id": ("Sponsor box: {measured}", None),
    "sponsor_domain": ("Sponsor domain shown is {measured} - check it matches the campaign", None),
    "small_text": ("Some text is under 40 px ({measured})", None),
    "number_spoken": ("Number is {measured} (guideline: 3-6 times)", "add a spoken mention"),
    "number_spoken_other": ("Another number is spoken: {measured}", "change the number to <number>"),
    "social_cta_spoken": ("Social call-to-action in the voice ({measured})", None),
    "social_cta": ("Social call-to-action ('tap the link' etc.): {measured}", None),
    "qualifiers": ("No qualifiers (e.g. 'ages 65+') - {measured}", None),
    "disclaimer_not_government": ("No 'not affiliated with any government agency' disclaimer", "add the government disclaimer"),
    "disclaimer_paid_ad": ("No 'Paid Advertisement' disclaimer", "add the paid advertisement disclaimer"),
    "end_card_number": ("End card: {measured}", None),
    "black_frames": ("Black frames: {measured}", None),
    "blank_panels": ("Blank / empty panels: {measured}", None),
}
NEEDS_APPROVAL = {"qualifiers", "social_cta", "social_cta_spoken", "sponsor_domain"}

CHANGE_LABEL = {
    "swap": "number change",
    "bar": "number bar (copy of the ad's own)",
    "disclaimer:not_government": "'not affiliated with any government agency' strip",
    "disclaimer:paid_ad": "'Paid Advertisement' strip",
    "disclaimer:custom": "disclaimer strip",
    "mention": "extra spoken mention",
    "length": "exact length + end card",
    "format": "30 fps + 1920x1080",
    "master": "TV loudness (-16 LUFS)",
}

# typical time per notebook on the M5 Pro (seconds) - for the estimate only
STEP_TIME = {"01_ingest": 25, "02_audit": 90, "02b_conform": 110, "03_video_detect": 100, "04_video_replace": 1250,
             "05_audio_detect": 30, "06_audio_replace": 550, "06b_lipsync": 1650, "06c_finish": 60, "07_qa_export": 150}
STEP_LABEL = {"01_ingest": "read the creative", "02_audit": "check against the guidelines", "02b_conform": "fix format / length",
              "03_video_detect": "find the number on screen", "04_video_replace": "change the number on screen",
              "05_audio_detect": "find the spoken number", "06_audio_replace": "change the number in the voice",
              "06b_lipsync": "re-sync the lips", "06c_finish": "number bar / disclaimer / extra mention",
              "07_qa_export": "loudness, final checks, export"}


def dashed(digits: str) -> str:
    d = re.sub(r"\D", "", digits or "")
    if len(d) == 11 and d[0] == "1":
        return f"1-{d[1:4]}-{d[4:7]}-{d[7:]}"
    if len(d) == 10:
        return f"{d[:3]}-{d[3:6]}-{d[6:]}"
    return digits


def plain(check: dict) -> str:
    t, _ = PLAIN.get(check["id"], (f"{check['guideline']}: {{measured}}", None))
    return t.format(measured=check.get("measured", ""))


def hint(check: dict):
    cid = check["id"]
    if cid in NEEDS_APPROVAL:
        return "needs a person (claims / sponsor need approval)"
    _, h = PLAIN.get(cid, (None, None))
    return f'ask: "{h}"' if h else "needs a person"
