"""Prompt -> request, with rules (no AI model).

    parse("change the number to 1-800-555-0100 and add the number bar")
    -> Request(changes=["swap", "bar"], new_number="18005550100", ...)

Only a fixed set of changes is recognised (see catalog.py). Anything else is reported as not understood /
not automated instead of guessed. The CLI always shows the resulting plan and asks before running.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WORDNUM = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class Request:
    prompt: str
    changes: list = field(default_factory=list)       # in the order found
    new_number: str | None = None                     # digits
    target_length: float | None = None
    mentions: int | None = None                       # extra spoken mentions asked for
    mentions_total: int | None = None                 # "say it 4 times" (total)
    disclaimer_text: str | None = None
    screen_only: bool = False
    voice_only: bool = False
    no_lipsync: bool = False
    everything: bool = False                          # "make it campaign ready"
    not_automated: list = field(default_factory=list) # understood, but needs a person
    warnings: list = field(default_factory=list)      # against the guidelines etc.

    def add(self, c):
        if c not in self.changes:
            self.changes.append(c)


def find_numbers(text):
    """Phone numbers in the prompt -> list of digit strings (US, 10/11 digits)."""
    out = []
    try:
        import phonenumbers
        for m in phonenumbers.PhoneNumberMatcher(text, "US"):
            out.append("1" + str(m.number.national_number))
    except Exception:
        pass
    if not out:
        for m in re.finditer(r"(?<!\d)(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)", text):
            d = re.sub(r"\D", "", m.group(0))
            out.append(d if len(d) == 11 else "1" + d)
    return list(dict.fromkeys(out))


def parse(prompt: str) -> Request:
    p = " " + prompt.strip() + " "
    low = p.lower()
    R = Request(prompt=prompt.strip())
    quoted = re.findall(r"[\"“']([^\"”']{4,})[\"”']", prompt)

    # --- everything ---
    if re.search(r"campaign[- ]?ready|fix (everything|all)|all (the )?(fixes|issues|problems)|make it compliant|"
                 r"compliant|meet the guidelines|follow the guidelines|full fix", low):
        R.everything = True

    # --- the number ---
    nums = find_numbers(prompt)
    if nums:
        R.new_number = nums[0]
        if len(nums) > 1:
            R.warnings.append(f"more than one number in the request - using {nums[0]}")
    swap_words = re.search(r"\b(change|replace|swap|update|switch|new|use|put)\b", low)
    if R.new_number and (swap_words or not re.search(r"\b(bar|disclaimer|say|mention|repeat)\b", low)):
        R.add("swap")
    elif re.search(r"\b(change|replace|swap|update)\b.{0,25}\b(phone )?number\b", low) and not R.new_number:
        R.warnings.append("a number change was asked for but no new number was given")
    if re.search(r"only (on )?(the )?screen|on screen only|screen only|keep (the |her |his )?(voice|audio)|"
                 r"(don'?t|do not|without) chang\w* (the )?(voice|audio)", low):
        R.screen_only = True
    if re.search(r"only (in )?(the )?(voice|audio)|voice only|audio only|keep (the )?(screen|picture)", low):
        R.voice_only = True
    if re.search(r"no lip[- ]?sync|without lip[- ]?sync|skip (the )?lip[- ]?sync|don'?t (touch|change) (the )?lips", low):
        R.no_lipsync = True

    # --- number bar ---
    if re.search(r"\b(number )?bar\b|lower[- ]third|banner|persistent number|number (on screen|visible|showing)"
                 r"( from the (start|beginning)| (the )?(whole|entire|all)| throughout| all the time| always)|"
                 r"show (the )?number (from the (start|beginning)|throughout|always|the whole|all the time)|"
                 r"number from the (start|beginning|first frame)|number (should|needs to|must|has to) (be|stay) (on screen|there|visible|shown)|"
                 r"from 0:00|from the first (second|frame)", low):
        R.add("bar")

    # --- disclaimers ---
    if re.search(r"disclaimer|paid ad|not affiliated|not endorsed|government", low):
        key = None
        if re.search(r"paid ad", low):
            R.add("disclaimer:paid_ad"); key = 1
        if re.search(r"affiliat|endorse|government|cms|federal", low):
            R.add("disclaimer:not_government"); key = 1
        txt = [q for q in quoted if not find_numbers(q)]
        if txt and not key:
            R.disclaimer_text = txt[0]; R.add("disclaimer:custom")
        elif not key:
            R.add("disclaimer:missing")                  # "add the disclaimers": whichever the audit finds missing

    # --- extra spoken mentions ---
    m_more = re.search(r"(\d|one|two|three|four|five)\s+(more|extra|additional)\s+(time|mention)s?|"
                       r"(once|twice) more|one more time|again", low)
    m_total = re.search(r"(say|mention|repeat|speak)\w*\b.{0,40}?\b(\d|one|two|three|four|five|six|twice)\s+times?", low)
    verb = re.search(r"\b(say|says|said|mention|mentions|speak|spoken|repeat)\b|in (her|his|the presenter'?s|the) voice", low)
    noun = re.search(r"number|\bit\b|mention|again|times?|end ?card", low)
    if m_more or m_total or (verb and noun and "swap" not in R.changes):
        R.add("mention")
        if m_more:
            g = m_more.group(0).split()[0]
            R.mentions = 1 if g in ("one", "again") or "one more time" in m_more.group(0) else \
                WORDNUM.get(g, int(g) if g.isdigit() else 1)
            if g == "twice": R.mentions = 2
        elif m_total:
            g = m_total.group(2)
            R.mentions_total = WORDNUM.get(g, int(g) if g.isdigit() else None)
    # a swap request that just says "say the new number" must not become an extra mention
    if "swap" in R.changes and "mention" in R.changes and not (m_more or m_total or
                                                               re.search(r"end card|extra|additional|add (a |an )?(spoken )?mention", low)):
        R.changes.remove("mention")

    # --- length / format ---
    lm = re.search(r"\b(89|119|90|120)\s*(s|sec|secs|seconds)?\b", low)
    if re.search(r"length|duration|shorten|trim|too long|too short|\b(89|119)\s*(s|sec|seconds)\b|"
                 r"(extend|lengthen|shorten|fix)\b.{0,20}end ?card|end ?card.{0,15}(length|longer|shorter|\d+ ?s\b)", low):
        R.add("length")
        if lm:
            v = int(lm.group(1)); R.target_length = 89.0 if v in (89, 90) else 119.0
    if re.search(r"\b30 ?fps\b|frame ?rate|\b1080p?\b|resolution|full hd|(?<!number )(?<!phone )\bformat\b", low):
        R.add("format")

    # --- understood but needs a person / not automated ---
    for pat, what in [(r"sponsor|domain", "sponsor box / domain"), (r"qualifier|ages? \d|65\+", "qualifiers (claims need approval)"),
                      (r"social|tap the link|link below|swipe", "social call-to-action"),
                      (r"music|logo|colou?r|font|caption|subtitle", "this kind of edit")]:
        if re.search(pat, low):
            R.not_automated.append(what)
    if re.search(r"tap (the )?link|link below|scan (the )?qr|visit (our )?website|click", low) and \
            re.search(r"\badd\b", low):
        R.warnings.append("the guidelines say: no social / link call-to-action on TV - the phone number is the only response")
    return R
