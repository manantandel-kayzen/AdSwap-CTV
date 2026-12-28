"""How well are real phrasings understood?

    python -m adswap test-prompts                      # the reader in use (AI if ANTHROPIC_API_KEY is set, else rules)
    python -m adswap test-prompts --reader rules       # only the rules reader
    python -m adswap test-prompts --reader both        # both, side by side (the comparison for the test record)
    python -m adswap test-prompts --set hard           # only the harder set (casual / typos / mixed / versions)
    ... --csv out.csv                                  # write the results

Each case: the prompt and what a person means by it. A failing case is a finding for the test record, not
something to hide - add new phrasings here whenever someone types one the tool got wrong.
"""
from __future__ import annotations

import csv
import sys

from .prompt import parse
from .reader import read

N = "18005550100"
# (prompt, expected changes (set), extra expectations)
CASES = [
    # --- number change ---
    ("change the number to 1-800-555-0100", {"swap"}, {"new_number": N}),
    ("replace the phone number with 1-800-555-0100", {"swap"}, {"new_number": N}),
    ("swap number -> 1 800 555 0100", {"swap"}, {"new_number": N}),
    ("use 800-555-0100 instead", {"swap"}, {"new_number": N}),
    ("new number: (800) 555-0100", {"swap"}, {"new_number": N}),
    ("update the toll free number to 1.800.555.0100", {"swap"}, {"new_number": N}),
    ("1-800-555-0100", {"swap"}, {"new_number": N}),
    ("put 18005550100 in the ad", {"swap"}, {"new_number": N}),
    ("can you change the TFN to 1-800-555-0100", {"swap"}, {"new_number": N}),
    ("change the number to 1-800-555-0100 on screen only", {"swap"}, {"screen_only": True}),
    ("change the number to 1-800-555-0100 but keep her voice", {"swap"}, {"screen_only": True}),
    ("change the number to 1-800-555-0100, no lip sync", {"swap"}, {"no_lipsync": True}),
    ("change the number to 1-800-555-0100 only in the voice", {"swap"}, {"voice_only": True}),
    ("change the number", set(), {"warns": True}),
    # --- number bar ---
    ("add the number bar", {"bar"}, {}),
    ("show the number from the start", {"bar"}, {}),
    ("number should be on screen the whole time", {"bar"}, {}),
    ("make the phone number visible throughout", {"bar"}, {}),
    ("add a lower third with the number", {"bar"}, {}),
    ("number from the first frame please", {"bar"}, {}),
    ("the number needs to be there from 0:00", {"bar"}, {}),
    ("add persistent number", {"bar"}, {}),
    ("add the bar with 1-800-555-0100", {"bar"}, {"new_number": N}),
    # --- disclaimers ---
    ("add the paid advertisement disclaimer", {"disclaimer:paid_ad"}, {}),
    ("add 'paid ad' text", {"disclaimer:paid_ad"}, {}),
    ("add the government disclaimer", {"disclaimer:not_government"}, {}),
    ("add not affiliated with any government agency", {"disclaimer:not_government"}, {}),
    ("add the CMS disclaimer", {"disclaimer:not_government"}, {}),
    ("add the disclaimers", {"disclaimer:missing"}, {}),
    ("add missing disclaimers", {"disclaimer:missing"}, {}),
    ('add a disclaimer "Licensed insurance agents are standing by."', {"disclaimer:custom"}, {"disclaimer_text": "Licensed insurance agents are standing by."}),
    # --- extra mention ---
    ("say the number one more time", {"mention"}, {"mentions": 1}),
    ("say the number again on the end card", {"mention"}, {}),
    ("mention the number 4 times", {"mention"}, {"mentions_total": 4}),
    ("she should say it twice more", {"mention"}, {"mentions": 2}),
    ("add a spoken mention", {"mention"}, {}),
    ("repeat the number at the end", {"mention"}, {}),
    ("voiceover should say the number 3 times", {"mention"}, {"mentions_total": 3}),
    ("add one more call to action with the number in her voice", {"mention"}, {}),
    # --- length / format ---
    ("fix the length", {"length"}, {}),
    ("make it 119 seconds", {"length"}, {"target_length": 119.0}),
    ("cut it to 89s", {"length"}, {"target_length": 89.0}),
    ("make the end card longer", {"length"}, {}),
    ("extend the end card to 10 seconds", {"length"}, {}),
    ("it's too long, trim it", {"length"}, {}),
    ("fix the format", {"format"}, {}),
    ("convert to 30fps", {"format"}, {}),
    ("upscale to 1080p", {"format"}, {}),
    ("change the frame rate", {"format"}, {}),
    ("fix the length and the format", {"length", "format"}, {}),
    # --- everything ---
    ("make it campaign ready", set(), {"everything": True}),
    ("fix everything", set(), {"everything": True}),
    ("make this compliant with the guidelines", set(), {"everything": True}),
    ("make it campaign ready with 1-800-555-0100", {"swap"}, {"everything": True, "new_number": N}),
    # --- combinations ---
    ("change number to 1-800-555-0100 and add the bar", {"swap", "bar"}, {}),
    ("change the number to 1-800-555-0100 and say it one more time", {"swap", "mention"}, {"mentions": 1}),
    ("add the number bar and the paid ad disclaimer", {"bar", "disclaimer:paid_ad"}, {}),
    ("add the bar, fix the length and say the number once more", {"bar", "length", "mention"}, {}),
    # --- should NOT be done automatically ---
    ("change the sponsor domain", set(), {"not_automated": True}),
    ("add qualifiers like ages 65+", set(), {"not_automated": True}),
    ("make the music louder", set(), {"not_automated": True}),
    ("add tap the link below", set(), {"warns": True}),
    ("change the font of the number", set(), {"not_automated": True}),
]


# harder phrasings: casual, typos, mixed doable / not doable, Tubi-style asks, several versions
HARD = [
    ("pls swap tfn to 800 555 0100 n dont do lips", {"swap"}, {"new_number": N, "no_lipsync": True}),
    ("chnage the numbr to 1-800-555-0100", {"swap"}, {"new_number": N}),
    ("can we get the phone num showing the whole ad", {"bar"}, {}),
    ("she should say the number again at the end, and make it 89 sec", {"mention", "length"}, {"target_length": 89.0}),
    ("number change 1-800-555-0100 but leave the audio alone", {"swap"}, {"screen_only": True}),
    ("only change what she says, number is 1-800-555-0100", {"swap"}, {"voice_only": True}),
    ("add a line at the bottom saying Licensed agents available", {"disclaimer:custom"}, {}),
    ("fix whatever is missing", set(), {"everything": True}),
    ("get this ready for Tubi with 1-800-555-0100, skip lip sync", {"swap"}, {"everything": True, "no_lipsync": True}),
    ("Replace CALL NOW with Call toll free to learn more", set(), {"not_automated": True}),
    ("remove the BREAKING NEWS banner but keep the anchor", set(), {"not_automated": True}),
    ("replace the last 5 seconds with the attached end card", set(), {"not_automated": True}),
    ("make the sponsor line 2x bigger on a dark bar for the full 89s", set(), {"not_automated": True}),
    ("change the number to 1-800-555-0100 and remove the ENDS FRIDAY tag", {"swap"}, {"not_automated": True}),
    ("add 'visit our website' at the end", set(), {"warns": True}),
    ("have her say the number 10 times", None, {"warns": True}),
    ("add the bar and also change the number", {"bar"}, {"warns": True}),
    ("make 3 versions: one with the number bar, one with the paid ad disclaimer, and one with both", None,
     {"versions": [{"bar"}, {"disclaimer:paid_ad"}, {"bar", "disclaimer:paid_ad"}]}),
    ("I need a control plus a version with the number changed to 1-800-555-0100, no lip sync", None,
     {"versions": [set(), {"swap"}]}),
]


def check(prompt, exp_changes, extra, reader="rules"):
    rd = read(prompt, reader=reader)
    r = rd.versions[0] if rd.versions else parse(prompt)
    if not rd.versions:
        r.changes, r.everything = [], False
    problems = []
    if "versions" in extra:
        got_v = [set(v.changes) for v in rd.versions]
        if got_v != extra["versions"]:
            problems.append(f"versions {[sorted(g) for g in got_v]} != {[sorted(g) for g in extra['versions']]}")
    elif len(rd.versions) > 1:
        problems.append(f"made {len(rd.versions)} versions, expected one")
    got = set(r.changes)
    if exp_changes is not None and got != exp_changes:
        problems.append(f"changes {sorted(got)} != {sorted(exp_changes)}")
    for k, v in extra.items():
        if k == "versions":
            continue
        if k == "warns":
            if not (r.warnings or rd.warnings or rd.questions or rd.dropped): problems.append("expected a warning / question")
        elif k == "not_automated":
            if not (r.not_automated or rd.cannot_do): problems.append("expected 'can't do'")
        elif getattr(r, k) != v:
            problems.append(f"{k} = {getattr(r, k)!r}, expected {v!r}")
    return r, rd, problems


def main(argv):
    out = argv[argv.index("--csv") + 1] if "--csv" in argv else None
    reader = argv[argv.index("--reader") + 1] if "--reader" in argv else None
    which = argv[argv.index("--set") + 1] if "--set" in argv else "all"
    from .reader import mode, MODEL
    readers = ["rules", "ai"] if reader == "both" else [reader or mode()]
    cases = [("basic",) + c for c in CASES] * (which in ("all", "basic")) + [("hard",) + c for c in HARD] * (which in ("all", "hard"))
    rows, score = [], {rd: {"basic": [0, 0], "hard": [0, 0]} for rd in readers}
    for group, prompt, exp, extra in cases:
        row = {"set": group, "prompt": prompt,
               "expected": (" | ".join(" + ".join(sorted(v)) or "-" for v in extra["versions"]) if "versions" in extra
                            else " + ".join(sorted(exp)) if exp else "-")}
        line = []
        for rdr in readers:
            r, rd, probs = check(prompt, exp, extra, rdr)
            score[rdr][group][0] += not probs; score[rdr][group][1] += 1
            got = " | ".join(" + ".join(v.changes) or "-" for v in rd.versions) or "-"
            row.update({f"{rdr}_got": got, f"{rdr}_result": "ok" if not probs else "WRONG", f"{rdr}_problem": "; ".join(probs),
                        f"{rdr}_understood_as": " | ".join(rd.understood_as), f"{rdr}_cannot_do": "; ".join(w for w, _ in rd.cannot_do),
                        f"{rdr}_source": rd.source})
            line.append(f"{rdr}:{'ok   ' if not probs else 'WRONG'}")
            if rdr != "rules" and rd.source != "ai":
                print(f"   ! {rd.source}")
        print(f"{'  '.join(line)}  [{group}] {prompt!r:70} " + "; ".join(row.get(f"{x}_problem", "") for x in readers if row.get(f"{x}_problem")))
        rows.append(row)
    print()
    for rdr in readers:
        b, h = score[rdr]["basic"], score[rdr]["hard"]
        name = f"AI reader ({MODEL})" if rdr == "ai" else "rules reader"
        parts = [f"{k} {v[0]}/{v[1]}" for k, v in (("basic", b), ("hard", h)) if v[1]]
        print(f"{name:<36} " + ",  ".join(parts))
    if out:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        print("written", out)
    return 0 if all(v[0] == v[1] for s_ in score.values() for v in s_.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
