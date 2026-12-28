"""Batch test runs: many creatives x a fixed set of tests, unattended, with a record for the test sheet.

    python -m adswap batch creatives/                      # all tests T0-T4 on every video in the folder
    python -m adswap batch creatives/ --tests T0           # just the check + plan (fast: ~3 min per creative)
    python -m adswap batch creatives/ --tests T1,T2,T4
    python -m adswap batch tests.csv                       # your own list: creative,test  or  creative,prompt[,from]
    python -m adswap batch --resume batch_runs/20261217_1400   # continue a batch that stopped (skips finished rows)

Every test starts from the ORIGINAL creative (so a failure belongs to that test, not to an earlier one), except T7
(a follow-up chain). Lip sync is left out of the number-change tests ("no lip sync").

Writes batch_runs/<time>/:
  results.csv          one row per run - same columns as the "Runs" tab of the test sheet (+ empty person columns)
  check_accuracy.csv   one row per creative x guideline check - the tool's answer + an empty "person says" column
  review.md            what to watch in each output video, with times
  runs.jsonl           everything, for us
  batch.log            the full console output
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .catalog import CHANGE_LABEL

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".mxf", ".avi", ".webm"}
NUMBER = "1-800-555-0100"
TESTS = {
    "T0": ("check + plan (campaign ready)", ["make it campaign ready"], {"plan_only": True}),
    "T1": ("number bar", ["add the number bar"], {}),
    "T2": ("disclaimer strip (custom text)", ['add a disclaimer "Licensed insurance agents are standing by."'], {}),
    "T3": ("extra spoken mention", ["say the number one more time"], {}),
    "T4": ("length + format", ["fix the length and the format"], {}),
    "T5": ("number change, no lip sync", [f"change the number to {NUMBER}, no lip sync"], {}),
    "T6": ("campaign ready + number, no lip sync", [f"make it campaign ready with {NUMBER}, no lip sync"], {}),
    "T7": ("follow-up chain", ["add the number bar", "say the number one more time", "fix the length and the format"], {"chain": True}),
}
DEFAULT_TESTS = "T0,T1,T2,T3,T4"
# change -> the guideline checks that must pass afterwards
VERIFY = {"bar": ["number_first", "number_coverage"], "disclaimer:paid_ad": ["disclaimer_paid_ad"],
          "disclaimer:not_government": ["disclaimer_not_government"], "mention": ["number_spoken"],
          "length": ["length", "end_card", "static_end"], "format": ["fps", "resolution"], "swap": ["number_unique"],
          "master": ["loudness", "loudness_range", "true_peak"]}
LOOK_AT = {
    "T1": "the added bar (from 0:00 until the ad's own bar appears): same colour / see-through / text / lines as the ad's bar? "
          "no flicker or jump when the ad's own bar slides in? number readable? does it cover other text?",
    "T2": "the strip: readable (>= 40 px), right wording, not covering anything, gone on the end card",
    "T3": "the end card: does the added \"Call ... now.\" sound like the presenter, natural pace, right level, not clipped?",
    "T4": "the cut points (pauses shortened) - any jump in picture or sound? the end-card hold - natural? sound fade OK?",
    "T5": "the new number on screen (style, font, animation) and in the voice (natural?). Lips won't match (no lip sync - expected)",
    "T6": "everything above together; length exactly 89/119 s",
    "T7": "the last version: all three changes still there and consistent",
}
COLUMNS = ["run_id", "creative", "test", "test_name", "prompt", "based_on", "outcome", "version", "output_file",
           "understood", "plan", "added_automatically", "skipped", "blockers", "steps",
           "before_verdict", "before_pass", "before_fail", "before_review", "after_verdict", "after_pass", "after_fail",
           "after_review", "requested_fixed", "fix_detail", "loudness_after", "final_qa_failed", "needs_a_look",
           "still_missing", "error", "failed_step", "minutes", "estimate_min", "started",
           "person_looks_right", "person_score_1_5", "person_notes"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line)
        self.f.write(line + "\n")


def _status_map(score):
    return {c["id"]: c for c in (score or {}).get("checks", [])}


def verify(R):
    """Did the requested changes actually fix their guideline checks? -> (yes/partial/no/-, detail)"""
    if R.get("outcome") != "done":
        return "-", ""
    b, a = _status_map(R.get("_before_score")), _status_map(R.get("_after_score"))
    asked = [c for c in R.get("_plan_changes", []) if c != "master"]
    res, det = [], []
    for ch in asked:
        for cid in VERIFY.get(ch, []):
            if cid not in a:
                continue
            st0, st1 = b.get(cid, {}).get("status", "?"), a[cid]["status"]
            if st1 == "not_checked":
                det.append(f"{cid}: not checked"); continue
            ok = st1 in ("pass", "info")
            res.append(ok)
            det.append(f"{cid}: {st0}->{st1}" + ("" if ok else f" ({a[cid]['measured']})"))
    if not res:
        return "-", "; ".join(det)
    return ("yes" if all(res) else "no" if not any(res) else "partial"), "; ".join(det)


def row_of(R, run_id, test, test_name):
    j = lambda xs: " | ".join(str(x) for x in xs or [])
    bc, ac = R.get("before") or {}, R.get("after") or {}
    fixed, detail = verify(R)
    fq = R.get("final_qa") or {}
    return {
        "run_id": run_id, "creative": Path(R["creative"]).name, "test": test, "test_name": test_name, "prompt": R["prompt"],
        "based_on": R.get("based_on", ""), "outcome": R["outcome"], "version": R.get("version", ""),
        "output_file": R.get("output", ""), "understood": j(R.get("understood")),
        "plan": j(x for x in R.get("plan", []) if "(requested)" in x),
        "added_automatically": j(x for x in R.get("plan", []) if "(added" in x),
        "skipped": j(R.get("skipped")), "blockers": j(R.get("blockers")), "steps": j(R.get("steps")),
        "before_verdict": R.get("before_verdict", ""), "before_pass": bc.get("pass", ""), "before_fail": bc.get("fail", ""),
        "before_review": bc.get("warn", ""), "after_verdict": R.get("after_verdict", ""), "after_pass": ac.get("pass", ""),
        "after_fail": ac.get("fail", ""), "after_review": ac.get("warn", ""), "requested_fixed": fixed, "fix_detail": detail,
        "loudness_after": (fq.get("loudness (CTV)") or {}).get("detail", ""),
        "final_qa_failed": j(f"{k}: {v['detail']}" for k, v in fq.items() if not v["passed"]),
        "needs_a_look": j(R.get("review")), "still_missing": j(R.get("still_missing")),
        "error": R.get("error", ""), "failed_step": R.get("failed_step", ""),
        "minutes": round(R.get("seconds", 0) / 60, 1), "estimate_min": round(R.get("estimate_s", 0) / 60, 1) if R.get("estimate_s") else "",
        "started": R.get("started", ""), "person_looks_right": "", "person_score_1_5": "", "person_notes": ""}


def check_rows(creative, score):
    for c in (score or {}).get("checks", []):
        yield {"creative": Path(creative).name, "check": c["id"], "area": c["area"], "guideline": c["guideline"],
               "tool_says": c["status"], "measured": c["measured"], "expected": c.get("expected", ""),
               "person_says": "", "tool_right": "", "note": ""}


def plan_rows(args):
    """-> list of (creative, test_id, test_name, [prompts], opts)"""
    rows = []
    src = Path(args.source)
    if src.is_dir():
        vids = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("."))
        tests = [t.strip().upper() for t in args.tests.split(",") if t.strip()]
        for t in tests:
            if t not in TESTS:
                sys.exit(f"unknown test {t}; tests: {', '.join(TESTS)}")
        for t in tests:                                     # test by test: early tests finish for all creatives first
            for v in vids:
                name, prompts, opts = TESTS[t]
                rows.append((str(v), t, name, prompts, opts))
    else:
        with open(src) as f:
            for r in csv.DictReader(f):
                t = (r.get("test") or "").strip().upper()
                if t in TESTS:
                    name, prompts, opts = TESTS[t]
                    rows.append((r["creative"].strip(), t, name, prompts, opts))
                else:
                    rows.append((r["creative"].strip(), t or "custom", "custom", [r["prompt"]],
                                 {"from": (r.get("from") or "original").strip() or "original"}))
    return rows


def main(argv):
    ap = argparse.ArgumentParser(prog="adswap batch")
    ap.add_argument("source", nargs="?", help="a folder of creatives, or a CSV (creative,test or creative,prompt[,from])")
    ap.add_argument("--tests", default=DEFAULT_TESTS, help=f"for a folder: which tests ({', '.join(TESTS)}); default {DEFAULT_TESTS}")
    ap.add_argument("--resume", help="continue a batch folder: runs only the rows not finished yet")
    ap.add_argument("--number", default=NUMBER, help="number used by T5/T6")
    ap.add_argument("--cell-timeout", type=int, default=5400, help="stop a notebook cell after this many seconds (default 90 min)")
    args = ap.parse_args(argv)
    os.environ["ADSWAP_CELL_TIMEOUT"] = str(args.cell_timeout)
    if args.number != NUMBER:
        for k in ("T5", "T6"):
            n, ps, o = TESTS[k]; TESTS[k] = (n, [p.replace(NUMBER, args.number) for p in ps], o)

    from .cli import run_request
    if args.resume:
        out = Path(args.resume)
        meta = json.loads((out / "batch.json").read_text())
        args.source, args.tests = meta["source"], meta["tests"]
    else:
        if not args.source:
            ap.error("give a folder or CSV (or --resume)")
        out = Path("batch_runs") / datetime.now().strftime("%Y%m%d_%H%M")
        out.mkdir(parents=True, exist_ok=True)
        (out / "batch.json").write_text(json.dumps({"source": args.source, "tests": args.tests, "started": datetime.now().isoformat()}))
    say = Tee(out / "batch.log")
    rows = plan_rows(args)
    done_ids = set()
    res_path, acc_path = out / "results.csv", out / "check_accuracy.csv"
    if res_path.exists():
        done_ids = {r["run_id"] for r in csv.DictReader(open(res_path))}
    acc_done = {r["creative"] for r in csv.DictReader(open(acc_path))} if acc_path.exists() else set()
    say(f"Batch {out}: {len(rows)} test(s), {len(done_ids)} already done")

    def write_row(path, cols, row):
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new: w.writeheader()
            w.writerow(row)

    t0 = time.time()
    for k, (creative, test, tname, prompts, opts) in enumerate(rows, 1):
        for step_i, prompt in enumerate(prompts):
            run_id = f"{Path(creative).stem}__{test}" + (f"_{step_i + 1}" if len(prompts) > 1 else "")
            if run_id in done_ids:
                continue
            say(f"\n{'#' * 80}\n[{k}/{len(rows)}] {Path(creative).name} · {test} {tname}: \"{prompt}\"   "
                f"(batch running {round((time.time() - t0) / 60)} min)\n{'#' * 80}")
            frm = None if (opts.get("chain") and step_i > 0) else opts.get("from", "original")
            try:
                R = run_request(creative, prompt, from_v=frm, yes=True, plan_only=opts.get("plan_only", False), say=say)
            except Exception as e:                           # never stop the batch
                say(traceback.format_exc())
                R = {"creative": creative, "prompt": prompt, "outcome": "error", "error": f"{type(e).__name__}: {e}",
                     "started": "", "seconds": 0}
            write_row(res_path, COLUMNS, row_of(R, run_id, test, tname))
            with open(out / "runs.jsonl", "a") as f:
                f.write(json.dumps({k_: v for k_, v in R.items() if not k_.startswith("_")}, default=str) + "\n")
            if R.get("_before_score") is None and R.get("audit_job"):
                try:
                    R["_before_score"] = json.loads((Path("workspace") / R["audit_job"] / "audit" / "scorecard.json").read_text())
                except Exception:
                    pass
            if Path(creative).name not in acc_done and R.get("_before_score") and R.get("based_on") == "original":
                for cr in check_rows(creative, R["_before_score"]):
                    write_row(acc_path, list(cr), cr)
                acc_done.add(Path(creative).name)
            say(f">>> {run_id}: {R['outcome']}" + (f" · requested fixed: {verify(R)[0]}" if R["outcome"] == "done" else "")
                + (f" · {R.get('error', '')}" if R.get("error") else ""))
            if R["outcome"] in ("failed", "error", "blocked") and opts.get("chain"):
                break
    write_review(out)
    summarize(out, say)
    return 0


def write_review(out):
    res = list(csv.DictReader(open(out / "results.csv"))) if (out / "results.csv").exists() else []
    lines = ["# What to watch", "", "Fill person_looks_right (yes / minor / no), person_score_1_5 and person_notes in the Runs tab.", ""]
    for r in res:
        if r["outcome"] != "done":
            continue
        lines += [f"## {r['run_id']}  ({r['test_name']})", f"- file: `{r['output_file']}`",
                  f"- look at: {LOOK_AT.get(r['test'].split('_')[0], 'the change asked for')}"]
        if r["needs_a_look"]:
            lines.append(f"- the tool flagged: {r['needs_a_look']}")
        if r["requested_fixed"] in ("no", "partial"):
            lines.append(f"- the re-check says the request was NOT fully met: {r['fix_detail']}")
        lines.append("")
    (out / "review.md").write_text("\n".join(lines))


def summarize(out, say):
    res = list(csv.DictReader(open(out / "results.csv"))) if (out / "results.csv").exists() else []
    if not res:
        return
    say(f"\n{'=' * 80}\nBATCH SUMMARY  ({out})")
    by = {}
    for r in res:
        by.setdefault(r["test"].split("_")[0], []).append(r)
    say(f"{'test':<6}{'runs':>5}{'done':>6}{'fixed':>7}{'partial':>9}{'not fixed':>11}{'failed':>8}{'blocked':>9}{'other':>7}  avg min")
    for t, rs in sorted(by.items()):
        c = lambda f: sum(1 for r in rs if f(r))
        mins = [float(r["minutes"]) for r in rs if r["minutes"]]
        say(f"{t:<6}{len(rs):>5}{c(lambda r: r['outcome'] in ('done', 'plan_only')):>6}{c(lambda r: r['requested_fixed'] == 'yes'):>7}"
            f"{c(lambda r: r['requested_fixed'] == 'partial'):>9}{c(lambda r: r['requested_fixed'] == 'no'):>11}"
            f"{c(lambda r: r['outcome'] in ('failed', 'error')):>8}{c(lambda r: r['outcome'] == 'blocked'):>9}"
            f"{c(lambda r: r['outcome'] in ('nothing_to_do', 'not_understood', 'stopped')):>7}  {sum(mins) / max(1, len(mins)):.1f}")
    fails = [r for r in res if r["outcome"] in ("failed", "error")]
    if fails:
        say("\nFailures:")
        for r in fails:
            say(f"  {r['run_id']}: {r['failed_step']} - {r['error'][:160]}")
    say(f"\nFiles: {out / 'results.csv'}, {out / 'check_accuracy.csv'}, {out / 'review.md'}")
