"""python -m adswap edit <creative> <plan.json> [--plan-only] [--yes] [--only 2,7] [--from original|vN] [--encode match|high]

Makes every version in the plan from the same starting file (the original unless the plan or --from says
otherwise). Each version is saved as output/<name>/<name>_vN.mp4 with a before/after preview
(<name>_vN_preview.jpg), a check report, and an entry in the change log. A summary of the whole plan is written
to output/<name>/<plan>_versions.md.

  --only 2,7      make only those versions (numbers as listed in the plan)
  --encode high   high quality instead of the original's bitrate (default: match the original)
  --keep-failed   keep a version whose removal failed its check (default: not saved; the options are listed)
"""
from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path

from .edits import PLAN_HELP, PlanError, fmt_t, load
from .history import Lineage, _now, fingerprint
from .media import probe


def _spans(h, n=3):
    """'0:00-0:14, 1:22-1:29' for an ad-map element"""
    return ", ".join(fmt_t(r["start"]) + "-" + fmt_t(r["end"]) for r in h["runs"][:n])


def _base(L, v_of_file, from_v):
    if from_v:
        return 0 if str(from_v).lower() in ("original", "v0", "0") else int(str(from_v).lower().lstrip("v"))
    return v_of_file or 0


def main(argv):
    ap = argparse.ArgumentParser(prog="adswap edit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=PLAN_HELP)
    ap.add_argument("creative")
    ap.add_argument("plan")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--yes", "-y", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--from", dest="from_v")
    ap.add_argument("--encode", default="match", choices=["match", "high"])
    ap.add_argument("--keep-failed", action="store_true", help="save a version even if a removal failed its check")
    a = ap.parse_args(argv)

    src = Path(a.creative)
    if not src.exists():
        print(f"not found: {src}"); return 1
    L, v_of_file, _ = Lineage.for_file(src)
    raw_from = a.from_v
    try:
        import json
        pdata = json.loads(Path(a.plan).read_text())
        raw_from = raw_from or (pdata.get("from") if isinstance(pdata, dict) else None)
    except Exception:
        pass
    base_v = _base(L, v_of_file, raw_from)
    if base_v and not L.version(base_v):
        print(f"{L.name} has no v{base_v}"); return 1
    base_file = L.file_of(base_v)
    base_label = "original" if base_v == 0 else f"v{base_v}"
    meta = probe(base_file)
    try:
        plan = load(a.plan, base_file, meta["duration"])
    except PlanError as e:
        print(f"Plan problem: {e}\n{PLAN_HELP}"); return 2
    only = {int(x) for x in a.only.split(",")} if a.only else None
    allow_partial = bool(pdata.get("allow_partial")) if isinstance(pdata, dict) else False

    print(f"{L.name}: {len(plan.versions)} version(s) from {base_label} ({base_file.name}: {meta['width']}x{meta['height']}, "
          f"{meta['fps']:.3f} fps, {fmt_t(meta['duration'])}, {meta['vcodec']} {(meta.get('v_bitrate') or 0) / 1e6:.2f} Mbit/s)")
    M = None
    if any(e.op in ("add_text", "remove", "replace_text", "restyle", "captions") for v in plan.versions for e in v.edits):
        from .admap import build, find
        M = build(base_file)
    todo = []
    print("\nPlan:")
    for i, v in enumerate(plan.versions, 1):
        skip = only is not None and i not in only
        head = f"  {i}. {v.label}" + ("   (not selected)" if skip else "")
        print(head)
        if v.control:
            print("       no changes - re-encoded with the same settings as the other versions")
        for e in v.edits:
            print(f"       - {e.describe()}")
            if e.op == "add_text" and e.over and M is not None:
                hits = find(M, e.over)
                if hits:
                    if e.text == "@same":
                        print(f"           text read from the screen: \"{hits[0]['text']}\"  (check the spelling)")
                    for h in hits[:3]:
                        r0 = h["runs"][0]
                        print(f"           covers \"{h['text'][:50]}\"  ({_spans(h)})")
                else:
                    v.problem = v.problem or f"no on-screen text matches \"{e.over}\" (see: python3 -m adswap map {src})"
        if v.problem:
            print(f"       x problem: {v.problem}")
            print("       -> version skipped until the plan is fixed")
            continue
        for e in v.edits:
            if e.op in ("remove", "replace_text", "restyle") and e.target and M is not None:
                hits = find(M, e.target)
                if hits and e.op == "restyle" and not e.text:
                    print(f"           text read from the screen: \"{hits[0]['text']}\"  (give \"text\" to set it exactly)")
                if hits:
                    print("           finds " + ", ".join(f"\"{h['text'][:40]}\" ({_spans(h)})" for h in hits[:3]))
                else:
                    v.problem = v.problem or f"no on-screen text matches \"{e.target}\" (see: python3 -m adswap map {src})"
        if v.problem and not getattr(v, "_shown", False):
            v._shown = True
            print(f"       x problem: {v.problem}")
            print("       -> version skipped until the plan is fixed")
            continue
        for op, why in v.unsupported:
            print(f"       x can't do yet: {op} - {why}")
        if v.unsupported and not allow_partial:
            print("       -> version skipped (it would not test what it is meant to test)")
            continue
        if not skip:
            todo.append((i, v))
    if not todo:
        print("\nNothing to make."); return 0
    est = sum(max(1.0, meta["duration"] / 60) for _ in todo)
    if any(e.op == "remove" for _, v in todo for e in v.edits):
        print("Removals over moving footage are filled frame by frame (LaMa) - those versions take longer "
              "(roughly 0.3-1 s per frame filled).")
    print(f"\nWill make {len(todo)} version(s), about {est:.0f}-{2 * est:.0f} min. Sound and loudness are kept as in the original.")
    if a.plan_only:
        print("(plan only - nothing changed)"); return 0
    if not a.yes and input("Proceed? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("Stopped. Nothing changed."); return 0

    from .render import make_version
    results = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, v in todo:
        n = L.next_v()
        out = L.dir / f"{L.name}_v{n}.mp4"
        job = Path("workspace") / f"{stamp}_{L.name}_v{n}_edit"
        print(f"\n[{i}] {v.label} -> {out.name}")
        t0 = time.time()
        try:
            rep = make_version(base_file, v, out, M, job, encode=a.encode)
        except Exception as e:
            import traceback
            job.mkdir(parents=True, exist_ok=True)
            (job / "error.txt").write_text(traceback.format_exc())
            out.unlink(missing_ok=True)
            print(f"   FAILED: {e}")
            L.add_failure({"time": _now(), "prompt": f"plan {Path(a.plan).name}: {v.label}", "based_on": base_v,
                           "error": str(e).splitlines()[0][:300], "job": job.name})
            results.append((i, v.label, None, "failed", str(e).splitlines()[0][:120], None))
            continue
        failed_rm = [c for c in rep["checks"] if not c["ok"] and c["check"].startswith(("removed:", "fill steady"))]
        if failed_rm and not a.keep_failed:
            keep = job / f"failed_{out.name}"
            shutil.move(str(out), keep)
            if rep["previews"]:
                shutil.copy2(rep["previews"][0], job / "failed_preview.jpg")
            why = "; ".join(f"{c['check']}: {c['detail']}" for c in failed_rm)
            print(f"   REMOVAL NOT CLEAN - no version saved: {why}")
            print("   Options (change the plan and run this version again with --only):")
            print("     - cover it instead: an add_text with a solid box over it, e.g. "
                  "{\"op\": \"add_text\", \"text\": \" \", \"box\": \"solid dark\", \"position\": {\"over\": \"<words>\"}, \"when\": \"element\"}")
            print("     - try the other fill: \"fill\": \"lama\" or \"fill\": \"opencv\"")
            print(f"     - keep it anyway to judge by eye: --keep-failed   (the attempt is in {keep})")
            L.add_failure({"time": _now(), "prompt": f"plan {Path(a.plan).name}: {v.label}", "based_on": base_v,
                           "error": f"removal not clean - {why}"[:300], "job": job.name})
            results.append((i, v.label, None, "removal not clean", why[:160], None))
            continue
        prev = None
        if rep["previews"]:
            prev = L.dir / f"{L.name}_v{n}_preview.jpg"
            shutil.copy2(rep["previews"][0], prev)
        bad = [f"{c['check']}: {c['detail']}" for c in rep["checks"] if not c["ok"]]
        eye = rep.get("by_eye", [])
        entry = {"v": n, "file": out.name, "time": _now(), "prompt": f"plan {Path(a.plan).name}: {v.label}",
                 "based_on": base_v, "job": job.name,
                 "status": "done" if not bad and not eye else "done - needs a look" if bad else "done - check the removal by eye",
                 "seconds": round(time.time() - t0), "version_label": v.label,
                 "done": rep["done"] or ["no changes (control) - same encode settings as the other versions"],
                 "review": bad + eye, "notes": rep["notes"], "cannot_do": [f"{o} ({w})" for o, w in v.unsupported],
                 "checks": rep["checks"]}
        L.add_version(entry, fingerprint(out))
        for c in rep["checks"]:
            print(f"   {'PASS ' if c['ok'] else 'CHECK'} {c['check']}: {c['detail']}")
        for nt in rep["notes"]:
            print(f"   note: {nt}")
        for nt in eye:
            print(f"   CHECK BY EYE: {nt}")
        print(f"   saved {out}" + (f"  (preview {prev.name})" if prev else "") + f"  {round(time.time() - t0)} s")
        results.append((i, v.label, out.name, "ok" if not bad and not eye else "needs a look" if bad else "check by eye",
                        "; ".join(bad + eye)[:160], prev.name if prev else ""))

    summ = L.dir / f"{Path(a.plan).stem}_versions.md"
    lines = [f"# {Path(a.plan).name} on {L.name} ({base_label})", "", f"Made {datetime.now():%d %b %Y %H:%M}", "",
             "| # | Version | File | Result | Notes | Preview |", "|---|---|---|---|---|---|"]
    lines += [f"| {i} | {lab} | {f or '-'} | {r} | {nt} | {p or ''} |" for i, lab, f, r, nt, p in results]
    for i, v in enumerate(plan.versions, 1):
        if v.problem:
            lines.append(f"| {i} | {v.label} | - | not made | plan problem: {v.problem} | |")
        elif v.unsupported and not allow_partial:
            lines.append(f"| {i} | {v.label} | - | not made | can't do yet: {', '.join(o for o, _ in v.unsupported)} | |")
    summ.write_text("\n".join(lines) + "\n")
    print(f"\nSummary: {summ}")
    for i, lab, f, r, nt, p in results:
        print(f"  {i}. {lab:<34} {f or '-':<24} {r}")
    return 0 if all(r[3] in ("ok", "check by eye") for r in results) else 1
