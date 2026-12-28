"""AdSwap command line.

    python -m adswap <creative> "<prompt>" [--from vN] [--fix-format] [--yes] [--plan-only]

Every run: check the creative against the guidelines -> understand the prompt -> plan (what was asked + what must
go with it + TV loudness) -> ask -> run only those steps -> check the result again -> save <name>_vN.mp4 and a
plain-language entry in output/<name>/CHANGELOG.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .catalog import CHANGE_LABEL, STEP_LABEL, dashed, hint, plain
from .history import Lineage, _now, fingerprint
from .planner import BAD, build
from .prompt import parse
from .reader import read, show as show_reading, summarize

WORK = Path("workspace")
ROOT = Path.cwd()                                   # run from the project folder (notebooks run with it as their folder)
NB_DIR = ROOT / "notebooks" if (ROOT / "notebooks").is_dir() else ROOT


# ----------------------------------------------------------------------------------------------- running notebooks
class StepFailed(RuntimeError):
    pass


def run_notebook(name, job_id, env, log_to=None):
    """Execute <name>.ipynb headless (same kernel / venv as this command). The executed copy is kept in the job."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    nb = nbformat.read(NB_DIR / f"{name}.ipynb", as_version=4)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ["ADSWAP_JOB"] = job_id
    os.environ["MPLBACKEND"] = "Agg"
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=int(os.environ.get("ADSWAP_CELL_TIMEOUT", "0")) or None, kernel_name="python3", extra_arguments=["--IPKernelApp.log_level=ERROR"], resources={"metadata": {"path": str(ROOT)}}).execute()
        err = None
    except CellExecutionError as e:
        err = e
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        out = WORK / job_id / "runs"
        if (WORK / job_id).exists():
            out.mkdir(exist_ok=True)
            nbformat.write(nb, out / f"{name}.ipynb")
    if err is not None:
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(err)).strip().splitlines()
        last = next((l for l in reversed(msg) if l.strip() and not l.startswith(" ")), msg[-1] if msg else "error")
        raise StepFailed(f"{STEP_LABEL.get(name, name)} ({name}) stopped: {last[:300]}\n"
                         f"   details: {WORK / job_id / 'runs' / (name + '.ipynb')} and {WORK / job_id / 'logs' / (name + '.log')}")
    return time.time() - t0


def job_json(job_id):
    return json.loads((WORK / job_id / "job.json").read_text())


def scorecard(job_id):
    return json.loads((WORK / job_id / "audit" / "scorecard.json").read_text())


def new_job_id(tag):
    return datetime.now().strftime(f"job_%Y%m%d_%H%M%S_{tag}_") + secrets.token_hex(2)


def audit_file(path, env, tag, say):
    """01 + 02 on a file -> job id (a new job)."""
    jid = new_job_id(tag)
    e = {**env, "ADSWAP_VIDEO": str(Path(path).resolve()), "ADSWAP_NEW_JOB_ID": jid}
    say(f"  reading the creative ...")
    run_notebook("01_ingest", jid, e)
    say(f"  checking it against the guidelines ...")
    run_notebook("02_audit", jid, e)
    return jid


def copy_job(src, tag):
    """Reuse an earlier audit (same file): copy its job folder under a new id."""
    jid = new_job_id(tag)
    shutil.copytree(WORK / src, WORK / jid, ignore=shutil.ignore_patterns("runs"))
    j = job_json(jid); j["job_id"] = jid; j["reused_audit_from"] = src
    (WORK / jid / "job.json").write_text(json.dumps(j, indent=2, default=str))
    return jid


# ----------------------------------------------------------------------------------------------- printing
def fmt_dur(s):
    s = int(s)
    return f"~{max(1, round(s / 60))} min" if s >= 60 else f"~{s} s"


def show_plan(P, score, base_label):
    c = score.get("counts", {})
    print(f"\nCreative ({base_label}): {score.get('verdict')}  -  {c.get('pass', 0)} pass, {c.get('fail', 0)} fail, "
          f"{c.get('warn', 0)} to review")
    print("\nPlan:")
    for ch, why in P.items:
        label = CHANGE_LABEL.get(ch, {"voice": "number in the voice", "lips": "lip sync"}.get(ch, ch))
        mark = "✓" if why == "requested" else "+"
        print(f"  {mark} {label:<40} ({why})")
    for s in P.skipped:
        print(f"  - {s}")
    for n in P.notes:
        print(f"  ! {n}")
    if P.suggestions:
        print("\nNot doing (missing per the pay-per-call CTV creative guidelines):")
        for s, h in P.suggestions:
            print(f"  - {s}  →  {h}")
    print(f"\nSteps: {', '.join(STEP_LABEL[s] for s in P.steps)}")
    print(f"Estimated time: {fmt_dur(P.seconds)}")


# ----------------------------------------------------------------------------------------------- results in plain words
def describe(P, J, before):
    done, auto, review = [], [], []
    chk_before = {c["id"]: c for c in before.get("checks", [])}
    for ch, why in P.items:
        target = done if why == "requested" else auto
        if ch == "swap":
            vr = J.get("status", {}).get("video")
            new = dashed(J.get("replacement_number") or "")
            old = dashed(J.get("original_number") or "")
            where = []
            if vr == "replaced": where.append("on screen")
            if J.get("status", {}).get("audio", "").startswith("replaced"):
                n = len((J.get("audio_replace") or {}).get("per_occurrence", {}))
                where.append(f"in the voice ({n} mention{'s' if n != 1 else ''})")
            target.append(f"Number changed {old} → {new}" + (f" ({', '.join(where)})" if where else ""))
        elif ch == "voice":
            if J.get("status", {}).get("audio", "").startswith("replaced"):
                target.append("Number re-voiced in the presenter's voice (she says it, so it has to match the screen)")
        elif ch == "lips":
            ls = J.get("status", {}).get("lipsync")
            if ls in ("done", "flagged"):
                target.append("Lips re-synced to the new number")
            elif ls == "skipped":
                review.append(f"lip sync skipped: {(J.get('lipsync') or {}).get('reason', '')}")
        elif ch in ("format", "length"):
            for e in (J.get("conform") or {}).get("edits", []):
                if (ch == "format") == bool(re.search(r"fps|resolution", e)):
                    target.append(e[0].upper() + e[1:])
        elif ch == "bar":
            b = (J.get("finish") or {}).get("bar") or {}
            was = chk_before.get("number_first", {}).get("measured", "")
            if b.get("frames_drawn"):
                target.append(f"Number bar added wherever the number was missing ({was}), in the ad's own style")
        elif ch.startswith("disclaimer:"):
            d = (J.get("finish") or {}).get("disclaimer_strip") or {}
            if d:
                target.append(f"Disclaimer strip {d['where']}: \"{' · '.join(d['text'])}\"")
        elif ch == "mention":
            v = (J.get("finish") or {}).get("extra_voice") or {}
            if v:
                at = ", ".join(f"{int(t) // 60}:{int(t) % 60:02d}" for t in v["placed_s"])
                target.append(f"\"{v['text']}\" added at {at} (end card), in the presenter's voice")
        elif ch == "master":
            q = J.get("final_qa", {}).get("loudness (CTV)", {})
            target.append(f"Loudness set to TV standard ({q.get('detail', '-16 LUFS')})")
    review += (J.get("finish") or {}).get("review", [])
    review += (J.get("conform") or {}).get("review", [])
    for k, v in (J.get("final_qa") or {}).items():
        if not v["passed"] and not k.startswith("06c finish"):
            review.append(f"final check '{k}': {v['detail']}")
    return done, auto, review


# ----------------------------------------------------------------------------------------------- main
def run_request(creative, prompt, from_v=None, fix_format=False, yes=False, plan_only=False, say=print,
                req=None, reading=None, label=None):
    """One request on one creative. Returns a result record (used by the command line and by batch runs).

    outcome: done | failed | blocked | nothing_to_do | not_understood | plan_only | stopped | error
    """
    t_start = time.time()
    R = {"creative": str(creative), "prompt": prompt, "from": from_v or "latest", "outcome": None, "started": _now()}

    def finish(outcome, **kw):
        R.update(kw, outcome=outcome, seconds=round(time.time() - t_start))
        return R

    src = Path(creative)
    if not src.exists():
        say(f"not found: {src}")
        return finish("error", error=f"not found: {src}")
    for nb in ("01_ingest", "02_audit", "07_qa_export"):
        if not (NB_DIR / f"{nb}.ipynb").exists():
            say(f"run this from the project folder (the one with the notebooks/ folder; {nb}.ipynb not found)")
            return finish("error", error="not run from the project folder")
    WORK.mkdir(exist_ok=True)

    # 1. which creative / version
    L, v_of_file, _ = Lineage.for_file(src)
    R["name"] = L.name
    if from_v:
        base_v = 0 if from_v.lower() in ("original", "v0", "0") else int(from_v.lower().lstrip("v"))
        if base_v and not L.version(base_v):
            say(f"{L.name} has no v{base_v}")
            return finish("error", error=f"no v{base_v}")
    elif v_of_file:
        base_v = v_of_file                       # a version file was given: build on that one
    else:
        base_v = L.latest()                      # the original was given: build on the latest version
    base_file = L.file_of(base_v)
    base_label = "original" if base_v == 0 else f"v{base_v}"
    R["based_on"] = base_label
    say(f"{L.name}: building on {base_label} ({base_file.name}); history in {L.dir}/")

    # 2. understand the prompt (AI reader, checked by code; or the rules reader). A request already read by
    #    run_prompt (one of several versions) is passed in as req.
    if req is None:
        prev = L.audit_job(base_v)
        sc = None
        if prev and (WORK / prev / "audit" / "scorecard.json").exists():
            sc = scorecard(prev)
        reading = read(prompt, summarize(sc))
        show_reading(reading, say)
        if reading.questions:
            return finish("needs_info", questions=reading.questions, reader=reading.source)
        if len(reading.versions) > 1:
            say("\nThis asks for several versions - run it from the command line (one prompt makes all of them).")
            return finish("not_understood", reader=reading.source)
        req = reading.versions[0] if reading.versions else parse(prompt)
        if not reading.versions:
            req.changes, req.everything = [], False
            req.not_automated = [w for w, _ in reading.cannot_do]
            req.warnings = list(reading.warnings)
    if reading is not None:
        R["reader"] = reading.source
        R["understood_as"] = (reading.understood_as[reading.versions.index(req)]
                              if req in reading.versions else "")
        R["reader_disagreements"] = reading.disagreements
        R["cannot_do"] = [f"{w} ({y})" for w, y in reading.cannot_do]
    if label:
        R["version_label"] = label
    R["understood"] = list(req.changes) + (["everything"] if req.everything else [])
    R["new_number"] = req.new_number
    R["warnings"] = req.warnings + [f"not automated: {x}" for x in req.not_automated]
    if reading is None:                          # (the AI reader's notes were already shown)
        for w in req.warnings:
            say(f"! {w}")
        if req.not_automated:
            say(f"! not automated (needs a person): {', '.join(req.not_automated)}")
    if not req.changes and not req.everything and reading is not None and reading.source == "ai":
        say("\nNothing in this request can be done automatically yet - no new version made.")
        return finish("not_understood")
    if not req.changes and not req.everything:
        say("\nNothing I can do automatically was found in the request. I understand:\n"
            '  "change the number to 1-800-555-0100"   "add the number bar"   "add the paid advertisement disclaimer"\n'
            '  "add a disclaimer \\"...\\""   "say the number one more time"   "fix the length" / "make it 119 seconds"\n'
            '  "fix the format"   "make it campaign ready"')
        return finish("not_understood")

    # 3. check the base against the guidelines (reuse the check of that exact file if we have it)
    state = L.state(base_v)
    env0 = {"ADSWAP_NEW_NUMBER": dashed(req.new_number or state.get("number") or "")}
    say("\nChecking the creative ...")
    try:
        prev = L.audit_job(base_v)
        if prev and (WORK / prev / "audit" / "scorecard.json").exists():
            jid = copy_job(prev, f"v{L.next_v()}")
            say("  (re-using the check made when this version was created)")
        else:
            jid = audit_file(base_file, env0, f"v{L.next_v()}", say)
            if base_v == 0:
                L.data.setdefault("audits", {})["0"] = jid; L.save()
        before = scorecard(jid)
    except Exception as e:
        msg = str(e) if isinstance(e, StepFailed) else f"{type(e).__name__}: {e}"
        say(f"\nFAILED while checking the creative: {msg}")
        return finish("failed", error=msg.splitlines()[0], failed_step="check (01/02)")
    R["audit_job"] = jid
    R["before"] = before.get("counts")
    R["before_verdict"] = before.get("verdict")

    # 4. plan
    P = build(req, before, lineage=state, fix_format=fix_format)
    show_plan(P, before, base_label)
    R.update(plan=[f"{c} ({w})" for c, w in P.items], steps=list(P.steps), skipped=P.skipped, notes=P.notes,
             blockers=P.blockers, suggestions=[s for s, _ in P.suggestions], estimate_s=P.seconds)
    if P.blockers:
        say("\nCan't do this:")
        for b in P.blockers: say(f"  x {b}")
        return finish("blocked")
    if not any(c != "master" for c in P.changes()):
        say("\nNothing to change - what was asked is already there. No new version made.")
        return finish("nothing_to_do")
    if plan_only:
        say("\n(plan only - nothing changed)")
        return finish("plan_only")
    if not yes and input("\nProceed? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        say("Stopped. Nothing changed.")
        return finish("stopped")

    # 5. run
    env = {**env0, **P.env}
    v = L.next_v()
    step_times, step = {}, None
    try:
        for i, step in enumerate(P.steps, 1):
            say(f"[{i}/{len(P.steps)}] {STEP_LABEL[step]} ...")
            dt = run_notebook(step, jid, env)
            step_times[step] = round(dt)
            say(f"      done in {fmt_dur(dt)[1:]}")
        step = "save"
        J = job_json(jid)
        final = WORK / jid / J["artifacts"]["final"]
        out = L.dir / f"{L.name}_v{v}.mp4"
        shutil.copy2(final, out)
        say(f"\nSaved {out}")

        # 6. check the result
        step = "check of the result"
        say("Checking the result against the guidelines ...")
        chk_job = audit_file(out, {"ADSWAP_NEW_NUMBER": env.get("ADSWAP_NEW_NUMBER", "")}, f"v{v}check", say)
        after = scorecard(chk_job)
    except Exception as e:
        msg = str(e) if isinstance(e, StepFailed) else f"{type(e).__name__}: {e}"
        L.add_failure({"time": _now(), "prompt": prompt, "based_on": base_v, "error": msg.splitlines()[0], "job": jid})
        say(f"\nFAILED: {msg}")
        if not isinstance(e, StepFailed):
            traceback.print_exc()
        say(f"Logged in {L.dir / 'CHANGELOG.md'}")
        return finish("failed", error=msg.splitlines()[0], failed_step=step, step_times=step_times)

    # 7. report + version
    done, auto, review = describe(P, J, before)
    if not done:                                     # nothing that was asked for actually happened: no new version
        out.unlink(missing_ok=True)
        why = (review[0] if review else "the requested change made no difference")
        L.add_failure({"time": _now(), "prompt": prompt, "based_on": base_v, "error": f"nothing was changed - {why}", "job": jid})
        say(f"\nNOTHING CHANGED: {why}\nNo new version made. Logged in {L.dir / 'CHANGELOG.md'}")
        return finish("failed", error=f"nothing was changed - {why}", failed_step="result", review=review,
                      step_times=step_times, _before_score=before, _plan_changes=list(P.changes()))
    fixed = set(P.changes())
    still = [(plain(c), hint(c)) for c in after.get("checks", []) if c["status"] in BAD
             and not (c["id"] in ("loudness", "loudness_range", "true_peak"))]
    open_n = len(still) + len(review)
    if after.get("verdict") == "CAMPAIGN READY" and not review:
        status = "campaign-ready"
    else:
        status = f"edited, not campaign-ready ({open_n} item{'s' if open_n != 1 else ''} open)"
    ar = J.get("audio_replace") or {}
    fin = (J.get("finish") or {}).get("extra_voice") or {}
    entry = {"v": v, "file": out.name, "time": _now(), "prompt": prompt, "based_on": base_v, "job": jid, "check_job": chk_job,
             "understood_as": R.get("understood_as") or "", "version_label": label or "", "reader": R.get("reader", "rules"),
             "cannot_do": R.get("cannot_do", []),
             "changes": list(fixed), "done": done, "auto": auto, "skipped": P.skipped, "suggestions": still, "review": review,
             "status": status, "seconds": round(time.time() - t_start),
             "number": J.get("replacement_number") or state.get("number") or (before.get("numbers_on_screen") or [{}])[0].get("number"),
             "spoken_text": ar.get("spoken_text") or state.get("spoken_text"),
             "voice_id": ar.get("eleven_voice_id") or ar.get("eleven_clone_id") or fin.get("voice_id") or state.get("voice_id"),
             "before": before.get("counts"), "after": after.get("counts")}
    L.data.setdefault("audits", {})[str(v)] = chk_job
    L.add_version(entry, fingerprint(out))

    say(f"\n{'=' * 70}\n{L.name} v{v}: {status}\n{out}")
    for t, xs in (("Done", done), ("Added automatically", auto)):
        if xs:
            say(f"{t}:"); [say(f"  - {x}") for x in xs]
    if review:
        say("Needs a look:"); [say(f"  - {r}") for r in review]
    if still:
        say("Still missing (pay-per-call CTV creative guidelines):"); [say(f"  - {s}  →  {h}") for s, h in still]
    b, c = before.get("counts", {}), after.get("counts", {})
    say(f"Guidelines: before {b.get('pass', 0)} pass / {b.get('fail', 0)} fail / {b.get('warn', 0)} review  ->  "
        f"after {c.get('pass', 0)} / {c.get('fail', 0)} / {c.get('warn', 0)}")
    say(f"Change log: {L.dir / 'CHANGELOG.md'}   ({fmt_dur(time.time() - t_start)[1:]})")
    return finish("done", version=f"v{v}", output=str(out), check_job=chk_job, status=status, done=done, auto=auto,
                  review=review, still_missing=[s for s, _ in still], after=after.get("counts"),
                  after_verdict=after.get("verdict"), step_times=step_times, final_qa=J.get("final_qa"),
                  _before_score=before, _after_score=after, _plan_changes=list(fixed))


def run_prompt(creative, prompt, from_v=None, fix_format=False, yes=False, plan_only=False, say=print):
    """Command-line entry: read the prompt once; one version -> run_request as usual; several versions ->
    each one is made from the same starting creative, one after another."""
    src = Path(creative)
    if not src.exists():
        say(f"not found: {src}")
        return [{"outcome": "error"}]
    L, v_of_file, _ = Lineage.for_file(src)
    if from_v:
        base_v = 0 if from_v.lower() in ("original", "v0", "0") else int(from_v.lower().lstrip("v"))
    else:
        base_v = v_of_file or L.latest()
    base_label = "original" if base_v == 0 else f"v{base_v}"
    prev = L.audit_job(base_v)
    sc = scorecard(prev) if prev and (WORK / prev / "audit" / "scorecard.json").exists() else None
    reading = read(prompt, summarize(sc))
    show_reading(reading, say)
    tries = 0
    while reading.questions and not yes and tries < 3:
        ans = input("\nYour answer (empty = stop): ").strip()
        if not ans:
            say("Stopped. Nothing changed.")
            return [{"outcome": "stopped"}]
        prompt = f"{prompt}\n(answer: {ans})"
        reading = read(prompt, summarize(sc))
        show_reading(reading, say)
        tries += 1
    if reading.questions:
        return [{"outcome": "needs_info", "questions": reading.questions}]
    if not reading.versions:
        say("\nNothing in this request can be done automatically yet - no new version made.")
        return [{"outcome": "not_understood"}]
    if len(reading.versions) == 1:
        return [run_request(creative, prompt, from_v, fix_format, yes, plan_only, say,
                            req=reading.versions[0], reading=reading)]
    # several versions, all from the same starting creative
    say(f"\n{len(reading.versions)} versions, each made from {base_label}:")
    controls = [i for i, R_ in enumerate(reading.versions) if not R_.changes and not R_.everything]
    for i in controls:
        say(f"  {i + 1}. {reading.labels[i]}: no changes - use {L.file_of(base_v).name} as it is")
    if not yes and not plan_only and input("\nMake them? (each one shows its plan; the rest run without asking) [Y/n] "
                                           ).strip().lower() not in ("", "y", "yes"):
        say("Stopped. Nothing changed.")
        return [{"outcome": "stopped"}]
    results = []
    for i, (R_, lab) in enumerate(zip(reading.versions, reading.labels)):
        if i in controls:
            results.append({"outcome": "control", "version_label": lab, "output": str(L.file_of(base_v))})
            continue
        say(f"\n================ version {i + 1}/{len(reading.versions)}: {lab} ================")
        results.append(run_request(creative, prompt, base_label, fix_format, True, plan_only, say,
                                   req=R_, reading=reading, label=lab))
    say("\nSummary:")
    for i, r in enumerate(results):
        say(f"  {i + 1}. {reading.labels[i]:<30} {r.get('outcome'):<14} {r.get('version') or ''} {r.get('error') or ''}")
    return results


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "batch":
        from .batch import main as batch_main
        return batch_main(argv[1:])
    if argv and argv[0] == "edit":
        from .editcli import main as edit_main
        return edit_main(argv[1:])
    if argv and argv[0] == "map":
        from .admap import main as map_main
        return map_main(argv[1:])
    if argv and argv[0] == "test-prompts":
        from .prompt_tests import main as pt_main
        return pt_main(argv[1:])
    ap = argparse.ArgumentParser(prog="adswap", description="Edit a pay-per-call CTV creative from a prompt.  "
                                 "Also: 'adswap edit <creative> <plan.json>', 'adswap map <creative>', 'adswap batch ...', 'adswap test-prompts'.")
    ap.add_argument("creative", help="the video (the original, or any version made by adswap)")
    ap.add_argument("prompt", help='what to change, e.g. "change the number to 1-800-555-0100"')
    ap.add_argument("--from", dest="from_v", help="build on this version (v1, v2 ... or 'original'); default: the latest")
    ap.add_argument("--fix-format", action="store_true", help="also convert to 30 fps / 1920x1080 if needed")
    ap.add_argument("--yes", "-y", action="store_true", help="don't ask before running")
    ap.add_argument("--plan-only", action="store_true", help="check + plan only, change nothing")
    a = ap.parse_args(argv)
    res = run_prompt(a.creative, a.prompt, a.from_v, a.fix_format, a.yes, a.plan_only)
    codes = {"done": 0, "plan_only": 0, "nothing_to_do": 0, "stopped": 0, "control": 0, "not_understood": 2,
             "needs_info": 2, "blocked": 3}
    return max(codes.get(r.get("outcome"), 1) for r in res)
