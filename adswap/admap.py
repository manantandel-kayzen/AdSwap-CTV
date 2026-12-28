"""Ad map: every piece of on-screen text, when it shows and where.

    python -m adswap map creatives/WeCall_Ad3.mp4          # prints the table (and caches it)

    from adswap.admap import build, find
    M = build("creatives/x.mp4")                           # cached in workspace/admap/<file fingerprint>.json
    find(M, "CALL NOW")                                    # elements whose text matches

Frames are read every 0.5 s (a frame that did not change is not read again) with the same OCR engine as the
audit. Readings of the same text in the same place are joined into one element with its time ranges.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .media import probe

CACHE = Path("workspace") / "admap"
STEP_S = 0.5          # seconds between frames read
MIN_CONF = 0.6
GAP_S = 1.01          # same element missing for longer than this = a new time range


def _ocr():
    from rapidocr_onnxruntime import RapidOCR
    r = RapidOCR()

    def ocr(img):
        res, _ = r(img)
        out = []
        for b, t, s in res or []:
            b = np.asarray(b, np.float32)
            out.append((t, float(s), [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max())]))
        return out
    return ocr


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u > 0 else 0.0


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def _sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def _join_words(lines):
    """OCR can split one line of text into pieces ("BREAKING" + "NEWS"): join pieces on the same line with a
    word-sized gap. Separate items (e.g. "CALL NOW" and the number, a wider gap) stay separate."""
    lines = sorted(lines, key=lambda l: l[2][0])
    out = []
    for tx, c, bx in lines:
        for k, (t2, c2, b2) in enumerate(out):
            h = min(bx[3] - bx[1], b2[3] - b2[1])
            vov = min(bx[3], b2[3]) - max(bx[1], b2[1])
            gap = bx[0] - b2[2]
            ratio = (bx[3] - bx[1]) / max(1.0, b2[3] - b2[1])
            if vov >= 0.6 * h and 0.7 <= ratio <= 1.4 and -0.2 * h <= gap <= 0.6 * h:
                out[k] = (t2 + " " + tx, min(c, c2), [b2[0], min(b2[1], bx[1]), max(b2[2], bx[2]), max(b2[3], bx[3])])
                break
        else:
            out.append((tx, c, list(bx)))
    return out


def elements_from_samples(samples, step_s, dur):
    """[(t, [(text, conf, box)])] -> elements: the same text in the same place joined, with its time ranges."""
    els = []
    for t, lines in samples:
        for tx, c, bx in lines:
            best = None
            for e in els:
                if t - e["last_t"] > GAP_S + 3 * step_s:
                    continue
                if _iou(e["last_box"], bx) > 0.35 and _sim(e["last_text"], tx) >= 0.6:
                    best = e
                    break
            if best is None:
                best = {"texts": Counter(), "samples": [], "last_t": t, "last_box": bx, "last_text": tx}
                els.append(best)
            best["texts"][tx] += 1
            best["samples"].append((t, bx, c))
            best.update(last_t=t, last_box=bx, last_text=tx)
    out = []
    for i, e in enumerate(sorted(els, key=lambda e: e["samples"][0][0])):
        runs, cur = [], [e["samples"][0]]
        for s in e["samples"][1:]:
            if s[0] - cur[-1][0] > GAP_S:
                runs.append(cur); cur = [s]
            else:
                cur.append(s)
        runs.append(cur)
        rr = []
        for r in runs:
            bxs = np.array([s[1] for s in r])
            last_t = samples[-1][0] if samples else 0
            rr.append({"start": 0.0 if r[0][0] <= 1e-6 else max(0.0, r[0][0] - step_s / 2),
                       "end": dur if r[-1][0] >= last_t - 1e-6 else min(dur, r[-1][0] + step_s / 2),
                       "box": [float(bxs[:, 0].min()), float(bxs[:, 1].min()), float(bxs[:, 2].max()), float(bxs[:, 3].max())],
                       "box_median": np.median(bxs, axis=0).round(1).tolist()})
        text = e["texts"].most_common(1)[0][0]
        hs = [s[1][3] - s[1][1] for s in e["samples"]]
        out.append({"id": f"t{i + 1}", "text": text, "runs": rr, "seconds": round(sum(r["end"] - r["start"] for r in rr), 1),
                    "height_px": round(float(np.median(hs)), 1), "conf": round(float(np.mean([s[2] for s in e["samples"]])), 3)})
    return out


def build(video, step_s=STEP_S, say=print, force=False):
    from .history import fingerprint
    CACHE.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(video)
    cf = CACHE / f"{fp[:16]}_{step_s}_v2.json"
    if cf.exists() and not force:
        return json.loads(cf.read_text())
    meta = probe(video)
    W, H = meta["width"], meta["height"]
    say(f"Mapping the on-screen text ({meta['duration']:.0f} s, a frame every {step_s} s) ...")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps=1/{step_s}", "-pix_fmt", "bgr24",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    ocr = _ocr()
    fs = W * H * 3
    samples, prev, prev_lines, k = [], None, [], 0
    while True:
        b = p.stdout.read(fs)
        if len(b) < fs:
            break
        img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        t = k * step_s
        small = img[::8, ::8].astype(np.int16)
        if prev is not None and np.abs(small - prev).mean() < 0.6:
            lines = prev_lines                      # nothing changed: same text as before
        else:
            lines = _join_words([(tx, c, bx) for tx, c, bx in ocr(img) if c >= MIN_CONF and norm(tx)])
        samples.append((t, lines))
        prev, prev_lines = small, lines
        k += 1
        if k % 40 == 0:
            say(f"  {t:.0f} s")
    p.wait()
    out = elements_from_samples(samples, step_s, meta["duration"])
    M = {"file": str(video), "fingerprint": fp, "width": W, "height": H, "duration": dur, "step_s": step_s, "elements": out}
    cf.write_text(json.dumps(M, indent=1))
    return M


def _score(q, t):
    qw = q.split()
    if q == t:
        return 1.0
    if (qw and all(w in t.split() for w in qw)) or q in t:
        return 0.95
    score = SequenceMatcher(None, q, t).ratio()
    # a long element whose start reads like the query ("Sponsored by X" vs "Sponsored by X. Not affiliated...")
    return max(score, SequenceMatcher(None, q, t[:len(q) + 3]).ratio() * 0.97)


def _same_line(a, b):
    ra, rb = a["runs"][0], b["runs"][0]
    ba, bb = ra["box_median"], rb["box_median"]
    h = min(ba[3] - ba[1], bb[3] - bb[1])
    vov = min(ba[3], bb[3]) - max(ba[1], bb[1])
    gap = bb[0] - ba[2]
    tov = min(ra["end"], rb["end"]) - max(ra["start"], rb["start"])
    shorter = min(ra["end"] - ra["start"], rb["end"] - rb["start"])
    return vov >= 0.4 * h and -0.5 * h <= gap <= 4 * h and tov >= 0.5 * shorter


def find(M, query, min_score=0.75):
    """Elements matching the words (case and punctuation ignored): containing all the words, or very similar.
    Words the map read as separate pieces on one line ("BREAKING" + "NEWS") are matched together."""
    q = norm(query)
    hits = []
    for e in M["elements"]:
        t = norm(e["text"])
        if t:
            sc = _score(q, t)
            if sc >= min_score:
                hits.append((sc, [e]))
    if not hits or max(h[0] for h in hits) < 0.95:
        els = [e for e in M["elements"] if norm(e["text"])]
        for a in els:
            for b in els:
                if a is b or not _same_line(a, b):
                    continue
                sc = _score(q, norm(a["text"] + " " + b["text"]))
                if sc >= max(min_score, max((h[0] for h in hits), default=0) + 0.05):
                    hits.append((sc, [a, b]))
    hits.sort(key=lambda x: -x[0])
    out, seen = [], set()
    if hits and len(hits[0][1]) == 2:              # the best match is a pair: use exactly that pair
        return hits[0][1]
    for _, es in hits:
        for e in es:
            if e["id"] not in seen:
                seen.add(e["id"]); out.append(e)
    return out


def table(M):
    from .edits import fmt_t
    rows = []
    for e in M["elements"]:
        when = ", ".join(f"{fmt_t(r['start'])}-{fmt_t(r['end'])}" for r in e["runs"][:4]) + (" ..." if len(e["runs"]) > 4 else "")
        b = e["runs"][0]["box_median"]
        rows.append(f"{e['id']:>4}  {e['text'][:48]:<48}  {when:<32}  x{int(b[0])} y{int(b[1])}  ~{int(e['height_px'])} px")
    return "\n".join(rows)


def main(argv):
    if not argv:
        print("usage: python -m adswap map <creative>")
        return 2
    M = build(argv[0], force="--fresh" in argv)
    print(f"\n{len(M['elements'])} pieces of text on screen in {Path(argv[0]).name}:\n")
    print(f"{'id':>4}  {'text':<48}  {'on screen':<32}  {'where':<11}  height")
    print(table(M))
    print("\nUse the words in a plan, e.g.  \"position\": {\"over\": \"" + (M["elements"][0]["text"][:30] if M["elements"] else "CALL NOW") + "\"}")
    return 0
