"""Edit engine: make one version of a creative from a plan version, then check it.

One pass over the video: every frame is decoded in the file's own YUV format, edits are drawn only where they
apply (added text / boxes, an inserted clip), and the frame is encoded with the same codec, profile, bitrate,
frame rate and colour tags as the original. Pixels outside the edits are never colour-converted. The sound is
copied untouched unless an inserted clip asks for its own sound or silence. No loudness change.

Checks afterwards (qa_report.md in the job folder):
  same length (frame count), size, frame rate, codec  |  sound untouched (decoded md5)  |  picture outside the
  edits unchanged (PSNR vs the original)  |  every edit is there (PSNR vs what was drawn)  |  added text is
  readable (OCR)  |  added text does not cover other on-screen text (ad map)  |  inserted clip length vs range
"""
from __future__ import annotations

import glob
import json
import math
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .admap import find, norm
from . import fill as FILL
from .edits import fmt_t
from .media import audio_md5, count_frames, full_range, matrix, probe, read_frames_yuv, run, yuv_to_bgr

FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
             str(Path.home() / "Library/Fonts"), "/usr/share/fonts"]
FONT_FALLBACKS = ["Arial Bold", "Helvetica", "DejaVuSans-Bold", "LiberationSans-Bold"]
PSNR_OUTSIDE_MIN = 35.0      # picture outside the edits vs the original (re-encode noise only)
PSNR_EDIT_MIN = 30.0         # each edit vs what was drawn (after encoding)
QA_SAMPLES = 12


# ----------------------------------------------------------------------------------------------- fonts / text
def _font_files():
    return sorted({f for d in FONT_DIRS for ext in ("ttf", "otf", "ttc")
                   for f in glob.glob(f"{d}/**/*.{ext}", recursive=True)})


def resolve_font(name):
    """'Arial Bold' -> (file, index). Falls back to a common bold sans."""
    files = _font_files()
    key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    for cand in [name] + FONT_FALLBACKS:
        if not cand:
            continue
        if Path(cand).exists():
            return cand, 0, cand
        k = key(cand)
        exact = [f for f in files if key(Path(f).stem) == k]
        loose = [f for f in files if k in key(Path(f).stem)]
        for f in exact + loose:
            if f.endswith(".ttc"):                 # pick the face whose style matches (e.g. Helvetica Bold)
                want_bold = "bold" in k
                for i in range(16):
                    try:
                        fam, style = ImageFont.truetype(f, 20, index=i).getname()
                    except Exception:
                        break
                    if ("bold" in style.lower()) == want_bold or i == 0 and not want_bold:
                        return f, i, f"{fam} {style}"
            return f, 0, " ".join(ImageFont.truetype(f, 20).getname())
    raise RuntimeError("no usable font found")


def size_for_cap_height(font_file, index, cap_px):
    lo, hi = 4, 1000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        b = ImageFont.truetype(font_file, mid, index=index).getbbox("H")
        lo, hi = (mid, hi) if b[3] - b[1] <= cap_px else (lo, mid)
    return lo


def render_text_layer(E, frame_w, min_box=None):
    """-> RGBA float32 (h, w, 4) in 0-1, and info. min_box = (w, h) the box must cover (the old element)."""
    ff, idx, fname = resolve_font(E.font)
    size = size_for_cap_height(ff, idx, E.height_px)
    font = ImageFont.truetype(ff, size, index=idx)
    pad = E.box["padding_px"] if E.box else 0
    notes = []
    max_w = frame_w - 2 * max(20, E.margin_px if not E.over else 20)
    while font.getlength(E.text) + 2 * pad > max_w and size > 8:      # too wide: shrink (reported)
        size -= 1
        font = ImageFont.truetype(ff, size, index=idx)
    if size < size_for_cap_height(ff, idx, E.height_px):
        hb = font.getbbox("H")
        notes.append(f"text too wide for the picture at {E.height_px} px - made smaller ({hb[3] - hb[1]} px)")
    top = font.getbbox("H")[1]
    bottom = max(font.getbbox("gjpqy,")[3], font.getbbox(E.text)[3])
    tw, th = int(math.ceil(font.getlength(E.text))), bottom - top
    bw, bh = tw + 2 * pad, th + 2 * pad
    if E.box_width == "full":
        bw = frame_w
    elif isinstance(E.box_width, int):
        bw = max(bw, E.box_width)
    if min_box:
        bw, bh = max(bw, int(min_box[0])), max(bh, int(min_box[1]))
    bw, bh = min(bw + bw % 2, frame_w), bh + bh % 2
    txt = Image.new("L", (bw, bh), 0)
    tx = {"left": pad, "right": bw - pad - tw, "center": (bw - tw) // 2}[E.align]
    ImageDraw.Draw(txt).text((tx, (bh - th) // 2 - top), E.text, font=font, fill=255)
    at = np.asarray(txt, np.float32)[..., None] / 255
    ct = np.array(E.color, np.float32) / 255
    if E.box:
        ab = np.full((bh, bw, 1), E.box["opacity"], np.float32)
        cb = np.array(E.box["color"], np.float32) / 255
    else:
        ab = np.zeros((bh, bw, 1), np.float32); cb = np.zeros(3, np.float32)
    a = at + ab * (1 - at)
    col = np.where(a > 0, (ct * at + cb * ab * (1 - at)) / np.maximum(a, 1e-6), 0)
    hb = font.getbbox("H")
    info = {"font": fname, "font_size": size, "cap_height_px": hb[3] - hb[1], "text_w": tw, "box": (bw, bh)}
    return np.concatenate([col, a], axis=2).astype(np.float32), info, notes


# ----------------------------------------------------------------------------------------------- RGBA -> YUV layer
def _rgb_to_yuv(rgb, mtx, full):
    kr, kb = (0.2126, 0.0722) if mtx == "bt709" else (0.299, 0.114)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = kr * r + (1 - kr - kb) * g + kb * b
    cb = (b - y) / (2 * (1 - kb)); cr = (r - y) / (2 * (1 - kr))
    if full:
        return y * 255, 128 + cb * 255, 128 + cr * 255
    return 16 + y * 219, 128 + cb * 224, 128 + cr * 224


class Layer:
    """A drawn RGBA picture placed at (x, y), ready to composite on yuv420p planes."""

    def __init__(self, rgba, x, y, meta):
        W, H = meta["width"], meta["height"]
        h, w = rgba.shape[:2]
        x, y = int(x) - int(x) % 2, int(y) - int(y) % 2
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)   # clip to the picture
        rgba = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
        self.x, self.y = x0, y0
        self.h, self.w = rgba.shape[:2]
        self.h -= self.h % 2; self.w -= self.w % 2
        rgba = rgba[:self.h, :self.w]
        self.rgba = rgba
        Yf, Uf, Vf = _rgb_to_yuv(rgba[..., :3], matrix(meta), full_range(meta))
        a = rgba[..., 3]
        a2 = a.reshape(self.h // 2, 2, self.w // 2, 2).mean((1, 3))
        wsum = lambda P: (P * a).reshape(self.h // 2, 2, self.w // 2, 2).sum((1, 3)) / np.maximum(a2 * 4, 1e-6)
        self.planes = []
        for P, A in ((Yf, a), (wsum(Uf), a2), (wsum(Vf), a2)):
            A8 = np.round(A * 255).astype(np.uint16)
            self.planes.append((np.round(np.clip(P, 0, 255)).astype(np.uint16) * A8, 255 - A8))

    def rect(self):
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def apply(self, Y, U, V):
        for k, (P, (fa, inv)) in enumerate(zip((Y, U, V), self.planes)):
            s = 1 if k == 0 else 2
            x, y = self.x // s, self.y // s
            roi = P[y:y + fa.shape[0], x:x + fa.shape[1]]
            roi[...] = ((fa + roi.astype(np.uint16) * inv + 127) // 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------- placing edits
def _named_xy(pos, bw, bh, W, H, m):
    xs = {"left": m, "center": (W - bw) // 2, "right": W - bw - m}
    ys = {"top": m, "center": (H - bh) // 2, "bottom": H - bh - m}
    v, _, h = pos.partition("-")
    if pos in ("left", "right"):
        return xs[pos], ys["center"]
    if pos == "center":
        return xs["center"], ys["center"]
    return xs[h or "center"], ys[v]


def resolve_text_edit(E, M, meta):
    """add_text -> [{'layer', 'windows': [(t0, t1)], 'covers': [element ids]}], info, notes"""
    W, H = meta["width"], meta["height"]
    notes, targets = [], []
    if E.over:
        if M is None:
            raise RuntimeError("position 'over' needs the ad map")
        hits = find(M, E.over)
        if not hits:
            raise RuntimeError(f"no on-screen text matching \"{E.over}\" (run: python -m adswap map <creative>)")
        targets = hits
        if E.text == "@same":
            E.text = hits[0]["text"]
            notes.append(f"text taken from the screen (OCR): \"{E.text}\" - check the spelling")
    placements = []
    if targets:
        runs = [(r, e) for e in targets for r in e["runs"]]
        pad_cover = 6
        if E.when_element:          # the map reads every 0.5 s: cover a little longer so the old text never flashes
            dur = meta["duration"]
            groups = [(r, [(max(0.0, r["start"] - 0.25), min(dur, r["end"] + 0.25))]) for r, _ in runs]
        else:       # one place (the longest showing of the element) for the given times
            r_main = max(runs, key=lambda x: x[0]["end"] - x[0]["start"])[0]
            groups = [(r_main, list(E.when))]
            others = {tuple(np.round(r["box"], -1)) for r, _ in runs} - {tuple(np.round(r_main["box"], -1))}
            if others:
                notes.append(f"\"{E.over}\" also shows elsewhere on screen ({len(others)} other place(s)); covering "
                             f"the main one - use \"when\": \"element\" to cover every showing")
        info = None
        for r, wins in groups:
            bx = r["box"]
            ew, eh = bx[2] - bx[0] + 2 * pad_cover, bx[3] - bx[1] + 2 * pad_cover
            rgba, info, n2 = render_text_layer(E, W, min_box=(ew, eh))
            notes += n2
            h, w = rgba.shape[:2]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            # keep the element's own alignment: left-third text grows to the right, right-third to the left
            if E.box_width == "full":
                x = 0
            elif cx < W / 3:
                x = int(bx[0] - pad_cover - (E.box["padding_px"] if E.box else 0) // 2)
            elif cx > 2 * W / 3:
                x = int(bx[2] + pad_cover + (E.box["padding_px"] if E.box else 0) // 2 - w)
            else:
                x = int(round(cx - w / 2))
            placements.append({"layer": Layer(rgba, min(max(0, x), W - w), min(max(0, int(round(cy - h / 2))), H - h), meta),
                               "windows": wins, "covers": [e["id"] for e in targets],
                               "cover_boxes": [r2["box"] for e in targets for r2 in e["runs"]]})
        return placements, info, list(dict.fromkeys(notes))
    rgba, info, n2 = render_text_layer(E, W)
    h, w = rgba.shape[:2]
    if isinstance(E.position, dict):
        x, y = E.position["x"], E.position["y"]
    else:
        x, y = _named_xy(E.position, w, h, W, H, E.margin_px)
    if E.box_width == "full":
        x = 0
    placements.append({"layer": Layer(rgba, x, y, meta), "windows": list(E.when), "covers": []})
    return placements, info, n2


def clashes(pl, M, step_s=0.5, strict=False, margin=0.8):
    """Other on-screen text the added box would cover (ignores the element it is meant to cover).
    strict: keep a clear margin around other text (captions), any touch counts."""
    if M is None:
        return []
    x0, y0, x1, y1 = pl["layer"].rect()
    out = []
    def inside_target(b):          # another reading of the covered element (e.g. a partial OCR "ENDS")
        for c in pl.get("cover_boxes", []):
            iw = max(0, min(b[2], c[2]) - max(b[0], c[0])); ih = max(0, min(b[3], c[3]) - max(b[1], c[1]))
            if iw * ih >= 0.7 * max(1e-6, (b[2] - b[0]) * (b[3] - b[1])):
                return True
        return False

    for e in M["elements"]:
        if e["id"] in pl["covers"]:
            continue
        for r in e["runs"]:
            b = r["box"]
            if inside_target(b):
                continue
            if strict:
                m_ = margin * (b[3] - b[1])     # clear space kept around other text (x its height)
                b = (b[0] - m_, b[1] - m_, b[2] + m_, b[3] + m_)
            if b[0] >= x1 or b[2] <= x0 or b[1] >= y1 or b[3] <= y0:
                continue
            inter = (min(x1, b[2]) - max(x0, b[0])) * (min(y1, b[3]) - max(y0, b[1]))
            if not strict and inter < 0.15 * (b[2] - b[0]) * (b[3] - b[1]):
                continue
            for a, z in pl["windows"]:
                s, t = max(a, r["start"]), min(z, r["end"])
                if t - s >= step_s:
                    out.append(f"covers \"{e['text'][:40]}\" at {fmt_t(s)}-{fmt_t(t)}")
    return list(dict.fromkeys(out))


# ----------------------------------------------------------------------------------------------- the run
def _frames(wins, fps, n):
    return [(max(0, int(round(a * fps))), min(n, int(round(b * fps)))) for a, b in wins]


def _clip_proc(E, meta, nframes, mtx):
    W, H, fr = meta["width"], meta["height"], meta["fps_str"]
    rng = "tv" if not full_range(meta) else "pc"
    if E.fit == "contain":
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black")
    else:
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    vf += f",setsar=1,fps={fr},scale=out_color_matrix={mtx}:out_range={rng},format=yuv420p"
    is_img = Path(E.file).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    inp = ["-loop", "1", "-framerate", fr, "-i", E.file] if is_img else ["-i", E.file]
    return subprocess.Popen(["ffmpeg", "-v", "error", *inp, "-map", "0:v:0", "-vf", vf, "-frames:v", str(nframes),
                             "-f", "rawvideo", "-"], stdout=subprocess.PIPE), is_img


def _clip_duration(path):
    try:
        return float(probe(path)["duration"])
    except Exception:
        return None


def _clip_has_audio(path):
    try:
        return probe(path)["has_audio"]
    except Exception:
        return False


def _video_args(meta, encode):
    codec = {"h264": "libx264", "hevc": "libx265"}.get(meta["vcodec"], "libx264")
    a = ["-c:v", codec, "-preset", "medium", "-pix_fmt", "yuv420p"]
    br = meta.get("v_bitrate")
    if encode == "match" and br:
        a += ["-b:v", str(br), "-maxrate", str(int(br * 1.5)), "-bufsize", str(int(br * 2))]
    else:
        a += ["-crf", "16"]
    prof = (meta.get("profile") or "").lower()
    if codec == "libx264" and prof:
        p = "baseline" if "baseline" in prof else "main" if prof == "main" else "high" if "high" in prof else None
        if p:
            a += ["-profile:v", p]
    for k, flag in (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"),
                    ("color_transfer", "-color_trc"), ("color_range", "-color_range")):
        if meta.get(k) and meta[k] != "unknown":
            a += [flag, meta[k]]
    return a, codec


def clip_elements(ins, meta, fps, step_s=0.5, say=print):
    """On-screen text inside an inserted clip, as it will appear in the output (position after fitting, time in
    the ad). The clip's last frame is held if it is shorter than its range."""
    from .admap import _join_words, _ocr, elements_from_samples, MIN_CONF, norm as _n
    W, H = meta["width"], meta["height"]
    n = ins["f1"] - ins["f0"]
    proc, _ = _clip_proc(ins["edit"], meta, n, matrix(meta))
    fs = W * H * 3 // 2
    every = max(1, int(round(step_s * fps)))
    ocr = _ocr()
    samples, last, k = [], None, 0
    try:
        while k < n:
            b = proc.stdout.read(fs)
            if len(b) < fs:
                break
            if k % every == 0:
                a = np.frombuffer(b, np.uint8)
                img = yuv_to_bgr(a[:W * H].reshape(H, W), a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2),
                                 a[W * H * 5 // 4:].reshape(H // 2, W // 2), meta)
                lines = _join_words([(t, c, bx) for t, c, bx in ocr(img) if c >= MIN_CONF and _n(t)])
                last = lines
                samples.append(((ins["f0"] + k) / fps, lines))
            k += 1
    finally:
        proc.stdout.close(); proc.wait()
    t = (ins["f0"] + k) / fps
    while last is not None and t < ins["f1"] / fps - 1e-6:        # short clip: last frame held
        samples.append((t, last)); t += step_s
    els = elements_from_samples(samples, step_s, meta["duration"])
    for e in els:
        e["id"] = "clip:" + e["id"]
        for r in e["runs"]:
            r["start"] = max(r["start"], ins["f0"] / fps); r["end"] = min(r["end"], ins["f1"] / fps)
    return els


def effective_map(M, inserts, meta, fps, say=print):
    """What is on screen in the OUTPUT: the original's text except while an inserted clip covers it, plus the text
    inside inserted clips. Used to check added text against what will really be under it."""
    if M is None:
        return None
    if not inserts:
        return M
    cuts = [(x["f0"] / fps, x["f1"] / fps) for x in inserts]
    els = []
    for e in M["elements"]:
        runs = []
        for r in e["runs"]:
            segs = [(r["start"], r["end"])]
            for a, b in cuts:
                segs = [x for s0, s1 in segs for x in ((s0, min(s1, a)), (max(s0, b), s1)) if x[1] - x[0] > 0.05]
            runs += [dict(r, start=s0, end=s1) for s0, s1 in segs]
        if runs:
            els.append(dict(e, runs=runs))
    for ins in inserts:
        try:
            els += clip_elements(ins, meta, fps, say=say)
        except Exception as ex:
            say(f"    (could not read the text in {Path(ins['edit'].file).name}: {ex})")
    return dict(M, elements=els)


def _minus(frames, cuts):
    """frame ranges minus other ranges (e.g. an inserted end card)"""
    out = []
    for a, b in frames:
        segs = [(a, b)]
        for c, d in cuts:
            segs = [x for s0, s1 in segs for x in ((s0, min(s1, c)), (max(s0, d), s1)) if x[1] > x[0]]
        out += segs
    return out


def _prev_on_line(M, el, run, x_left):
    """right edge of the nearest text to the left on the same line, while it shows"""
    b = run["box"]
    h = b[3] - b[1]
    best = None
    for e in M["elements"]:
        if e is el:
            continue
        for r in e["runs"]:
            c = r["box_median"]
            if c[2] >= x_left + 2 or min(b[3], c[3]) - max(b[1], c[1]) < 0.3 * h:
                continue
            if min(r["end"], run["end"]) - max(r["start"], run["start"]) < 0.5:
                continue
            best = c[2] if best is None else max(best, c[2])
    return best


def _next_on_line(M, el, run, x_right):
    """left edge of the next piece of text to the right on the same line, while it shows"""
    b = run["box"]
    h = b[3] - b[1]
    best = None
    for e in M["elements"]:
        if e is el:
            continue
        for r in e["runs"]:
            c = r["box_median"]
            if c[0] <= x_right - 2 or min(b[3], c[3]) - max(b[1], c[1]) < 0.3 * h:
                continue
            if min(r["end"], run["end"]) - max(r["start"], run["start"]) < 0.5:
                continue
            best = c[0] if best is None else min(best, c[0])
    return best


def render_block(lines, font_file, idx, cap, color, box, align="center", line_gap=0.55):
    """Lines of text (capital letters cap px tall), optionally on a box -> RGBA float (h, w, 4)."""
    txt, cap_used = FILL.render_lines(lines, font_file, idx, cap, color, align=align, line_gap=line_gap)
    if not box:
        return txt, cap_used
    pad = int(box.get("padding_px", max(6, 0.3 * cap_used)))
    h, w = txt.shape[:2]
    H2, W2 = h + 2 * pad, w + 2 * pad
    H2, W2 = H2 + H2 % 2, W2 + W2 % 2
    out = np.zeros((H2, W2, 4), np.float32)
    out[..., :3] = np.array(box["color"], np.float32) / 255
    out[..., 3] = box["opacity"]
    at = np.zeros((H2, W2, 1), np.float32); at[pad:pad + h, pad:pad + w] = txt[..., 3:]
    ct = np.zeros((H2, W2, 3), np.float32); ct[pad:pad + h, pad:pad + w] = txt[..., :3]
    a = at + out[..., 3:] * (1 - at)
    out[..., :3] = np.where(a > 0, (ct * at + out[..., :3] * out[..., 3:] * (1 - at)) / np.maximum(a, 1e-6), 0)
    out[..., 3:] = a
    return out, cap_used


def _restyle_layer(E, j, roi, med, rgbs, g, gx, gy, col, ff, idx, fname, mask, rm, fr, meta, M):
    """The element redrawn with the requested changes (size, colour, font, place, box, words)."""
    W, H = meta["width"], meta["height"]
    fps = meta["fps"]
    old_text = j["el"]["text"]
    text = E.text or old_text
    if E.font_override:
        ff, idx, fname = resolve_font(E.font_override)
    fnt = ImageFont.truetype(ff, 100, index=idx)
    full = fnt.getbbox(old_text); capb = fnt.getbbox("H")
    cap0 = (gy.max() - gy.min() + 1) * (capb[3] - capb[1]) / max(1, full[3] - full[1])
    cap = E.height_px if E.height_px_set else cap0 * E.scale if E.scale else cap0
    color_ = E.color_override or col
    # the box: kept (its own colour, measured) when the element moves / its box is redrawn; new; or none
    box = None
    if E.box_mode == "new":
        box = E.box
    elif E.box_mode == "keep" and (E.move is not None):
        ring = mask & ~(cv2.dilate(g.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) if mask.shape == g.shape else None
        bg_src = med[ring] if ring is not None and ring.any() else None
        if bg_src is None:      # the mask is on the fill crop: measure on the detection area instead
            gm = FILL.graphic_mask(med, np.zeros(med.shape[:2], np.float32), (gx.min(), gy.min(), gx.max() + 1, gy.max() + 1),
                                   gy.max() - gy.min() + 1)
            if gm is not None:
                bg_src = med[gm & ~(cv2.dilate(g.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)]
        if bg_src is not None and len(bg_src):
            box = {"color": tuple(int(v) for v in np.median(bg_src, axis=0) * 255), "opacity": 1.0,
                   "padding_px": int(max(6, 0.35 * cap))}
    rgba, cap_used = render_block([text], ff, idx, cap, color_, box, align="left")
    h_, w_ = rgba.shape[:2]
    pad = int(box["padding_px"]) if box else 0
    # where: same place (keeping the element's alignment) unless moved
    tx0, ty0, tx1, ty1 = roi[0] + gx.min(), roi[1] + gy.min(), roi[0] + gx.max() + 1, roi[1] + gy.max() + 1
    cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
    if cx < W / 3:
        x = tx0 - pad
    elif cx > 2 * W / 3:
        x = tx1 + pad - w_
    else:
        x = cx - w_ / 2
    y = cy - h_ / 2
    mv = E.move or {}
    space_note = None
    if not mv:      # growing in place: stay inside the free space between the neighbours on the same line
        gap = 0.5 * cap
        nxt = _next_on_line(M, j["el"], j["run"], tx1)
        prv = _prev_on_line(M, j["el"], j["run"], tx0)
        lo = (prv + gap) if prv is not None else max(12, tx0 - 0.6 * cap)      # (no neighbour: stay near its edge)
        hi = (nxt - gap) if nxt is not None else W - 12
        if w_ > hi - lo:            # does not fit: grow only as much as fits (never onto the text next to it)
            f = (hi - lo) / w_
            asked = cap
            cap = max(6.0, cap * f * 0.98)
            rgba, cap_used = render_block([text], ff, idx, cap, color_, box, align="left")
            h_, w_ = rgba.shape[:2]
            x = cx - w_ / 2 if W / 3 <= cx <= 2 * W / 3 else x
            y = cy - h_ / 2
            space_note = (f"\"{text}\": {asked:.0f} px does not fit between the text around it - made "
                          f"{cap_used} px, the largest that fits ({int(hi - lo)} px of room)")
        x = min(max(x, lo), hi - w_)
    if "dx" in mv:
        x, y = x + mv["dx"], y + mv["dy"]
    elif "x" in mv:
        x, y = mv["x"], mv["y"]
    elif "named" in mv:
        x, y = _named_xy(mv["named"], w_, h_, W, H, E.margin_px)
    x, y = int(np.clip(x, 0, W - w_)), int(np.clip(y, 0, H - h_))
    lay = Layer(rgba, x, y, meta)
    pl = {"layer": lay, "windows": [(f0 / fps, f1 / fps) for f0, f1 in fr], "frames": fr, "covers": [j["el"]["id"]],
          "cover_boxes": [r2["box"] for r2 in j["el"]["runs"]], "edit": E}
    pl["text"] = text                          # for the readability check
    if space_note:
        pl["note"] = space_note
    what = [f"{cap_used} px letters (was {cap0:.0f} px)"]
    if E.color_override: what.append("colour #" + "".join(f"{v:02X}" for v in color_))
    if E.font_override: what.append(f"font {fname}")
    if E.move: what.append(f"moved to x{x}, y{y}")
    if box and E.box_mode != "keep": what.append("new box")
    elif box: what.append("its box moved with it")
    if E.box_mode == "none": what.append("box removed")
    span = f"{fmt_t(fr[0][0] / fps)}-{fmt_t(fr[-1][1] / fps)}"
    return pl, f"Restyled \"{old_text}\" -> \"{text}\", {span}: " + ", ".join(what)


def caption_layers(E, src, meta, M_eff, others, fps, N, say=print):
    """Captions edit -> overlay placements, one per caption card, kept clear of other text where possible."""
    from .captions import make_cues, read_srt, transcript_words
    W, H = meta["width"], meta["height"]
    if E.source == "speech":
        cues = make_cues(transcript_words(src, say), E.max_chars, E.max_lines)
    else:
        cues = read_srt(E.source)
    if E.range:
        cues = [dict(c, start=max(c["start"], E.range[0]), end=min(c["end"], E.range[1])) for c in cues
                if c["end"] > E.range[0] and c["start"] < E.range[1]]
    if E.case == "upper":
        cues = [dict(c, lines=[l.upper() for l in c["lines"]]) for c in cues]
    ff, idx, fname = resolve_font(E.font)
    margins = [E.margin_px + k * 80 for k in range(6)] if E.avoid else [E.margin_px]
    out, moved = [], 0
    for c in cues:
        rgba, cap_used = render_block(c["lines"], ff, idx, E.height_px, E.color, E.box)
        h_, w_ = rgba.shape[:2]
        x = (W - w_) // 2
        chosen = None
        for m in margins:
            y = H - h_ - m if E.position == "bottom" else m
            pl = {"layer": Layer(rgba, x, y, meta), "windows": [(c["start"], c["end"])], "covers": [], "edit": E,
                  "kind": "caption", "text": " ".join(c["lines"])}
            pl["frames"] = _frames(pl["windows"], fps, N)
            busy = clashes(pl, M_eff, strict=True) or _hits_overlays(pl, others)
            if not busy:
                chosen = pl
                break
            if chosen is None or m == margins[0]:
                first = pl
        if chosen is None:
            chosen = first
            chosen["clash"] = clashes(chosen, M_eff, strict=True)
        elif chosen["layer"].y != (H - h_ - margins[0] if E.position == "bottom" else margins[0]):
            moved += 1
        out.append(chosen)
    return out, fname, moved


def _hits_overlays(pl, others):
    x0, y0, x1, y1 = pl["layer"].rect()
    for o in others:
        a0, b0, a1, b1 = o["layer"].rect()
        if a0 >= x1 or a1 <= x0 or b0 >= y1 or b1 <= y0:
            continue
        if any(min(b, d) > max(a, c) for a, b in pl["frames"] for c, d in o["frames"]):
            return True
    return False


def resolve_removals(version, M, meta, src, inserts, fps, N, say=print):
    """remove / replace_text edits -> (removals, text overlays, done lines, notes)"""
    W, H = meta["width"], meta["height"]
    jobs = []
    for E in version.edits:
        if E.op not in ("remove", "replace_text", "restyle"):
            continue
        if E.target:
            hits = find(M, E.target)
            if not hits:
                raise RuntimeError(f"no on-screen text matching \"{E.target}\" (see: python3 -m adswap map)")
            for el in hits:
                for r in el["runs"]:
                    a, b = max(0.0, r["start"] - 0.25), min(meta["duration"], r["end"] + 0.25)
                    if E.range:
                        a, b = max(a, E.range[0]), min(b, E.range[1])
                    if b - a < 0.1:
                        continue
                    jobs.append({"E": E, "el": el, "run": r, "box": r["box"], "win": (a, b)})
            if not any(j["E"] is E for j in jobs):
                raise RuntimeError(f"\"{E.target}\" is not on screen in the given range")
        else:
            jobs.append({"E": E, "el": None, "run": None, "box": E.rbox, "win": E.range})
    if not jobs:
        return [], [], [], []
    # words of one target shown together ("BREAKING" + "NEWS") are removed together, as one hole: removed one at
    # a time, each fill would treat the other box as background
    merged = []
    for j in jobs:
        m = next((x for x in merged if x["E"] is j["E"] and j["E"].op == "remove" and x["run"] is not None
                  and j["run"] is not None and min(x["win"][1], j["win"][1]) - max(x["win"][0], j["win"][0])
                  >= 0.5 * min(x["win"][1] - x["win"][0], j["win"][1] - j["win"][0])), None)
        if m is None:
            j["boxes"] = [j["box"]]
            merged.append(j)
        else:
            m["boxes"].append(j["box"])
            b = m["box"]
            m["box"] = [min(b[0], j["box"][0]), min(b[1], j["box"][1]), max(b[2], j["box"][2]), max(b[3], j["box"][3])]
            m["win"] = (min(m["win"][0], j["win"][0]), max(m["win"][1], j["win"][1]))
            m["run"] = {**m["run"], "start": max(m["run"]["start"], j["run"]["start"]), "end": min(m["run"]["end"], j["run"]["end"])}
    jobs = merged
    # sample frames while each element shows (not its first / last moments: it may be animating)
    for j in jobs:
        a, b = j["win"]
        if j["run"] is not None:          # well inside the time the element is fully on screen
            a, b = max(a, j["run"]["start"]), min(b, j["run"]["end"])
        a2, b2 = (a + 0.6, b - 0.6) if b - a > 1.6 else ((a + b) / 2, (a + b) / 2)
        j["samples"] = sorted({int(round(t * fps)) for t in np.linspace(a2, b2, 9)} & set(range(N)))
        bx = j["box"]
        th = max(8.0, bx[3] - bx[1])
        E_ = j["E"]
        if E_.rbox:
            mode = "box"
        elif E_.op == "replace_text":
            mode = "text"
        elif E_.op == "restyle":       # moving it or changing its box: the box goes too; otherwise only the letters
            mode = "graphic" if (E_.move or E_.box_mode != "keep") else "text"
        else:
            mode = E_.what
        e = (64 if mode == "box" else 1.6 * th + 16 if mode == "text" else 4 * th + 80)
        j["mode"] = mode
        if mode == "graphic":            # banners can run the whole width: look across the picture
            j["roi"] = FILL._even((0, bx[1] - e, W, bx[3] + e), W, H)
        else:
            j["roi"] = FILL._even((bx[0] - e, bx[1] - e, bx[2] + e, bx[3] + e), W, H)
    # around each start / end: every frame (to find exactly when a still graphic comes and goes)
    for j in jobs:
        if j["run"] is None:
            continue
        a, b = j["win"]
        j["edges"] = sorted({k for t0 in (j["run"]["start"], j["run"]["end"])
                             for k in range(int((t0 - 0.6) * fps), int((t0 + 0.6) * fps) + 1)} & set(range(N)))
    frames = read_frames_yuv(src, sorted({k for j in jobs for k in j["samples"] + j.get("edges", [])}), meta)
    cuts = [(x["f0"], x["f1"]) for x in inserts]
    removals, overlays, done, notes = [], [], [], []
    for j in jobs:
        E, roi = j["E"], j["roi"]
        rgbs = [FILL.yuv_roi_to_rgb(*frames[k], roi, meta) for k in j["samples"] if k in frames]
        bx = j["box"]
        tb = (bx[0] - roi[0], bx[1] - roi[1], bx[2] - roi[0], bx[3] - roi[1])
        tbs = [(b[0] - roi[0], b[1] - roi[1], b[2] - roi[0], b[3] - roi[1]) for b in j.get("boxes", [bx])]
        fr = _minus(_frames([j["win"]], fps, N), cuts)
        if not fr:
            continue
        label = f"\"{E.target}\"" if E.target else "the area"
        # other text on screen at the same time inside this area (its bar / box must not be copied into the hole)
        tids = {id(x) for x in (find(M, E.target) if E.target else [])}
        others = []
        for el2 in M["elements"]:
            if id(el2) in tids:
                continue
            for r2 in el2["runs"]:
                if min(r2["end"], j["win"][1]) - max(r2["start"], j["win"][0]) < 0.5 * (j["win"][1] - j["win"][0]):
                    continue
                b2 = r2["box_median"]
                if b2[2] < roi[0] or b2[0] > roi[2] or b2[3] < roi[1] or b2[1] > roi[3]:
                    continue
                others.append((b2[0] - roi[0], b2[1] - roi[1], b2[2] - roi[0], b2[3] - roi[1]))
        rm, how, n2, mask, med = FILL.plan_removal(label, rgbs, roi, tbs, j["mode"], fr, meta, Layer,
                                                   engine_pref=E.fill, say=say, only_color=E.only_color,
                                                   other_boxes=others)
        if rm.kind == "static" and j.get("edges"):
            # a still graphic: on screen exactly when the frame matches it (no early / late fill patch)
            x0r, y0r, x1r, y1r = rm.rect
            area = (cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            ref = med if med.shape[:2] == mask.shape else None
            if ref is None:
                ref = np.median(np.stack([FILL.yuv_roi_to_rgb(*frames[k], rm.rect, meta) for k in j["samples"]
                                          if k in frames]), axis=0)
            on = {}
            for k in j["edges"]:
                if k in frames:
                    cur = FILL.yuv_roi_to_rgb(*frames[k], rm.rect, meta)
                    on[k] = float(np.abs(cur - ref)[area].mean()) * 255 < 8
            a_f, b_f = fr[0][0], fr[-1][1]
            starts = [k for k in sorted(on) if abs(k - j["run"]["start"] * fps) <= 0.6 * fps]
            ends = [k for k in sorted(on) if abs(k - j["run"]["end"] * fps) <= 0.6 * fps]
            first_on = next((k for k in starts if on[k] and all(on.get(k + d, True) for d in (1, 2))), None)
            last_on = next((k for k in reversed(ends) if on[k] and all(on.get(k - d, True) for d in (1, 2))), None)
            if first_on is not None and j["run"]["start"] > 0.3:
                a_f = max(a_f, first_on) if first_on > a_f else first_on
            if last_on is not None and j["run"]["end"] < meta["duration"] - 0.3:
                b_f = last_on + 1
            fr = _minus([(a_f, b_f)], cuts)
            rm.frames = fr
        j["frames"] = fr
        rm.target = E.target if E.op == "remove" else (j["el"]["text"] if j["el"] else None)
        rm.edit = E
        removals.append(rm)
        notes += n2
        ys, xs = np.where(mask)
        span = f"{fmt_t(j['win'][0])}-{fmt_t(j['win'][1])}"
        if E.op == "remove":
            ox, oy = rm.rect[0], rm.rect[1]
            done.append(f"Removed {label} at x{ox + xs.min()}-{ox + xs.max()}, y{oy + ys.min()}-{oy + ys.max()}, "
                        f"{span} ({how})")
            continue
        # ---- replace_text: the new words in the old look (measured on the whole detection area)
        med = np.median(np.stack(rgbs), axis=0)
        g = FILL.glyph_mask(med, (tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2), 0)
        gy, gx = np.where(g)
        if not len(gx):
            raise RuntimeError(f"could not find the letters of \"{E.target}\"")
        crop = g[gy.min():gy.max() + 1, gx.min():gx.max() + 1]
        core = cv2.erode(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        col = E.color_override or tuple(int(v) for v in np.median(med[core if core.any() else g], axis=0) * 255)
        old_text = j["el"]["text"]
        if E.font_override:
            ff, idx, fname = resolve_font(E.font_override)
        else:
            sc, ff, idx = FILL.match_font(crop, old_text)
            if ff is None or sc < 0.25:
                ff, idx, fname = resolve_font("Arial Bold")
                notes.append(f"{label}: no close font match - using {fname}")
            else:
                fname = " ".join(ImageFont.truetype(ff, 20, index=idx).getname())
        if E.op == "restyle":
            pl, line = _restyle_layer(E, j, roi, med, rgbs, g, gx, gy, col, ff, idx, fname, mask, rm, fr, meta, M)
            overlays.append(pl)
            done.append(line)
            continue
        # cap height of the old letters (their full height includes any descenders)
        fnt = ImageFont.truetype(ff, 100, index=idx)
        full = fnt.getbbox(old_text); capb = fnt.getbbox("H")
        cap0 = (gy.max() - gy.min() + 1) * (capb[3] - capb[1]) / max(1, full[3] - full[1])
        # the space: the bar / box around the letters, up to the next text on the line
        luma = np.stack(rgbs) @ np.array([0.299, 0.587, 0.114], np.float32) * 255
        spread = np.median(np.abs(luma - np.median(luma, axis=0)), axis=0) * 1.4826
        grect, _ = FILL.graphic_rect(med, spread, (gx.min(), gy.min(), gx.max() + 1, gy.max() + 1),
                                     (int(8 * cap0), int(1.2 * cap0)))
        left = roi[0] + gx.min()
        nxt = _next_on_line(M, j["el"], j["run"], roi[0] + gx.max())
        right = min(roi[0] + grect[2] - 0.15 * cap0, (nxt - 0.7 * cap0) if nxt else W - 40)
        avail_w = max(20, right - left)
        avail_h = max(cap0 * 1.3, (grect[3] - grect[1]) - 0.3 * cap0)
        if E.fit_mode == "one_line":
            from PIL import ImageFont as _F
            lines, cap = [E.text], cap0
        else:
            lines, cap = FILL.fit_text(E.text, ff, idx, cap0, avail_w, avail_h)
        rgba, cap_used = FILL.render_lines(lines, ff, idx, cap, col, align="left")
        h_, w_ = rgba.shape[:2]
        cy = roi[1] + ((grect[1] + grect[3]) / 2 if len(lines) > 1 else (gy.min() + gy.max()) / 2)
        lay = Layer(rgba, left, int(round(cy - h_ / 2)), meta)
        pl = {"layer": lay, "windows": [(f0 / fps, f1 / fps) for f0, f1 in fr], "frames": fr, "covers": [j["el"]["id"]],
              "cover_boxes": [r2["box"] for r2 in j["el"]["runs"]], "edit": E}
        pl["clash"] = clashes(pl, M)
        overlays.append(pl)
        size = f"{cap_used} px letters (original {cap0:.0f} px)" + (f", on {len(lines)} lines" if len(lines) > 1 else "")
        done.append(f"Replaced \"{old_text}\" with \"{E.text}\", {span}: font {fname}, colour "
                    f"#{''.join(f'{v:02X}' for v in col)}, {size}")
        if cap_used < 0.75 * cap0:
            notes.append(f"\"{E.text}\" is longer than \"{old_text}\": made smaller to fit ({size}) - check it reads well")
    return removals, overlays, done, notes


def make_version(src, version, out_path, M, job_dir, encode="match", say=print):
    """Make one version. Returns a report dict (checks, notes, done, previews)."""
    t0 = time.time()
    meta = probe(src)
    pre_notes = []
    if (meta.get("pix_fmt") or "").startswith("yuvj"):      # decoded to yuv420p = limited range: tag it that way
        meta["color_range"] = "tv"
    elif meta.get("pix_fmt") and meta["pix_fmt"] != "yuv420p":
        pre_notes.append(f"original is {meta['pix_fmt']}; versions are yuv420p (8-bit 4:2:0, the usual for CTV)")
    W, H, fps, N = meta["width"], meta["height"], meta["fps"], meta["nb_frames"]
    mtx = matrix(meta)
    job_dir.mkdir(parents=True, exist_ok=True)
    rep = {"label": version.label, "done": [], "notes": list(pre_notes), "checks": [], "previews": [], "edits": []}

    # 1. resolve every edit
    overlays, inserts = [], []
    for E in version.edits:
        if E.op == "add_text":
            pls, info, notes = resolve_text_edit(E, M, meta)
            for pl in pls:
                pl["frames"] = _frames(pl["windows"], fps, N)
                pl["edit"] = E
                overlays.append(pl)
            rep["notes"] += notes
            rep["edits"].append({"what": E.describe(), "font": info["font"], "cap_height_px": info["cap_height_px"],
                                 "box_px": info["box"], "places": [p["layer"].rect() for p in pls]})
            rep["done"].append(E.describe() + f" [font {info['font']}, letters {info['cap_height_px']} px]")
        elif E.op == "insert_clip":
            f0, f1 = _frames([E.range], fps, N)[0]
            cd = _clip_duration(E.file)
            is_img = Path(E.file).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
            if cd and not is_img and abs(cd - (f1 - f0) / fps) > 0.25:
                rep["notes"].append(f"{Path(E.file).name} is {cd:.2f} s, the range is {(f1 - f0) / fps:.2f} s - "
                                    + ("last frame held" if cd < (f1 - f0) / fps else "clip cut at the end of the range"))
            if E.audio == "clip" and not _clip_has_audio(E.file):
                rep["notes"].append(f"{Path(E.file).name} has no sound - silence used")
                E.audio = "silence"
            inserts.append({"edit": E, "f0": f0, "f1": f1})
            rep["edits"].append({"what": E.describe(), "frames": [f0, f1]})
            rep["done"].append(E.describe())

    # removals / text replacements (after inserts are known: they never paint over an inserted clip)
    # what will really be on screen (original text hidden under inserted clips + the clips' own text)
    M_eff = effective_map(M, inserts, meta, fps, say)
    removals, rep_overlays, rdone, rnotes = resolve_removals(version, M, meta, src, inserts, fps, N, say)
    overlays = rep_overlays + overlays            # replaced text first, added text on top
    for pl in overlays:
        strict = pl.get("edit") is not None and pl["edit"].op in ("restyle", "replace_text")
        pl["clash"] = clashes(pl, M_eff, strict=strict, margin=0.25)
    for E in version.edits:
        if E.op != "captions":
            continue
        caps, fname, moved = caption_layers(E, src, meta, M_eff, overlays, fps, N, say)
        for pl in caps:
            pl.setdefault("clash", [])
        overlays += caps
        rep["done"].append(f"Captions: {len(caps)} cards, {E.height_px} px, font {fname}"
                           + (f"; {moved} moved up / down to stay clear of other text" if moved else ""))
    rep["done"] += rdone
    rep["notes"] += rnotes

    # QA sample frames: spread over the ad + inside every edit
    qa_idx = set(np.linspace(0, N - 1, QA_SAMPLES).round().astype(int).tolist())
    ncap = 0
    for pl in overlays:
        if pl.get("kind") == "caption":
            ncap += 1
            if ncap > 3:
                continue
        for a, b in pl["frames"][:3]:
            if b > a:
                qa_idx |= {a, (a + b) // 2}
    for ins in inserts:
        qa_idx |= {ins["f0"], (ins["f0"] + ins["f1"]) // 2, max(ins["f0"], ins["f1"] - 1)}
    for rm in removals:
        a, b = rm.frames[0]
        m_ = (a + b) // 2
        rm.qa = [m_, min(b - 1, m_ + 1)]
        qa_idx |= set(rm.qa)
    qa_idx = {i for i in qa_idx if 0 <= i < N}
    expected = {}

    # 2. sound
    a_args, a_inputs, audio_kept = [], [], True
    changing = [i for i in inserts if i["edit"].audio != "keep"]
    if meta["has_audio"] and changing:
        audio_kept = False
        sr, lay = meta["sample_rate"], meta["channel_layout"]
        fmt = f"aformat=sample_rates={sr}:channel_layouts={lay}"
        parts, labels, cur, k_in = [], [], 0.0, 2
        for i in sorted(changing, key=lambda i: i["f0"]):
            s, e = i["f0"] / fps, i["f1"] / fps
            if s > cur:
                parts.append(f"[1:a]atrim={cur}:{s},asetpts=PTS-STARTPTS,{fmt}[s{len(labels)}]"); labels.append(f"[s{len(labels)}]")
            d = e - s
            if i["edit"].audio == "clip":
                a_inputs += ["-i", i["edit"].file]
                parts.append(f"[{k_in}:a]atrim=0:{d},asetpts=PTS-STARTPTS,{fmt},apad=whole_dur={d}[s{len(labels)}]")
                k_in += 1
            else:
                parts.append(f"anullsrc=r={sr}:cl={lay},atrim=0:{d}[s{len(labels)}]")
            labels.append(f"[s{len(labels)}]")
            cur = e
        parts.append(f"[1:a]atrim=start={cur},asetpts=PTS-STARTPTS,{fmt}[s{len(labels)}]"); labels.append(f"[s{len(labels)}]")
        parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1[aout]")
        acodec = {"aac": "aac", "mp3": "libmp3lame", "opus": "libopus", "ac3": "ac3"}.get(meta["acodec"], "aac")
        a_args = ["-filter_complex", ";".join(parts), "-map", "[aout]", "-c:a", acodec, "-ar", str(sr),
                  "-ac", str(meta["channels"])] + (["-b:a", str(meta["a_bitrate"])] if meta.get("a_bitrate") else [])
    elif meta["has_audio"]:
        a_args = ["-map", "1:a:0", "-c:a", "copy"]

    # 3. decode -> edit -> encode
    v_args, codec = _video_args(meta, encode)
    rng = "pc" if full_range(meta) else "tv"
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:v:0", "-pix_fmt", "yuv420p",
                            "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    enc_cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
               "-framerate", meta["fps_str"], "-i", "-", "-i", str(src), *a_inputs, "-map", "0:v:0", *v_args,
               *a_args, "-map_metadata", "1", "-movflags", "+faststart", str(out_path)]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    fs = W * H * 3 // 2
    buf, cbuf = bytearray(fs), bytearray(fs)
    plane = lambda b: (np.frombuffer(b, np.uint8, W * H).reshape(H, W),
                       np.frombuffer(b, np.uint8, W * H // 4, W * H).reshape(H // 2, W // 2),
                       np.frombuffer(b, np.uint8, W * H // 4, W * H * 5 // 4).reshape(H // 2, W // 2))
    active_clip, clip_ok, i = None, False, 0
    say(f"  {version.label}: {N} frames ...")
    try:
        while True:
            n = dec.stdout.readinto(buf)
            if n < fs:
                break
            orig = bytes(buf) if i in qa_idx else None
            ins = next((x for x in inserts if x["f0"] <= i < x["f1"]), None)
            if ins is not None:
                if active_clip is not ins:
                    if active_clip is not None and active_clip.get("proc"):
                        active_clip["proc"].stdout.close(); active_clip["proc"].wait()
                    ins["proc"], _ = _clip_proc(ins["edit"], meta, ins["f1"] - ins["f0"], mtx)
                    active_clip, clip_ok = ins, False
                got = ins["proc"].stdout.readinto(cbuf)
                if got == fs:
                    clip_ok = True
                elif not clip_ok:
                    raise RuntimeError(f"could not read {Path(ins['edit'].file).name}")
                buf[:] = cbuf                      # (a short clip: the last frame is held)
            Y, U, V = plane(buf)
            for rm in removals:
                if rm.active(i):
                    rm.apply(Y, U, V, Layer)
                    if rm.kind == "dynamic" and rm.frames_done % 150 == 0:
                        say(f"    filling {rm.label}: frame {i} ({fmt_t(i / fps)})")
            for pl in overlays:
                if any(a <= i < b for a, b in pl["frames"]):
                    pl["layer"].apply(Y, U, V)
            if orig is not None:
                expected[i] = (orig, bytes(buf))
            enc.stdin.write(buf)
            i += 1
            if i % 600 == 0:
                say(f"    {i}/{N}")
    finally:
        enc.stdin.close()
        dec.wait()
        if active_clip is not None and active_clip.get("proc"):
            active_clip["proc"].stdout.close(); active_clip["proc"].wait()
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("encode failed: " + enc.stderr.read().decode(errors="replace")[-500:])
    rep["seconds_render"] = round(time.time() - t0)

    # 4. checks
    chk = lambda name, ok, detail: rep["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
    out_meta = probe(out_path)
    n_src, n_out = count_frames(src), count_frames(out_path)
    chk("same length", n_src == n_out, f"{n_out} frames vs {n_src} ({n_out / fps:.2f} s)")
    same = all(out_meta[k] == meta[k] for k in ("width", "height"))
    chk("same size", same, f"{out_meta['width']}x{out_meta['height']}")
    chk("same frame rate", out_meta["fps_str"] == meta["fps_str"], f"{out_meta['fps']:.3f} fps")
    chk("same codec", out_meta["vcodec"] == meta["vcodec"] or codec == "libx264",
        f"{out_meta['vcodec']} {out_meta.get('profile') or ''} (original {meta['vcodec']} {meta.get('profile') or ''})")
    if meta.get("v_bitrate") and out_meta.get("v_bitrate"):
        rep["notes"].append(f"video bitrate {out_meta['v_bitrate'] / 1e6:.2f} Mbit/s (original {meta['v_bitrate'] / 1e6:.2f})")
    if meta["has_audio"]:
        if audio_kept:
            m1, m2 = audio_md5(src), audio_md5(out_path)
            chk("sound untouched", m1 is not None and m1 == m2, "identical samples" if m1 == m2 else "samples differ")
        else:
            chk("sound", out_meta["has_audio"], "re-encoded (the inserted clip changes the sound in its range)")
    got = read_frames_yuv(out_path, expected.keys(), meta)
    out_psnr, edit_psnr = [], []
    for k, (orig_b, exp_b) in sorted(expected.items()):
        if k not in got:
            continue
        Yo = np.frombuffer(orig_b, np.uint8, W * H).reshape(H, W).astype(np.float32)
        Ye = np.frombuffer(exp_b, np.uint8, W * H).reshape(H, W).astype(np.float32)
        Yg = got[k][0].astype(np.float32)
        mask = np.ones((H, W), bool)
        if any(x["f0"] <= k < x["f1"] for x in inserts):
            mask[:] = False
        for pl in overlays:
            if any(a <= k < b for a, b in pl["frames"]):
                x0, y0, x1, y1 = pl["layer"].rect()
                mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = False
        for rm in removals:
            if rm.active(k):
                x0, y0, x1, y1 = rm.rect
                mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = False
        if mask.any():
            mse = float(((Yg - Yo)[mask] ** 2).mean())
            out_psnr.append((10 * math.log10(255 ** 2 / max(mse, 1e-6)), k))
        if (~mask).any():
            mse = float(((Yg - Ye)[~mask] ** 2).mean())
            edit_psnr.append((10 * math.log10(255 ** 2 / max(mse, 1e-6)), k))
    if out_psnr:
        worst = min(out_psnr)
        chk("picture outside the edits unchanged", worst[0] >= PSNR_OUTSIDE_MIN,
            f"lowest {worst[0]:.1f} dB at {fmt_t(worst[1] / fps)} over {len(out_psnr)} frames (re-encode only; >= {PSNR_OUTSIDE_MIN:.0f} dB)")
    if edit_psnr:
        worst = min(edit_psnr)
        chk("edits are in the video as drawn", worst[0] >= PSNR_EDIT_MIN,
            f"lowest {worst[0]:.1f} dB at {fmt_t(worst[1] / fps)} over {len(edit_psnr)} frames")
    # added text readable + clashes
    ocr = None
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    except Exception:
        rep["notes"].append("OCR not available - readability of added text not checked")
    seen = set()
    caps = [pl for pl in overlays if pl.get("kind") == "caption"]
    if caps:
        busy = [pl for pl in caps if pl.get("clash")]
        chk("captions clear of other text", not busy,
            f"{len(caps) - len(busy)} of {len(caps)} cards clear" + (f"; e.g. {busy[0]['clash'][0]}" if busy else ""))
        if ocr is not None:
            from difflib import SequenceMatcher
            sims = []
            for pl in caps[:3]:
                k = next(((a + b) // 2 for a, b in pl["frames"] if b > a), None)
                fr_ = read_frames_yuv(out_path, [k], meta).get(k) if k is not None else None
                if fr_ is None:
                    continue
                x0, y0, x1, y1 = pl["layer"].rect()
                res, _ = ocr(yuv_to_bgr(*fr_, meta))
                got = " ".join(t for bx_, t, sc in sorted(res or [], key=lambda z: (z[0][0][1] // 20, z[0][0][0]))
                               if float(sc) > 0.5 and x0 - 4 <= sum(p_[0] for p_ in bx_) / 4 <= x1 + 4
                               and y0 - 4 <= sum(p_[1] for p_ in bx_) / 4 <= y1 + 4)
                sims.append(SequenceMatcher(None, norm(got), norm(pl["text"])).ratio())
            if sims:
                chk("captions readable", min(sims) >= 0.75, f"OCR matches the first {len(sims)} cards at "
                    + ", ".join(f"{v:.0%}" for v in sims))
    for pl in overlays:
        if pl.get("kind") == "caption":
            continue
        E = pl["edit"]
        ptxt = pl.get("text") or E.text
        if pl.get("note"):
            rep["notes"].append(pl["note"])
        k = next(((a + b) // 2 for a, b in pl["frames"] if b > a), None)     # middle of the first showing
        if k is None:
            continue
        x0, y0, x1, y1 = pl["layer"].rect()
        key = (id(E), x0, y0)
        if key in seen:
            continue
        seen.add(key)
        if ocr is not None:
            fr_ = read_frames_yuv(out_path, [k], meta).get(k)
            if fr_ is not None:
                from difflib import SequenceMatcher
                full_img = yuv_to_bgr(*fr_, meta)
                pad = max(8, int(0.4 * (y1 - y0)))
                base = full_img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                read, sim = "", 0.0
                # the whole frame first (most reliable), keeping the lines inside the added text's box
                res, _ = ocr(full_img)
                inside = []
                for bx_, t, sc in res or []:
                    xs_ = [p_[0] for p_ in bx_]; ys_ = [p_[1] for p_ in bx_]
                    cx_, cy_ = sum(xs_) / 4, sum(ys_) / 4
                    if x0 - 4 <= cx_ <= x1 + 4 and y0 - 4 <= cy_ <= y1 + 4 and float(sc) > 0.5:
                        inside.append((min(ys_) // 20, min(xs_), t))
                if inside:
                    read = " ".join(t for _, _, t in sorted(inside))
                    sim = SequenceMatcher(None, norm(read), norm(ptxt)).ratio()
                for sc_ in ((1.0, 1.5, 0.75) if sim < 0.8 else ()):     # then crops at a few scales
                    img = base if sc_ == 1.0 else cv2.resize(base, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_CUBIC)
                    res, _ = ocr(img)
                    r_ = " ".join(t for _, t, sc in sorted(res or [], key=lambda z: (z[0][0][1] // 20, z[0][0][0]))
                                  if float(sc) > 0.5)
                    s_ = SequenceMatcher(None, norm(r_), norm(ptxt)).ratio()
                    if s_ > sim:
                        read, sim = r_, s_
                    if sim >= 0.8:
                        break
                chk(f"added text readable: \"{ptxt[:40]}\"", sim >= 0.8, f"OCR reads \"{read[:60]}\" ({sim:.0%} match)")
        if pl["clash"]:
            chk(f"added text clear of other text: \"{ptxt[:40]}\"", False, "; ".join(pl["clash"][:4]))
        else:
            chk(f"added text clear of other text: \"{ptxt[:40]}\"", True, "no other on-screen text under it")
        if E.over:
            rep["notes"].append(f"\"{E.over}\" covered at x{x0} y{y0} ({x1 - x0}x{y1 - y0} px)")

    # removals: the old text must be gone, and the fill must not flicker
    from difflib import SequenceMatcher
    for rm in removals:
        k1, k2 = rm.qa
        fr2 = read_frames_yuv(out_path, [k1, k2], meta)
        if k1 not in fr2:
            continue
        x0, y0, x1, y1 = rm.rect
        if rm.target and ocr is not None and rm.edit.op == "remove":   # (replace_text: new text is checked above)
            img = yuv_to_bgr(*fr2[k1], meta)[y0:y1, x0:x1]
            res, _ = ocr(img)
            read = " ".join(t for _, t, sc in (res or []) if float(sc) > 0.5)
            sim = max([SequenceMatcher(None, norm(t), norm(rm.target)).ratio() for _, t, sc in (res or [])] or [0])
            chk(f"removed: \"{rm.target[:40]}\"", sim < 0.6,
                f"not readable any more at {fmt_t(k1 / fps)}" + (f" (OCR still sees \"{read[:40]}\")" if read else "")
                if sim < 0.6 else f"still readable at {fmt_t(k1 / fps)}: OCR reads \"{read[:50]}\"")
        if k2 in fr2 and k2 != k1:
            a_ = fr2[k1][0][y0:y1, x0:x1].astype(np.float32); b_ = fr2[k2][0][y0:y1, x0:x1].astype(np.float32)
            d = np.abs(a_ - b_)
            m_in = float(d[rm.mask].mean()) if rm.mask.any() else 0.0
            m_ring = float(d[rm.ring].mean()) if rm.ring.any() else 0.0
            ok_ = m_in <= max(4.0, 3 * m_ring)
            chk(f"fill steady: {rm.label[:40]}", ok_,
                f"change inside {m_in:.1f} vs around {m_ring:.1f} between frames ({rm.kind} fill)"
                + ("" if ok_ else " - the filled area flickers"))

    for rm in removals:
        if rm.kind == "dynamic" and rm.edit.op == "remove":
            rep.setdefault("by_eye", []).append(
                f"{rm.label}: filled frame by frame over moving footage ({ {'lama': 'LaMa', 'mirror': 'mirrored footage'}.get(rm.engine, 'OpenCV') }) "
                f"- watch {fmt_t(rm.frames[0][0] / fps)}-{fmt_t(rm.frames[-1][1] / fps)} before using it")

    # 5. before / after stills
    prev_frames = []
    for rm in [r for r in removals if r.edit.op == "remove"][:3]:
        a, b = rm.frames[0]
        prev_frames.append(((a + b) // 2, f"Remove {rm.label}"[:70]))
    for pl in [p_ for p_ in overlays if p_.get("kind") != "caption"][:4] + [p_ for p_ in overlays if p_.get("kind") == "caption"][:1]:
        k = next(((a + b) // 2 for a, b in pl["frames"] if b > a), None)
        if k is not None:
            prev_frames.append((k, (f"Caption: {pl['text']}" if pl.get("kind") == "caption" else pl["edit"].describe())[:70]))
    for ins in inserts[:2]:
        prev_frames.append(((ins["f0"] + ins["f1"]) // 2, ins["edit"].describe()[:70]))
    if prev_frames:
        src_f = read_frames_yuv(src, [k for k, _ in prev_frames], meta)
        out_f = read_frames_yuv(out_path, [k for k, _ in prev_frames], meta)
        rows = []
        for k, cap in prev_frames:
            if k not in src_f or k not in out_f:
                continue
            a = cv2.resize(yuv_to_bgr(*src_f[k], meta), (960, int(960 * H / W)))
            b = cv2.resize(yuv_to_bgr(*out_f[k], meta), (960, int(960 * H / W)))
            row = np.concatenate([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b], axis=1)
            bar = np.full((34, row.shape[1], 3), 30, np.uint8)
            cv2.putText(bar, f"{fmt_t(k / fps)}  before | after   {cap}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.concatenate([bar, row], axis=0))
        if rows:
            p = job_dir / "preview.jpg"
            cv2.imwrite(str(p), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
            rep["previews"].append(str(p))
    rep["seconds"] = round(time.time() - t0)
    rep["ok"] = all(c["ok"] for c in rep["checks"])
    # report file
    lines = [f"# {version.label}", "", f"- Output: `{out_path}`", f"- Result: {'PASS' if rep['ok'] else 'NEEDS A LOOK'}", "",
             "## Edits"] + [f"- {d}" for d in rep["done"]] + ["", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'PASS' if c['ok'] else 'CHECK'} | {c['detail']} |" for c in rep["checks"]]
    if rep["notes"]:
        lines += ["", "## Notes"] + [f"- {n}" for n in rep["notes"]]
    (job_dir / "qa_report.md").write_text("\n".join(lines))
    (job_dir / "report.json").write_text(json.dumps({k: v for k, v in rep.items()}, indent=1, default=str))
    return rep
