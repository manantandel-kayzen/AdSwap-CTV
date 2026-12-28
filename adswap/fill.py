"""Removing things from the picture, and replacing on-screen text.

remove        the element (text + the graphic behind it, e.g. a tag or a banner box) is erased and the background
              filled in. What is behind decides how:
                still (a bar, a static graphic, a locked-off shot)  -> filled once, the same fill on every frame
                                                                       (no flicker)
                moving (a person, handheld footage)                 -> filled frame by frame with LaMa (an AI
                                                                       inpainting model), smoothed over time;
                                                                       OpenCV inpainting if LaMa is not installed
replace_text  the old letters are erased (the bar / box behind them stays), then the new text is drawn in the
              matched font, colour and size; longer text is made smaller or put on two lines to fit the space.

LaMa: models/big-lama.pt (206 MB, downloaded on first use from GitHub) and PyTorch (pip install torch).
"""
from __future__ import annotations

import glob
import re
import subprocess
import urllib.request
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .media import full_range, matrix

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
LAMA_PATH = Path("models") / "big-lama.pt"
STATIC_STD = 3.0          # luma std over time below this = still
_LAMA = {"model": None, "tried": False, "why": None}


# ----------------------------------------------------------------------------------------------- LaMa
def lama(say=print):
    """The LaMa model, or None (with the reason in _LAMA['why'])."""
    if _LAMA["tried"]:
        return _LAMA["model"]
    _LAMA["tried"] = True
    try:
        import torch
    except Exception:
        _LAMA["why"] = "PyTorch not installed (pip3 install torch)"
        return None
    try:
        if not LAMA_PATH.exists():
            LAMA_PATH.parent.mkdir(exist_ok=True)
            say("  downloading the LaMa fill model (206 MB, once) ...")
            tmp = LAMA_PATH.with_suffix(".part")
            try:
                import certifi, ssl
                ctx = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                ctx = None
            with urllib.request.urlopen(LAMA_URL, context=ctx, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            tmp.rename(LAMA_PATH)
        try:
            loader = torch.jit.load
        except AttributeError:
            from torch.jit._serialization import load as loader
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = loader(str(LAMA_PATH), map_location="cpu")
        m.eval()
        torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
        _LAMA["model"] = m
        _LAMA["device"] = "cpu"
        if os.environ.get("ADSWAP_LAMA_DEVICE", "auto") != "cpu":
            try:
                if torch.backends.mps.is_available():          # Apple GPU: much faster than the CPU
                    _LAMA["model"] = m.to("mps"); _LAMA["device"] = "mps"
            except Exception:
                _LAMA["model"], _LAMA["device"] = m, "cpu"
    except Exception as e:
        _LAMA["why"] = f"LaMa could not load: {str(e)[:160]}"
    return _LAMA["model"]


def lama_fill(rgb, mask, tile=512, avoid=None, graphic_rgb=None):
    """avoid: other graphics next to the hole (a bar, a box) that LaMa must not copy into it: hidden from LaMa
    while it fills, and kept as they are in the result."""
    if avoid is not None and avoid.any():
        hide = mask | avoid
        out = _lama_core(rgb, hide, tile)
        res = rgb.copy()
        res[mask] = out[mask]
        # blend towards the real surroundings only where they are not one of those graphics
        orig2 = rgb.copy(); orig2[avoid] = out[avoid]
        res = _tone_match(res, rgb, mask, exclude=avoid, graphic_rgb=graphic_rgb)
        return res
    return _tone_match(_lama_core(rgb, mask, tile), rgb, mask, graphic_rgb=graphic_rgb)


def _lama_core(rgb, mask, tile=512):
    """rgb float32 0-1 (h, w, 3), mask bool (h, w) -> filled rgb (h, w, 3). Wide areas (a full-width banner) are
    filled in overlapping tiles at full resolution instead of being shrunk (sharper)."""
    h, w = mask.shape
    ys_, xs_ = np.where(mask)
    thin = len(ys_) and (ys_.max() - ys_.min()) <= 0.3 * tile
    if w > 1.5 * tile and h <= tile and thin:
        out = rgb.copy()
        acc = np.zeros((h, w, 3), np.float32); wsum = np.zeros((h, w, 1), np.float32)
        step, ov = tile - 96, 96
        xs = list(range(0, max(1, w - tile), step)) + [w - tile]
        for x in sorted(set(xs)):
            m = mask[:, x:x + tile]
            if not m.any():
                continue
            f = _lama_one(rgb[:, x:x + tile], m)
            ramp = np.ones(tile, np.float32)
            ramp[:ov] = np.linspace(0.05, 1, ov); ramp[-ov:] = np.linspace(1, 0.05, ov)
            if x == 0: ramp[:ov] = 1
            if x + tile >= w: ramp[-ov:] = 1
            acc[:, x:x + tile] += f * ramp[None, :, None]; wsum[:, x:x + tile] += ramp[None, :, None]
        filled = wsum[..., 0] > 0
        out[filled] = (acc[filled] / wsum[filled])
        return out
    return _lama_one(rgb, mask)


def _lama_one(rgb, mask):
    import torch
    m = lama()
    h, w = mask.shape
    side = int(os.environ.get("ADSWAP_LAMA_SIZE", "1024" if _LAMA.get("device") == "mps" else "768"))
    s = min(1.0, side / max(h, w))
    nh, nw = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    mk = cv2.dilate(mk, np.ones((3, 3), np.uint8))
    dev = _LAMA.get("device", "cpu")
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    y = torch.from_numpy(mk)[None, None].float()
    try:
        with torch.inference_mode():
            out = m(x.to(dev), y.to(dev)).to("cpu")
    except Exception:
        if dev == "cpu":
            raise
        _LAMA["model"] = m = m.to("cpu"); _LAMA["device"] = "cpu"        # the GPU path failed: use the CPU from now on
        with torch.inference_mode():
            out = m(x, y)
    out = out[0].permute(1, 2, 0).numpy()
    out = out[:nh, :nw]
    out = cv2.resize(np.clip(out, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    # LaMa shifts colours a little everywhere: measure the shift on the untouched pixels around the hole, undo it
    # LaMa can fill a little off-tone (most on flat, saturated colours): blend it in the gradient domain
    # (Poisson / seamless clone) so the fill meets its surroundings exactly at the edge of the hole
    out[~mask] = rgb[~mask]
    return np.clip(out, 0, 1).astype(np.float32)


def _tone_match(fill, orig, mask, exclude=None, graphic_rgb=None):
    """Match the fill's tone to the real picture around the hole, using only clean edge pixels (not hidden
    graphics, not the removed box's own colour fringe), and carry the difference smoothly into the hole."""
    m8 = mask.astype(np.uint8)
    out_band = (cv2.dilate(m8, np.ones((7, 7), np.uint8)) > 0) & ~mask
    in_band = mask & (cv2.dilate((~mask).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    ok = out_band.copy()
    if exclude is not None:
        ok &= ~(cv2.dilate(exclude.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if graphic_rgb is not None:
        lab = cv2.cvtColor((np.clip(orig, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        ref = cv2.cvtColor(np.uint8([[np.clip(graphic_rgb, 0, 1) * 255]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        ok &= np.linalg.norm(lab - ref, axis=2) > 25
    if ok.sum() < 20 or in_band.sum() < 20:
        return fill
    sig = 6.0
    def avg(img, where):
        w = cv2.GaussianBlur(where.astype(np.float32), (0, 0), sig)[..., None]
        return cv2.GaussianBlur(img * where[..., None], (0, 0), sig) / np.maximum(w, 1e-4), w[..., 0]
    o_avg, _ = avg(orig, ok)                 # the real picture just outside (clean pixels)
    f_avg, _ = avg(fill, in_band)            # the fill just inside
    d = (o_avg - f_avg) * ok[..., None]
    # spread the edge difference over the hole (smooth)
    big = max(8.0, 0.25 * min(np.ptp(np.where(mask)[0]) + 1, np.ptp(np.where(mask)[1]) + 1))
    num = cv2.GaussianBlur(d, (0, 0), big)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), big)[..., None]
    corr = np.clip(num / np.maximum(den, 1e-3), -0.25, 0.25)
    res = fill.copy()
    res[mask] = np.clip(fill[mask] + corr[mask], 0, 1)
    return res


def mirror_fill(rgb, mask, side="top"):
    """Fill a thin band by mirroring the picture next to it (from the given side) into it, softened.
    For a tag pressed against another graphic: real texture and tone, and it moves with the footage."""
    out = rgb.copy()
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = mask.shape
    if side in ("top", "bottom"):
        for y in range(y0, y1):
            src = (2 * y0 - 1 - y) if side == "top" else (2 * y1 - 1 - y)
            src = int(np.clip(src, 0, h - 1))
            row = mask[y]
            out[y, row] = rgb[src, row]
    else:
        for x in range(x0, x1):
            src = (2 * x0 - 1 - x) if side == "left" else (2 * x1 - 1 - x)
            src = int(np.clip(src, 0, w - 1))
            col = mask[:, x]
            out[col, x] = rgb[col, src]
    soft = cv2.GaussianBlur(out, (0, 0), 2.0)               # hide the mirror line
    out[mask] = soft[mask]
    return out


def telea_fill(rgb, mask, radius=6):
    u8 = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    out = cv2.inpaint(u8, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    return out.astype(np.float32) / 255


# ----------------------------------------------------------------------------------------------- yuv <-> rgb (a region)
def yuv_roi_to_rgb(Y, U, V, rect, meta):
    x0, y0, x1, y1 = rect
    y_ = Y[y0:y1, x0:x1].astype(np.float32)
    u_ = cv2.resize(U[y0 // 2:y1 // 2, x0 // 2:x1 // 2].astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    v_ = cv2.resize(V[y0 // 2:y1 // 2, x0 // 2:x1 // 2].astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    kr, kb = (0.2126, 0.0722) if matrix(meta) == "bt709" else (0.299, 0.114)
    if full_range(meta):
        yy, cb, cr = y_ / 255, (u_ - 128) / 255, (v_ - 128) / 255
    else:
        yy, cb, cr = (y_ - 16) / 219, (u_ - 128) / 224, (v_ - 128) / 224
    r = yy + 2 * (1 - kr) * cr
    b = yy + 2 * (1 - kb) * cb
    g = (yy - kr * r - kb * b) / (1 - kr - kb)
    return np.clip(np.stack([r, g, b], -1), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------- finding the region
def _even(r, W, H):
    x0, y0, x1, y1 = (int(v) for v in r)
    x0, y0 = max(0, x0 - x0 % 2), max(0, y0 - y0 % 2)
    x1, y1 = min(W, x1 + x1 % 2), min(H, y1 + y1 % 2)
    return x0, y0, x1, y1


def graphic_rect(med, std, text_box, max_grow):
    """Grow the text box outwards while the edge strip is still (std) and the same colour as the graphic just
    inside it. Returns the rectangle (ROI coords) and whether a clear border was found on every side."""
    x0, y0, x1, y1 = (int(v) for v in text_box)
    H, W = std.shape
    h = max(4, y1 - y0)
    found = {}
    lab = cv2.cvtColor((np.clip(med, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

    def strip(side, a, b, c, d):
        return lab[b:d, a:c].reshape(-1, 3), std[b:d, a:c].reshape(-1)

    for side in ("top", "bottom", "left", "right"):
        lim = max_grow[1] if side in ("top", "bottom") else max_grow[0]
        steps = 0
        while steps < lim:
            if side == "top" and y0 > 0:
                cand, ins = (x0, y0 - 1, x1, y0), (x0, y0, x1, min(y1, y0 + 3))
            elif side == "bottom" and y1 < H:
                cand, ins = (x0, y1, x1, y1 + 1), (x0, max(y0, y1 - 3), x1, y1)
            elif side == "left" and x0 > 0:
                cand, ins = (x0 - 1, y0, x0, y1), (x0, y0, min(x1, x0 + 3), y1)
            elif side == "right" and x1 < W:
                cand, ins = (x1, y0, x1 + 1, y1), (max(x0, x1 - 3), y0, x1, y1)
            else:
                found[side] = True       # reached the picture edge: fine
                break
            c_lab, c_std = strip(side, *cand)
            i_lab, _ = strip(side, *ins)
            # the edge strip may contain text pixels: compare with the most common colour inside
            ref = np.median(i_lab, axis=0)
            same = np.linalg.norm(c_lab - ref, axis=1) < 14
            if np.median(c_std) < STATIC_STD * 2 and same.mean() > 0.6:
                if side == "top": y0 -= 1
                elif side == "bottom": y1 += 1
                elif side == "left": x0 -= 1
                else: x1 += 1
                steps += 1
            else:
                found[side] = steps > 0 or True
                break
        else:
            found[side] = False         # grew to the limit: no border
    return (x0, y0, x1, y1), all(found.get(s, False) for s in ("top", "bottom", "left", "right"))


def graphic_mask(med, spread, box, th):
    """The tag / box behind some text: pixels of the box colour (the colour around the letters), still over time,
    connected to the text. -> mask or None (no box of its own: the text sits on the picture)."""
    H, W = spread.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    lab = cv2.cvtColor((np.clip(med, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    g = glyph_mask(med, (x0, y0, x1, y1), 0)
    gd = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inbox = np.zeros((H, W), bool); inbox[y0:y1, x0:x1] = True
    bgpix = lab[inbox & ~gd]
    if len(bgpix) < 30:
        return None
    ref = np.median(bgpix, axis=0)
    if np.median(np.linalg.norm(bgpix - ref, axis=1)) > 12:      # no single colour behind the letters
        return None
    close = (np.linalg.norm(lab - ref, axis=2) < 24) & (spread < 6)
    win = np.zeros((H, W), bool)
    wy0, wy1 = max(0, int(y0 - 2.0 * th)), min(H, int(y1 + 2.0 * th))
    win[wy0:wy1, :] = True
    cand = ((close & win) | gd).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    ids = set(np.unique(lab_cc[inbox & (cand > 0)])) - {0}
    if not ids:
        return None
    reg = np.isin(lab_cc, list(ids))
    ys, xs = np.where(reg)
    rh, rw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    # the "box" runs into the picture (same colour as the background) -> not a box of its own
    if rh > 3.2 * th or rw > 0.95 * W or rh >= wy1 - wy0 - 2:
        return None
    if reg.sum() >= 0.8 * rh * rw:                                # a (rounded) rectangle: take the whole rectangle
        ry0, ry1, rx0, rx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # shading / bevel bands of the box: rows (columns) that run evenly across it, still, and change only a
        # little from the row before
        def even(a):
            return np.median(np.linalg.norm(a - np.median(a, axis=0), axis=1)) < 7
        lim = int(0.7 * th)
        for _ in range(lim):          # down
            if ry1 >= H: break
            row, prev = lab[ry1, rx0:rx1], lab[ry1 - 1, rx0:rx1]
            if even(row) and np.median(spread[ry1, rx0:rx1]) < 6 and np.linalg.norm(np.median(row, 0) - np.median(prev, 0)) < 14:
                ry1 += 1
            else:
                break
        for _ in range(lim):          # up
            if ry0 <= 0: break
            row, prev = lab[ry0 - 1, rx0:rx1], lab[ry0, rx0:rx1]
            if even(row) and np.median(spread[ry0 - 1, rx0:rx1]) < 6 and np.linalg.norm(np.median(row, 0) - np.median(prev, 0)) < 14:
                ry0 -= 1
            else:
                break
        for _ in range(lim):          # right
            if rx1 >= W: break
            col, prev = lab[ry0:ry1, rx1], lab[ry0:ry1, rx1 - 1]
            if even(col) and np.median(spread[ry0:ry1, rx1]) < 6 and np.linalg.norm(np.median(col, 0) - np.median(prev, 0)) < 14:
                rx1 += 1
            else:
                break
        for _ in range(lim):          # left
            if rx0 <= 0: break
            col, prev = lab[ry0:ry1, rx0 - 1], lab[ry0:ry1, rx0]
            if even(col) and np.median(spread[ry0:ry1, rx0 - 1]) < 6 and np.linalg.norm(np.median(col, 0) - np.median(prev, 0)) < 14:
                rx0 -= 1
            else:
                break
        reg = np.zeros((H, W), bool); reg[ry0:ry1, rx0:rx1] = True
    reg = cv2.morphologyEx(reg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0       # + anti-aliased edge


def glyph_mask(med, box, grow):
    """Letters inside box (ROI coords) on a median frame: the minority class of an Otsu split, grown a little."""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(med.shape[1], x1), min(med.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros(med.shape[:2], bool)
    g = cv2.cvtColor((np.clip(med[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (bw > 0).mean() > 0.5:
        bw = 255 - bw
    m = np.zeros(med.shape[:2], np.uint8)
    m[y0:y1, x0:x1] = bw
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m > 0


# ----------------------------------------------------------------------------------------------- one removal
class Removal:
    """Erase a region over some frames. kind: 'static' (one fill reused) or 'dynamic' (filled every frame)."""

    def __init__(self, label, rect, mask, frames, kind, meta, layer=None, engine=None):
        self.label, self.rect, self.mask, self.frames, self.kind = label, rect, mask, frames, kind
        self.meta, self.layer, self.engine = meta, layer, engine
        self.prev, self.prev_ring = None, None
        feather = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)
        self.alpha = np.clip(np.maximum(feather, mask.astype(np.float32)), 0, 1)[..., None]
        k = max(3, int(0.15 * min(mask.shape)))
        self.ring = (cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~mask
        self.frames_done = 0

    def active(self, i):
        return any(a <= i < b for a, b in self.frames)

    def apply(self, Y, U, V, Layer):
        if self.kind == "static":
            self.layer.apply(Y, U, V)
            return
        x0, y0, x1, y1 = self.rect
        rgb = yuv_roi_to_rgb(Y, U, V, self.rect, self.meta)
        if self.engine == "mirror":
            fill = mirror_fill(rgb, self.mask, self.mirror_side)
        elif self.engine == "lama":
            fill = lama_fill(rgb, self.mask, avoid=getattr(self, "avoid", None), graphic_rgb=getattr(self, "graphic_rgb", None))
        else:
            fill = telea_fill(rgb, self.mask)
        ring_now = rgb[self.ring].mean(0) if self.ring.any() else None
        if self.prev is not None and ring_now is not None and self.prev_ring is not None:
            # little change around the hole since the last frame -> blend with the last fill (less flicker)
            if np.abs(ring_now - self.prev_ring).max() < 0.02:
                fill = 0.5 * fill + 0.5 * self.prev
        self.prev, self.prev_ring = fill, ring_now
        rgba = np.concatenate([fill, self.alpha], axis=2).astype(np.float32)
        Layer(rgba, x0, y0, self.meta).apply(Y, U, V)
        self.frames_done += 1


def _distinct(lab, r, k=4):
    """Is the rectangle a graphic of its own? Its edge band must differ in colour from just outside it on at least
    two sides (the picture edge counts as different)."""
    x0, y0, x1, y1 = r
    H, W = lab.shape[:2]
    sides = 0
    for inner, outer in (((x0, y0, x1, y0 + k), (x0, y0 - k, x1, y0)), ((x0, y1 - k, x1, y1), (x0, y1, x1, y1 + k)),
                         ((x0, y0, x0 + k, y1), (x0 - k, y0, x0, y1)), ((x1 - k, y0, x1, y1), (x1, y0, x1 + k, y1))):
        ox0, oy0, ox1, oy1 = outer
        if ox0 < 0 or oy0 < 0 or ox1 > W or oy1 > H:
            sides += 1
            continue
        a = np.median(lab[inner[1]:inner[3], inner[0]:inner[2]].reshape(-1, 3), axis=0)
        b = np.median(lab[oy0:oy1, ox0:ox1].reshape(-1, 3), axis=0)
        sides += float(np.linalg.norm(a - b)) > 18
    return sides >= 2


def plan_removal(label, frames_rgb, rect_full, text_boxes, mode, frames, meta, Layer, force_kind=None, engine_pref="auto",
                 say=print, only_color=None, other_boxes=()):
    """frames_rgb: sample frames (detection area, rgb 0-1) while the element shows. rect_full: that area in the
    picture. text_boxes: text boxes in area coords. mode: graphic | text | box (the user's own box).
    The fill itself works on the hole plus some context around it (not the whole detection area)."""
    stack = np.stack(frames_rgb)
    med = np.median(stack, axis=0)
    luma = stack @ np.array([0.299, 0.587, 0.114], np.float32) * 255
    spread = np.median(np.abs(luma - np.median(luma, axis=0)), axis=0) * 1.4826     # robust: for edge finding
    rng = luma.max(0) - luma.min(0)                                                     # anything passing through
    lab = cv2.cvtColor((np.clip(med, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    h_roi, w_roi = med.shape[:2]
    notes = []
    mask = np.zeros((h_roi, w_roi), bool)
    for tb in text_boxes:
        th = max(4, tb[3] - tb[1])
        letters = lambda: glyph_mask(med, (tb[0] - 0.1 * th, tb[1] - 0.15 * th, tb[2] + 0.1 * th, tb[3] + 0.15 * th),
                                     max(2, int(0.15 * th)))
        if mode == "text":
            mask |= letters()
        elif mode == "box":
            bm = np.zeros_like(mask)
            bm[int(tb[1]):int(tb[3]), int(tb[0]):int(tb[2])] = True
            if only_color is not None:       # only pixels of that colour (in most of the sample frames)
                ref = cv2.cvtColor(np.uint8([[only_color]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
                hits = np.zeros(mask.shape, np.float32)
                for fr_ in frames_rgb:
                    lab_f = cv2.cvtColor((np.clip(fr_, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
                    hits += np.linalg.norm(lab_f - ref, axis=2) < 28
                cm = (hits >= 0.5 * len(frames_rgb)).astype(np.uint8)
                cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                cm = cv2.dilate(cm, np.ones((5, 5), np.uint8)) > 0
                bm &= cm
                if not bm.any():
                    raise RuntimeError(f"{label}: no pixels of that colour inside the box")
            mask |= bm
        else:
            gm = graphic_mask(med, spread, (tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2), th)
            if gm is not None:
                mask |= gm
            else:
                notes.append(f"{label}: no tag / box of its own behind the text - erasing the letters only")
                mask |= letters()
    # other graphics nearby (e.g. the call bar under a tag): hidden from LaMa so it does not copy them into the hole
    avoid = np.zeros_like(mask)
    for ob in other_boxes:
        oth = max(4, ob[3] - ob[1])
        gm = graphic_mask(med, spread, (ob[0] - 2, ob[1] - 2, ob[2] + 2, ob[3] + 2), oth)
        if gm is not None:
            avoid |= gm
    avoid &= ~(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # work area: the hole + context around it
    ys, xs = np.where(mask)
    if not len(xs):
        raise RuntimeError(f"{label}: nothing to erase was found")
    mx0, my0, mx1, my1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    cx = max(96, int(0.6 * (mx1 - mx0)), int(1.0 * (my1 - my0)))     # LaMa needs to see plenty of background
    cy = max(128, int(1.5 * (my1 - my0)))
    c = list(_even((mx0 - cx, my0 - cy, mx1 + cx, my1 + cy), w_roi, h_roi))
    # a hidden graphic right against one side of the hole (a tag sitting on the call bar): cut the picture off on
    # that side, so the hole is filled from the footage on the other sides only
    pressed = None
    if avoid.any():
        k = 12
        sides = {"bottom": avoid[my1:min(h_roi, my1 + k), mx0:mx1], "top": avoid[max(0, my0 - k):my0, mx0:mx1],
                 "right": avoid[my0:my1, mx1:min(w_roi, mx1 + k)], "left": avoid[my0:my1, max(0, mx0 - k):mx0]}
        for side, strip in sides.items():
            if strip.size and strip.mean() > 0.5:
                pressed = side
                if side == "bottom": c[3] = min(c[3], my1 + 8)
                elif side == "top": c[1] = max(c[1], my0 - 8)
                elif side == "right": c[2] = min(c[2], mx1 + 8)
                else: c[0] = max(c[0], mx0 - 8)
        c = list(_even(c, w_roi, h_roi))
    mask, med, rng = mask[c[1]:c[3], c[0]:c[2]], med[c[1]:c[3], c[0]:c[2]], rng[c[1]:c[3], c[0]:c[2]]
    avoid = avoid[c[1]:c[3], c[0]:c[2]]
    rect = (rect_full[0] + c[0], rect_full[1] + c[1], rect_full[0] + c[2], rect_full[1] + c[3])
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~mask
    moving = float((rng[ring] > 14).mean()) if ring.any() else 1.0
    kind = force_kind or ("static" if moving < 0.02 else "dynamic")
    # a thin band pressed against another graphic: mirror the footage from the opposite side (LaMa guesses badly
    # there: little context, picture edge, hidden graphic)
    opp = {"bottom": "top", "top": "bottom", "left": "right", "right": "left"}.get(pressed)
    if opp and engine_pref == "auto":
        ys_, xs_ = np.where(mask)
        band = (ys_.max() - ys_.min() + 1) if opp in ("top", "bottom") else (xs_.max() - xs_.min() + 1)
        room = (ys_.min() if opp == "top" else mask.shape[0] - ys_.max() - 1) if opp in ("top", "bottom") else \
               (xs_.min() if opp == "left" else mask.shape[1] - xs_.max() - 1)
        if band <= room:
            if kind == "static":
                fill = mirror_fill(med, mask, opp)
                alpha = np.clip(np.maximum(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2), mask), 0, 1)[..., None]
                layer = Layer(np.concatenate([fill, alpha], axis=2).astype(np.float32), rect[0], rect[1], meta)
                rm = Removal(label, rect, mask, frames, "static", meta, layer=layer)
                rm.avoid, rm.fill_img = avoid, fill
                return rm, f"pressed against another graphic: mirrored from the {opp} (filled once)", notes, mask, med
            rm = Removal(label, rect, mask, frames, "dynamic", meta, engine="mirror")
            rm.mirror_side = opp
            return rm, f"pressed against another graphic: mirrored from the {opp}, every frame", notes, mask, med
    if kind == "static":
        use_lama = engine_pref != "telea" and lama(say) is not None
        gcol = np.median(med[mask], axis=0)
        fill = lama_fill(med, mask, avoid=avoid, graphic_rgb=gcol) if use_lama else telea_fill(med, mask)
        alpha = np.clip(np.maximum(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2), mask), 0, 1)[..., None]
        layer = Layer(np.concatenate([fill, alpha], axis=2).astype(np.float32), rect[0], rect[1], meta)
        how = "still background: filled once" + (" (LaMa)" if use_lama else " (OpenCV)")
        rm = Removal(label, rect, mask, frames, "static", meta, layer=layer)
        rm.avoid, rm.fill_img = avoid, fill
        return rm, how, notes, mask, med
    if engine_pref in ("auto", "lama") and lama(say) is not None:
        engine = "lama"
    else:
        engine = "telea"
        if engine_pref != "telea":
            notes.append(f"{label}: moving background and {_LAMA['why'] or 'no LaMa'} - using OpenCV inpainting "
                         f"(lower quality; check the preview)")
    how = f"moving background: filled every frame ({'LaMa' if engine == 'lama' else 'OpenCV'})"
    rm = Removal(label, rect, mask, frames, "dynamic", meta, engine=engine)
    rm.avoid = avoid
    rm.graphic_rgb = np.median(med[mask], axis=0)
    return rm, how, notes, mask, med


# ----------------------------------------------------------------------------------------------- matching the old text's look
import os
FONT_DIRS = (os.environ["ADSWAP_FONT_DIRS"].split(":") if os.environ.get("ADSWAP_FONT_DIRS") else
             ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
              str(Path.home() / "Library/Fonts"), "/usr/share/fonts"])
SKIP = re.compile(r"emoji|symbol|dingbat|braille|lastresort|math|webdings|wingdings|ornament|icon|music|keyboard|"
                  r"cjk|arabic|hebrew|thai|devanagari|bengali|tamil|gurmukhi|kannada|telugu|malayalam|myanmar|khmer|"
                  r"tibetan|ethiopic|sinhala|oriya|gujarati|armenian|georgian|mongolian|syriac", re.I)


def _faces():
    files = sorted({f for d in FONT_DIRS for ext in ("ttf", "otf", "ttc")
                    for f in glob.glob(f"{d}/**/*.{ext}", recursive=True) if not SKIP.search(Path(f).stem)})
    for f in files:
        for idx in range(12 if f.endswith(".ttc") else 1):
            try:
                ImageFont.truetype(f, 20, index=idx)
            except Exception:
                break
            yield f, idx


def _render_mask(text, f, idx, size):
    font = ImageFont.truetype(f, size, index=idx)
    l, t, r, b = font.getbbox(text)
    img = Image.new("L", (max(1, r - l + 4), max(1, b - t + 4)), 0)
    ImageDraw.Draw(img).text((2 - l, 2 - t), text, font=font, fill=255)
    a = np.array(img)
    ys, xs = np.where(a > 127)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None


_FONT_CACHE = Path("workspace") / "font_matches.json"


def match_font(glyphs, text):
    """glyphs: bool mask cropped to the letters; text: what they say. -> (score, file, index)
    Fast: every font's text width/height ratio is measured first (no drawing); only the 40 closest are drawn and
    compared. Results are cached (the same letters in the next version cost nothing)."""
    import hashlib, json as _json
    ys, xs = np.where(glyphs)
    if not len(xs):
        return (-1, None, 0)
    ref = glyphs[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    key = hashlib.sha1(cv2.resize(ref * 255, (96, 24)).tobytes() + text.encode()).hexdigest()
    try:
        cache = _json.loads(_FONT_CACHE.read_text()) if _FONT_CACHE.exists() else {}
    except Exception:
        cache = {}
    if key in cache and Path(cache[key][1]).exists():
        return tuple(cache[key])
    hh = 48
    rw = max(8, int(round(ref.shape[1] * hh / ref.shape[0])))
    ref_r = cv2.resize(ref * 255, (rw, hh), interpolation=cv2.INTER_AREA) > 127
    ref_ar = ref.shape[1] / ref.shape[0]
    pre = []
    for f, idx in _faces():
        try:
            b = ImageFont.truetype(f, 64, index=idx).getbbox(text)
        except Exception:
            continue
        if b[2] - b[0] < 8 or b[3] - b[1] < 4:
            continue
        pre.append((abs(np.log(((b[2] - b[0]) / (b[3] - b[1])) / ref_ar)), f, idx))
    pre.sort()
    best = (-1, None, 0)
    for _, f, idx in pre[:40]:
        try:
            m = _render_mask(text, f, idx, 64)
        except Exception:
            continue
        if m is None or m.shape[1] < 8:
            continue
        cand = cv2.resize(m, (rw, hh), interpolation=cv2.INTER_AREA) > 127
        iou = (cand & ref_r).sum() / max(1, (cand | ref_r).sum())
        pen = abs(np.log((m.shape[1] / m.shape[0]) / (ref.shape[1] / ref.shape[0])))
        sc = iou - 0.5 * pen
        if sc > best[0]:
            best = (float(sc), f, idx)
    try:
        cache[key] = list(best); _FONT_CACHE.parent.mkdir(exist_ok=True); _FONT_CACHE.write_text(_json.dumps(cache))
    except Exception:
        pass
    return best


def render_lines(lines, font_file, idx, cap_px, color, align="left", line_gap=0.35):
    """Several lines of text, capital letters cap_px tall -> RGBA float (h, w, 4), cap height used."""
    lo, hi = 4, 800
    while hi - lo > 1:
        mid = (lo + hi) // 2
        b = ImageFont.truetype(font_file, mid, index=idx).getbbox("H")
        lo, hi = (mid, hi) if b[3] - b[1] <= cap_px else (lo, mid)
    font = ImageFont.truetype(font_file, lo, index=idx)
    top = font.getbbox("H")[1]
    capb = font.getbbox("H")
    cap = capb[3] - capb[1]
    desc = max(0, font.getbbox("gjpqy")[3] - capb[3])
    widths = [int(np.ceil(font.getlength(l))) for l in lines]
    step = int(round(cap * (1 + line_gap)))
    w = max(widths) + 4
    h = step * (len(lines) - 1) + cap + desc + 4
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    for k, (l, lw) in enumerate(zip(lines, widths)):
        x = {"left": 2, "center": (w - lw) // 2, "right": w - lw - 2}[align]
        d.text((x, 2 + k * step - top), l, font=font, fill=255)
    a = np.asarray(img, np.float32)[..., None] / 255
    col = np.ones((h, w, 3), np.float32) * (np.array(color, np.float32) / 255)
    return np.concatenate([col, a], axis=2), cap


def fit_text(text, font_file, idx, cap0, avail_w, avail_h, min_ratio=0.45):
    """Best layout of text in (avail_w, avail_h) at most cap0 tall: one line, or two lines split at a space.
    -> (lines, cap_px)"""
    def width_at(s, cap):
        f = ImageFont.truetype(font_file, 100, index=idx)
        b = f.getbbox("H")
        return f.getlength(s) * cap / max(1, b[3] - b[1])
    options = []
    cap1 = min(cap0, cap0 * avail_w / max(1, width_at(text, cap0)), avail_h / 1.3)
    options.append(([text], cap1))
    words = text.split()
    if len(words) > 1:
        best = None
        for k in range(1, len(words)):
            a, b = " ".join(words[:k]), " ".join(words[k:])
            wmax = max(width_at(a, cap0), width_at(b, cap0))
            cap2 = min(cap0, cap0 * avail_w / max(1, wmax), avail_h / (2 + 0.35 + 0.3))
            if best is None or cap2 > best[1]:
                best = ([a, b], cap2)
        options.append(best)
    lines, cap = max(options, key=lambda o: o[1])
    return lines, max(6.0, cap)
