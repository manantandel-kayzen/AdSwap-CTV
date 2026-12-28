"""Small ffmpeg / ffprobe helpers shared by the edit engine and the ad map."""
from __future__ import annotations

import json
import subprocess
from fractions import Fraction


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, **kw)
    if p.returncode != 0:
        err = p.stderr.decode(errors="replace") if isinstance(p.stderr, bytes) else p.stderr
        raise RuntimeError(f"{cmd[0]} failed: " + " | ".join(err.strip().splitlines()[-4:]))
    return p


def probe(path):
    """Everything the encoder needs to match the original."""
    out = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]).stdout)
    v = next((s for s in out["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in out["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise RuntimeError(f"{path}: no video stream")
    fr = Fraction(v.get("r_frame_rate") or v.get("avg_frame_rate") or "30/1")
    dur = float(v.get("duration") or out["format"].get("duration") or 0)
    nb = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else int(round(dur * float(fr)))
    fmt_br = int(out["format"].get("bit_rate") or 0)
    a_br = int(a.get("bit_rate") or 0) if a else 0
    v_br = int(v.get("bit_rate") or 0) or max(0, fmt_br - a_br) or None
    return {
        "width": int(v["width"]), "height": int(v["height"]), "fps": float(fr), "fps_str": f"{fr.numerator}/{fr.denominator}",
        "nb_frames": nb, "duration": nb / float(fr) if nb else dur, "vcodec": v.get("codec_name"),
        "profile": v.get("profile"), "level": v.get("level"), "pix_fmt": v.get("pix_fmt"), "v_bitrate": v_br,
        "color_space": v.get("color_space"), "color_transfer": v.get("color_transfer"),
        "color_primaries": v.get("color_primaries"), "color_range": v.get("color_range"),
        "has_audio": a is not None, "acodec": a.get("codec_name") if a else None, "a_bitrate": a_br or None,
        "sample_rate": int(a["sample_rate"]) if a else None, "channels": int(a["channels"]) if a else None,
        "channel_layout": (a.get("channel_layout") or ("stereo" if a and int(a["channels"]) == 2 else "mono")) if a else None,
        "format": out["format"].get("format_name"),
    }


def matrix(meta):
    """Colour matrix used for every yuv<->rgb conversion of this file (the same both ways)."""
    cs = (meta.get("color_space") or "").lower()
    if cs in ("bt709",):
        return "bt709"
    if cs in ("smpte170m", "bt470bg", "bt601"):
        return "bt601"
    return "bt709" if meta["height"] >= 720 else "bt601"


def full_range(meta):
    return (meta.get("color_range") or "").lower() in ("pc", "jpeg", "full")


def count_frames(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
               "stream=nb_read_packets", "-of", "csv=p=0", str(path)]).stdout.decode().strip()
    return int(out.split(",")[0]) if out else 0


def audio_md5(path):
    """md5 of the decoded audio samples (same = the sound was not touched)."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "md5", "-"], capture_output=True)
    return p.stdout.decode().strip() if p.returncode == 0 else None


def read_frames_yuv(path, indices, meta):
    """Exact frames (by index) as yuv420p planes: {index: (Y, U, V)}. One ffmpeg pass."""
    import numpy as np
    idx = sorted(set(int(i) for i in indices))
    if not idx:
        return {}
    W, H = meta["width"], meta["height"]
    # consecutive frames as ranges (between), and at most 60 terms per ffmpeg call (its expression limit)
    runs = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    fs = W * H * 3 // 2
    out = {}
    for c in range(0, len(runs), 60):
        part = runs[c:c + 60]
        sel = "+".join(f"eq(n\\,{a})" if a == b else f"between(n\\,{a}\\,{b})" for a, b in part)
        want = [i for a, b in part for i in range(a, b + 1)]
        raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select='{sel}'", "-fps_mode", "passthrough",
                   "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]).stdout
        for k, i in enumerate(want):
            b = raw[k * fs:(k + 1) * fs]
            if len(b) < fs:
                break
            a = np.frombuffer(b, np.uint8)
            out[i] = (a[:W * H].reshape(H, W), a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2),
                      a[W * H * 5 // 4:].reshape(H // 2, W // 2))
    return out


def yuv_to_bgr(Y, U, V, meta):
    """For stills / OCR."""
    import cv2
    import numpy as np
    H, W = Y.shape
    i420 = np.concatenate([Y.reshape(-1), U.reshape(-1), V.reshape(-1)]).reshape(H * 3 // 2, W)
    return cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
