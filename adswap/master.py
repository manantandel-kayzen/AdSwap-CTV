"""Audio mastering for CTV: integrated loudness ~-16 LUFS, loudness range < 5 LU, true peak <= -1 dBTP.

    from adswap.master import loudness_stats, master_audio
    before, after = master_audio("in.wav", "out.wav", target_lufs=-16, max_lra=5, true_peak=-1)

Two-pass EBU R128 normalisation (ffmpeg loudnorm). If the range is too wide, a gentle compressor goes first and
loudnorm runs in its dynamic mode; otherwise loudnorm is a plain gain change (linear mode, no colouring).
"""
from __future__ import annotations

import json
import logging
import re
import subprocess

import soundfile as sf

LOG = logging.getLogger("adswap.master")


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: " + " | ".join(p.stderr.strip().splitlines()[-4:]))
    return p


def loudness_stats(path) -> dict:
    """{'integrated_lufs', 'range_lu', 'true_peak_dbtp'} of an audio or video file (first audio stream)."""
    err = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true",
                "-f", "null", "-"]).stderr
    s = err[err.rfind("Summary:"):]
    get = lambda pat: (float(m.group(1)) if (m := re.search(pat, s)) and m.group(1) not in ("-inf", "inf") else None)
    return {"integrated_lufs": get(r"I:\s+(-?[\d.]+|-inf) LUFS"), "range_lu": get(r"LRA:\s+(-?[\d.]+) LU"),
            "true_peak_dbtp": get(r"Peak:\s+(-?[\d.]+|-inf) dBFS")}


def _measure(path, pre, I, LRA, TP):
    af = (pre + "," if pre else "") + f"loudnorm=I={I}:LRA={LRA}:TP={TP}:print_format=json"
    err = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", af, "-f", "null", "-"]).stderr
    return json.loads(err[err.rfind("{"):err.rfind("}") + 1])


def master_audio(in_path, out_path, target_lufs=-16.0, max_lra=5.0, true_peak=-1.0, tolerance_lu=1.0, log=None):
    """Master `in_path` (wav) into `out_path` (24-bit wav, same sample rate / channels). Returns (before, after)."""
    log = log or LOG
    info = sf.info(str(in_path))
    before = loudness_stats(in_path)
    lra_t = max(1.0, max_lra - 1.0)                       # aim a bit under the limit
    pre = ""
    if before["range_lu"] is not None and before["range_lu"] > lra_t:
        pre = "acompressor=threshold=-26dB:ratio=2.5:attack=8:release=250:makeup=1"      # gentle, speech-friendly
    for attempt in range(2):
        m = _measure(in_path, pre, target_lufs, lra_t, true_peak)
        linear = float(m["input_lra"]) <= lra_t
        af = ((pre + ",") if pre else "") + (
            f"loudnorm=I={target_lufs}:LRA={lra_t}:TP={true_peak}:measured_I={m['input_i']}:measured_LRA={m['input_lra']}"
            f":measured_TP={m['input_tp']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}"
            f":linear={'true' if linear else 'false'}")
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(in_path), "-af", af, "-ar", str(info.samplerate),
              "-ac", str(info.channels), "-c:a", "pcm_s24le", str(out_path)])
        after = loudness_stats(out_path)
        log.info(f"mastering pass {attempt + 1}: {before} -> {after} (compressor {'on' if pre else 'off'}, "
                 f"loudnorm {'linear' if linear else 'dynamic'})")
        ok = (after["integrated_lufs"] is not None and abs(after["integrated_lufs"] - target_lufs) <= tolerance_lu
              and (after["range_lu"] or 0) < max_lra and (after["true_peak_dbtp"] or -99) <= true_peak + 0.3)
        if ok or pre.startswith("acompressor=threshold=-30"):
            break
        pre = "acompressor=threshold=-30dB:ratio=3.5:attack=6:release=200:makeup=1"       # a bit firmer, once
    return before, after
