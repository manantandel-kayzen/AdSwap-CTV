"""Short extra lines in the presenter's cloned voice (ElevenLabs), cached on disk (re-runs cost nothing)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

API = "https://api.elevenlabs.io/v1"
CACHE = Path.home() / ".cache" / "adswap" / "eleven_extra"


def load_mono(path, sr):
    """Any audio file -> mono float32 at sr (ffmpeg)."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(int(sr)), "pipe:1"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32).copy()


FORMATS = ["pcm_44100", "mp3_44100_192", "mp3_44100_128"]     # best first; falls back if the plan refuses (as in 06)


def eleven_say(text, voice_id, sr=44100, model="eleven_multilingual_v2", speed=None, seed=7, settings=None):
    """-> mono float32 at sr. Needs ELEVENLABS_API_KEY (same as 06_audio_replace)."""
    import requests
    vs = dict(settings or {"stability": 0.4, "similarity_boost": 0.9, "style": 0.3, "use_speaker_boost": True})
    if speed:
        vs["speed"] = float(np.clip(speed, 0.7, 1.2))
    body = {"text": text, "model_id": model, "voice_settings": vs, "seed": int(seed)}
    for fmt in FORMATS:                                    # cached result in any format: no API call
        key = hashlib.sha1(json.dumps([voice_id, body, fmt], sort_keys=True).encode()).hexdigest()
        path = CACHE / f"{key}.{fmt.split('_')[0]}"
        if path.exists():
            break
    else:
        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set")
        errs = []
        for fmt in FORMATS:
            r = requests.post(f"{API}/text-to-speech/{voice_id}?output_format={fmt}",
                              headers={"xi-api-key": api_key, "Content-Type": "application/json"}, json=body, timeout=120)
            if r.status_code == 200:
                break
            errs.append(f"{fmt}: {r.status_code}")
            if not (r.status_code in (400, 401, 403, 422) and ("format" in r.text.lower() or r.status_code == 403)):
                raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:200]}")
        else:
            raise RuntimeError("ElevenLabs refused every output format: " + ", ".join(errs))
        key = hashlib.sha1(json.dumps([voice_id, body, fmt], sort_keys=True).encode()).hexdigest()
        path = CACHE / f"{key}.{fmt.split('_')[0]}"
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    if path.suffix == ".pcm":                              # raw 16-bit 44.1 kHz mono
        p = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "44100", "-ac", "1", "-i", str(path),
                            "-f", "f32le", "-ac", "1", "-ar", str(int(sr)), "pipe:1"], capture_output=True, check=True)
        return np.frombuffer(p.stdout, np.float32).copy()
    return load_mono(path, sr)


def make_clone(wav_path, name, words=None, max_s=90.0, log=None):
    """ElevenLabs Instant Voice Clone from the speaker's own speech -> voice_id.

    words: transcript words [{"start", "end", ...}] - only stretches of speech are used (pauses / music-only parts
    dropped). If `demucs` is installed the music bed is removed first (same idea as 06).
    """
    import shutil
    import tempfile
    import requests
    import soundfile as sf
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not set")
    sr = 44100
    y = load_mono(wav_path, sr)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "full.wav"
        sf.write(str(src), y, sr)
        if shutil.which("demucs"):
            try:
                subprocess.run(["demucs", "--two-stems", "vocals", "-o", str(td / "sep"), str(src)],
                               capture_output=True, check=True, timeout=1800)
                voc = next((td / "sep").rglob("vocals.wav"))
                y = load_mono(voc, sr)
            except Exception as e:                       # keep going with the mix
                if log: log.warning(f"demucs failed ({e}); cloning from the full mix")
        if words:
            spans = []
            for w in sorted(words, key=lambda w: w["start"]):
                a, b = float(w["start"]) - 0.05, float(w["end"]) + 0.05
                if spans and a - spans[-1][1] < 0.4:
                    spans[-1][1] = b
                else:
                    spans.append([a, b])
            parts, total = [], 0.0
            for a, b in spans:
                if total >= max_s: break
                seg = y[max(0, int(a * sr)):int(b * sr)]
                parts += [seg, np.zeros(int(0.25 * sr), np.float32)]; total += len(seg) / sr
            sample = np.concatenate(parts) if parts else y[:int(max_s * sr)]
        else:
            sample = y[:int(max_s * sr)]
        if len(sample) / sr < 10:
            raise RuntimeError(f"only {len(sample) / sr:.0f}s of speech - too little to clone the voice")
        out = td / "sample.wav"
        sf.write(str(out), sample, sr)
        with open(out, "rb") as fh:
            r = requests.post(f"{API}/voices/add", headers={"xi-api-key": api_key},
                              data={"name": name[:90], "description": "AdSwap clone for an added line"},
                              files=[("files", ("sample.wav", fh, "audio/wav"))], timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"ElevenLabs voice clone {r.status_code}: {r.text[:200]}")
    return r.json()["voice_id"]
