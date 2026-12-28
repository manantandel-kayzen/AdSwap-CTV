"""Captions: what is said, as short on-screen cards.

    words  = transcript_words("creatives/ad.mp4")       # [{"word", "start", "end"}]
    cues   = make_cues(words, max_chars=32, max_lines=2)  # [{"start", "end", "lines": [...]}]
    cues   = read_srt("captions.srt")                     # or from a subtitle file

Transcript, in this order:
  1. the audit's transcript of this exact file (workspace/<job>/audit/transcript.json), if the audit ran on it
  2. a cached transcript (workspace/transcripts/<file fingerprint>.json)
  3. speech recognition with the same engines as the audit: mlx-audio -> mlx-whisper -> faster-whisper
     (ADSWAP_ASR picks the first one to try)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

WORK = Path("workspace")
ENGINES = {"mlx-audio": "mlx-community/whisper-large-v3-turbo-asr-fp16",
           "mlx-whisper": "mlx-community/whisper-large-v3-turbo",
           "faster-whisper": "large-v3-turbo"}


def _audit_transcript(video):
    """The audit's transcript, if the audit ran on this exact file."""
    try:
        from .history import Lineage
        L, v, _ = Lineage.for_file(video)
        jid = L.audit_job(v)
        if jid:
            p = WORK / jid / "audit" / "transcript.json"
            if p.exists():
                return json.loads(p.read_text())
    except Exception:
        pass
    return None


def _asr(wav, say=print):
    order = [os.environ.get("ADSWAP_ASR", "mlx-audio")] + list(ENGINES)
    errors = []
    for eng in dict.fromkeys(order):
        if eng not in ENGINES:
            continue
        model = ENGINES[eng]
        try:
            words = []
            if eng == "mlx-audio":
                from mlx_audio.stt import load
                r = load(model).generate(str(wav), word_timestamps=True)
                segs = r.segments
                for seg in segs:
                    for w in seg.get("words", []):
                        words.append({"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])})
            elif eng == "mlx-whisper":
                import mlx_whisper
                r = mlx_whisper.transcribe(str(wav), path_or_hf_repo=model, word_timestamps=True, language="en")
                for seg in r["segments"]:
                    for w in seg.get("words", []):
                        words.append({"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])})
            else:
                from faster_whisper import WhisperModel
                segs, _ = WhisperModel(model, device="cpu", compute_type="int8").transcribe(
                    str(wav), word_timestamps=True, language="en")
                for seg in segs:
                    for w in seg.words:
                        words.append({"word": w.word.strip(), "start": float(w.start), "end": float(w.end)})
            say(f"  transcribed with {eng}: {len(words)} words")
            return words
        except Exception as e:
            errors.append(f"{eng}: {str(e)[:120]}")
    raise RuntimeError("no speech engine worked (pip install mlx-audio, mlx-whisper or faster-whisper): "
                       + " | ".join(errors))


def transcript_words(video, say=print):
    t = _audit_transcript(video)
    if t and t.get("words"):
        say("  captions: using the audit's transcript")
        return [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in t["words"]]
    from .history import fingerprint
    cache = WORK / "transcripts" / f"{fingerprint(video)[:16]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    say("  captions: transcribing the speech ...")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "speech.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
                       check=True)
        words = _asr(wav, say)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(words, indent=1))
    return words


def _ts(s):
    h, m, rest = s.strip().replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def read_srt(path):
    """.srt subtitle file -> cues"""
    txt = Path(path).read_text(encoding="utf-8-sig")
    cues = []
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        k = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if k is None:
            continue
        a, b = lines[k].split("-->")
        text = [re.sub(r"<[^>]+>", "", l).strip() for l in lines[k + 1:]]
        if text:
            cues.append({"start": _ts(a), "end": _ts(b.split()[0]), "lines": text})
    return cues


def _wrap(words, max_chars, max_lines):
    """Words -> up to max_lines lines of at most max_chars, balanced."""
    text = " ".join(words)
    if len(text) <= max_chars or max_lines == 1:
        return [text]
    best = None
    for k in range(1, len(words)):           # the most balanced split (shortest longer line)
        a, b = " ".join(words[:k]), " ".join(words[k:])
        score = (max(len(a), len(b)), abs(len(a) - len(b)))
        if best is None or score < best[0]:
            best = (score, [a, b])
    return best[1] if best else [text]


def make_cues(words, max_chars=32, max_lines=2, max_dur=3.5, min_dur=1.0, gap_split=0.6):
    """Group timed words into caption cards: split at pauses, at sentence ends, and when a card is full."""
    cues, cur = [], []
    cap = max_chars * max_lines

    def flush():
        if not cur:
            return
        ws = [w["word"] for w in cur]
        cues.append({"start": cur[0]["start"], "end": cur[-1]["end"], "lines": _wrap(ws, max_chars, max_lines)})
        cur.clear()

    for w in words:
        if not w["word"]:
            continue
        if cur:
            gap = w["start"] - cur[-1]["end"]
            text_len = len(" ".join(x["word"] for x in cur + [w]))
            dur = w["end"] - cur[0]["start"]
            ended = re.search(r"[.!?]$", cur[-1]["word"]) and cur[-1]["end"] - cur[0]["start"] >= min_dur
            if gap > gap_split or text_len > cap or dur > max_dur or ended:
                flush()
        cur.append(w)
    flush()
    # timing: show a moment early, stay at least min_dur, never overlap the next card
    for i, c in enumerate(cues):
        c["start"] = max(0.0, c["start"] - 0.05)
        nxt = cues[i + 1]["start"] - 0.05 if i + 1 < len(cues) else c["end"] + 1.0
        c["end"] = min(max(c["end"] + 0.25, c["start"] + min_dur), nxt)
    return [c for c in cues if c["end"] - c["start"] > 0.2]
