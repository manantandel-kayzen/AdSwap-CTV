# Setup

Developed on a MacBook Pro (Apple Silicon), python.org Python 3.13, VS Code. Linux works for everything except the
Apple-only speech engines.

## 1. Python environment

```bash
cd adswap-ctv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-voice.txt      # number in the voice, extra spoken mention
# pip install -r requirements-lipsync.txt  # lip sync (parked; heavy)
```

ffmpeg must be on the PATH: `brew install ffmpeg`.

If HTTPS downloads fail with a certificate error on python.org Python, run
`/Applications/Python\ 3.13/Install\ Certificates.command` once (or `pip install certifi`).

## 2. Keys

Copy `.env.example` to `.env` (git ignores it) or export the variables in your shell:

| Variable | Needed for |
|---|---|
| `ELEVENLABS_API_KEY` | changing the number in the voice, extra spoken mention |
| `ANTHROPIC_API_KEY` | AI request reader (optional; without it the rules reader is used) |

Never commit keys. `.env` is in `.gitignore`.

## 3. Models downloaded on first use

| What | Where | Size |
|---|---|---|
| LaMa (removal fills over moving footage) | `models/big-lama.pt` | 206 MB |
| Speech recognition / speaker models | the library's own cache | varies |
| OCR (RapidOCR) | bundled with the package | small |

## 4. Check it works

```bash
python3 -m adswap --help
python3 -m adswap test-prompts            # prompt reader self-test (no video needed)
python3 -m adswap edit --help             # plan-file edits
```

## Mac notes

- Long runs: `caffeinate -i python3 -m adswap ...` keeps the Mac awake.
- Memory: close other apps and open notebooks during batches; each open notebook keeps its own Python process.
- Removal fills use the Apple GPU (MPS) when PyTorch supports it, otherwise the CPU (`ADSWAP_LAMA_DEVICE=cpu` to force).
