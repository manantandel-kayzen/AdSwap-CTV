"""Logging for every notebook.

    from adswap.log import setup_logging
    LOG = setup_logging("03_video_detect", job_dir=JOB_DIR)

What it does
- One log file per notebook and job:  workspace/<job>/logs/<notebook>.log
- One running log for the whole project: logs/adswap.log (every notebook, every job)
- Everything printed in the notebook is also written to the log files, with a timestamp
- Errors: the full traceback is written to the log (and still shown in the notebook as usual)
- Python warnings go to the log too
- A header with the versions of the main libraries, so a run can be reproduced

Calling it again with a job folder (e.g. once the job exists) simply adds the job's log file.
"""
from __future__ import annotations

import io
import logging
import platform
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

PROJECT_LOG_DIR = Path("logs")
_FMT = "%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s"
_state = {"tee_out": None, "tee_err": None, "handlers": {}, "name": None}


class _Tee(io.TextIOBase):
    """Writes to the notebook as before AND to the log files (whole lines, timestamped)."""

    def __init__(self, stream, logger, level):
        self.stream, self.logger, self.level, self.buf = stream, logger, level, ""

    def write(self, s):
        try:
            self.stream.write(s)
        except Exception:
            pass
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.rstrip("\r")
            if line.strip() and "\r" not in line:       # progress bars redraw with \r: not worth logging
                self.logger.log(self.level, line)
        return len(s)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")

    def fileno(self):
        return self.stream.fileno()

    def __getattr__(self, name):            # anything else (e.g. Jupyter's set_parent, which routes output to the
        return getattr(self.stream, name)   # right cell) goes to the real stream


def _versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "cv2", "torch", "librosa", "soundfile", "rapidocr_onnxruntime", "scenedetect", "phonenumbers"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    return out


def _file_handler(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(path, encoding="utf-8")
    h.setFormatter(logging.Formatter(_FMT))
    return h


def setup_logging(name: str, job_dir: Path | str | None = None, level=logging.INFO) -> logging.Logger:
    """Start (or extend) logging for notebook `name`. Returns the notebook's logger."""
    log = logging.getLogger("adswap." + name)
    log.setLevel(level)
    log.propagate = False
    files = [PROJECT_LOG_DIR / "adswap.log"]
    if job_dir is not None:
        files.append(Path(job_dir) / "logs" / f"{name}.log")
    new = False
    for f in files:
        key = str(f.resolve())
        if key not in _state["handlers"]:
            h = _file_handler(f)
            _state["handlers"][key] = h
            log.addHandler(h)
            new = True
            if job_dir is not None and f.name != "adswap.log":
                log.info("=" * 70)
                log.info(f"run started: notebook {name}, job {Path(job_dir).name}, {datetime.now().isoformat(timespec='seconds')}")
                log.info(f"versions: {_versions()}")
    # everything printed -> also into the logs (installed once)
    if _state["tee_out"] is None:
        _state["tee_out"] = _Tee(sys.stdout, log, logging.INFO)
        _state["tee_err"] = _Tee(sys.stderr, log, logging.WARNING)
        sys.stdout, sys.stderr = _state["tee_out"], _state["tee_err"]
    else:
        _state["tee_out"].logger = _state["tee_err"].logger = log
    logging.captureWarnings(True)
    wl = logging.getLogger("py.warnings")
    for h in log.handlers:
        if h not in wl.handlers:
            wl.addHandler(h)
    # errors in any cell: full traceback into the log, notebook shows it as usual
    try:
        ip = get_ipython()  # noqa: F821  (exists inside Jupyter)

        def _on_error(shell, etype, value, tb, tb_offset=None):
            log.error("ERROR in a cell: %s: %s\n%s", etype.__name__, value, "".join(traceback.format_exception(etype, value, tb)))
            shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
            return None

        ip.set_custom_exc((Exception,), _on_error)
    except NameError:
        pass
    _state["name"] = name
    if new and job_dir is None:
        log.info(f"logging started for {name} (project log: {PROJECT_LOG_DIR / 'adswap.log'})")
    return log


@contextmanager
def logged_step(log: logging.Logger, name: str, timings: dict | None = None):
    """`with logged_step(LOG, "ocr"):` - logs start / end / duration, and the traceback if it fails."""
    t = time.perf_counter()
    log.info(f"[{name}] start")
    try:
        yield
    except Exception:
        log.error(f"[{name}] FAILED after {time.perf_counter() - t:.1f}s\n{traceback.format_exc()}")
        raise
    finally:
        dt = round(time.perf_counter() - t, 2)
        if timings is not None:
            timings[name] = dt
    log.info(f"[{name}] done in {dt}s")
