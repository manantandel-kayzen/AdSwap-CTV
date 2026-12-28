"""Versions of a creative + the plain-language change log.

output/
  index.json                         file fingerprint -> (creative name, version)   (a renamed copy is still recognised)
  <name>/
    <name>_v1.mp4, <name>_v2.mp4 ...  every finished version (the original is never touched)
    CHANGELOG.md                     for people, newest first
    history.json                     the same, for the tool (prompts, jobs, number, voice ...)
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

OUT = Path("output")


def fingerprint(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _index():
    p = OUT / "index.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _save_index(ix):
    OUT.mkdir(exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(ix, indent=1))


def safe_name(stem):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "creative"


class Lineage:
    """All versions of one creative."""

    def __init__(self, name):
        self.name = name
        self.dir = OUT / name
        self.path = self.dir / "history.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"name": name, "versions": [], "audits": {}}

    # --- lookup ---
    @staticmethod
    def for_file(path):
        """-> (Lineage, version the file is: 0 = original, n = vn)"""
        fp = fingerprint(path)
        hit = _index().get(fp)
        if hit:
            return Lineage(hit["name"]), hit["version"], fp
        name = safe_name(Path(path).stem)
        base, i = name, 2
        while (OUT / name / "history.json").exists():          # same name, different content: new folder
            name = f"{base}_{i}"; i += 1
        L = Lineage(name)
        L.data.update(original=str(Path(path).resolve()), original_fp=fp, created=_now())
        L.dir.mkdir(parents=True, exist_ok=True)
        L.save()
        ix = _index(); ix[fp] = {"name": name, "version": 0}; _save_index(ix)
        return L, 0, fp

    def latest(self):
        return self.data["versions"][-1]["v"] if self.data["versions"] else 0

    def version(self, v):
        return next((x for x in self.data["versions"] if x["v"] == v), None)

    def file_of(self, v):
        return Path(self.data["original"]) if v == 0 else self.dir / self.version(v)["file"]

    def state(self, v):
        """number / spoken text / voice that version v uses (for follow-up prompts)."""
        if v == 0:
            return {}
        x = self.version(v)
        return {k: x.get(k) for k in ("number", "spoken_text", "voice_id") if x.get(k)}

    def audit_job(self, v):
        return self.data.get("audits", {}).get(str(v))

    # --- writing ---
    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, default=str))

    def next_v(self):
        return self.latest() + 1

    def add_version(self, entry, file_fp):
        self.data["versions"].append(entry)
        self.save()
        ix = _index(); ix[file_fp] = {"name": self.name, "version": entry["v"]}; _save_index(ix)
        self.write_changelog()

    def add_failure(self, entry):
        self.data.setdefault("failed", []).append(entry)
        self.save()
        self.write_changelog()

    def write_changelog(self):
        rows = [(x["time"], "v", x) for x in self.data["versions"]] + [(x["time"], "f", x) for x in self.data.get("failed", [])]
        lines = [f"# {self.name} - change log", "",
                 f"Original: `{Path(self.data.get('original', '')).name}` (never changed)", ""]
        for _, kind, x in sorted(rows, key=lambda r: r[0], reverse=True):
            when = datetime.fromisoformat(x["time"]).strftime("%d %b %Y, %H:%M")
            if kind == "f":
                lines += [f"## Failed · {when}", f"Asked: \"{x['prompt']}\"", f"Built on: {_vname(x['based_on'])}",
                          f"What went wrong: {x['error']}", "No new file was made.", ""]
                continue
            lines += [f"## v{x['v']} · {when} · {x['file']}", f"Asked: \"{x['prompt']}\""]
            if x.get("version_label"):
                lines.append(f"Version: {x['version_label']}")
            if x.get("understood_as"):
                lines.append(f"Understood as: {x['understood_as']}")
            if x["based_on"] != x["v"] - 1:
                lines.append(f"Built on: {_vname(x['based_on'])}")
            for title, key in (("Done", "done"), ("Added automatically", "auto"), ("Already fine (nothing to do)", "skipped")):
                if x.get(key):
                    lines.append(f"{title}:")
                    lines += [f"  - {d}" for d in x[key]]
            if x.get("suggestions"):
                lines.append("Still missing (pay-per-call CTV creative guidelines):")
                lines += [f"  - {s} → {h}" for s, h in x["suggestions"]]
            if x.get("cannot_do"):
                lines.append("Asked for but not possible yet:")
                lines += [f"  - {c}" for c in x["cannot_do"]]
            if x.get("notes"):
                lines.append("Notes:")
                lines += [f"  - {n}" for n in x["notes"]]
            if x.get("review"):
                lines.append("Needs a look:")
                lines += [f"  - {r}" for r in x["review"]]
            lines += [f"Status: {x['status']}", f"Time: {_dur(x.get('seconds', 0))}", ""]
        (self.dir / "CHANGELOG.md").write_text("\n".join(lines))


def _vname(v):
    return "the original" if v == 0 else f"v{v}"


def _dur(s):
    s = int(s)
    return f"{s // 60} min" if s >= 90 else f"{s} s"


def _now():
    return datetime.now().isoformat(timespec="seconds")
