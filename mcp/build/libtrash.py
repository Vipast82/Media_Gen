"""5.57.0: a trash for library files and jobs (Victor, 2026-12-18: clean up test data, but recoverably).

Deleting a job or library files in the console moves them into OUTPUT_ROOT/.trash/<group>/ (a rename on the same
dataset: instant, no copy), keeping their place relative to the libraries, and moves the job records with them.
Each delete is one group in the trash: it can be restored (files and jobs back where they were) or deleted for good.
Groups older than LIB_TRASH_KEEP_DAYS (default 7; 0 keeps them until emptied by hand) are purged by the work sweep.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.libtrash")
S = None
KEEP_DAYS = float(os.environ.get("LIB_TRASH_KEEP_DAYS", "7"))
_lock = threading.RLock()


def init(server) -> None:
    global S
    S = server


def root() -> Path:
    return S.OUTPUT_ROOT / ".trash"


def _index_file() -> Path:
    return S.STATE_DIR / "library_trash.json"


def _load() -> list:
    try:
        data = json.loads(_index_file().read_text())
        return [g for g in data if isinstance(g, dict) and g.get("id")]
    except (OSError, ValueError):
        return []


def _save(groups: list) -> None:
    f = _index_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(groups, indent=1))
    tmp.replace(f)


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else 0


class Group:
    """One delete: collect what it moves, then commit() records it in the trash."""

    def __init__(self, kind: str, label: str, library: Optional[str] = None):
        self.id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.kind, self.label, self.library = kind, label, library
        self.files: list = []
        self.jobs: list = []
        self.bytes = 0

    @property
    def dir(self) -> Path:
        return root() / self.id

    def move(self, path: Path) -> bool:
        """Move a library file or folder into this group, keeping its path under OUTPUT_ROOT. False if it is gone
        or outside the libraries."""
        path = Path(path)
        try:
            rel = path.resolve().relative_to(S.OUTPUT_ROOT.resolve())
        except ValueError:
            return False
        if not path.exists() or rel.parts[:1] == (".trash",):
            return False
        dest = self.dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = _size(path)
        shutil.move(str(path), str(dest))
        self.files.append(str(rel))
        self.bytes += size
        return True

    def keep_job(self, rec: dict) -> None:
        """Keep a job record (deleted from the job list) so a restore brings it back."""
        jd = self.dir / "_jobs"
        jd.mkdir(parents=True, exist_ok=True)
        (jd / f"{rec['id']}.json").write_text(json.dumps(rec, default=str))
        self.jobs.append(rec["id"])

    def commit(self) -> Optional[dict]:
        if not self.files and not self.jobs:
            return None
        g = {"id": self.id, "kind": self.kind, "label": self.label, "library": self.library,
             "deleted": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": self.files,
             "jobs": self.jobs, "bytes": self.bytes}
        with _lock:
            groups = _load()
            groups.append(g)
            _save(groups)
        return g


def group_libraries(g: dict) -> set:
    """5.63.0: every library a trash group touches: the one recorded on it and the first folder of each of its files
    (a delete from the Files page records no library)."""
    libs = {str(g["library"])} if g.get("library") else set()
    for rel in g.get("files") or []:
        parts = Path(str(rel)).parts
        if parts:
            libs.add(parts[0])
    return libs


def _shut(g: dict, hidden) -> bool:
    return bool(hidden) and bool(group_libraries(g) & set(hidden))


def list_groups(hidden=()) -> dict:
    """hidden (5.63.0): libraries the caller may not see (private ones without the PIN); their groups are left out:
    a group's label is the deleted job's name (its prompt) and its files are the library's paths."""
    with _lock:
        groups = [g for g in _load() if not _shut(g, hidden)]
    for g in groups:
        g["expires"] = _expires(g)
    groups.sort(key=lambda g: g["deleted"], reverse=True)
    return {"groups": groups, "bytes": sum(int(g.get("bytes") or 0) for g in groups), "keep_days": KEEP_DAYS}


def _expires(g: dict) -> Optional[str]:
    if KEEP_DAYS <= 0:
        return None
    try:
        t = datetime.fromisoformat(g["deleted"])
        return datetime.fromtimestamp(t.timestamp() + KEEP_DAYS * 86400, timezone.utc).isoformat(timespec="seconds")
    except (KeyError, ValueError):
        return None


def restore(ids: list, hidden=()) -> dict:
    """Put groups back: files to their old place (a name that is taken again gets _restored), job records into the
    job list. 5.63.0: groups of a hidden library (a private one without the PIN) are left alone, as if unknown."""
    out = {"restored": [], "errors": []}
    with _lock:
        groups = _load()
        keep = []
        for g in groups:
            if g["id"] not in ids or _shut(g, hidden):
                keep.append(g)
                continue
            gdir = root() / g["id"]
            for rel in g.get("files") or []:
                src, dest = gdir / rel, S.OUTPUT_ROOT / rel
                if not src.exists():
                    out["errors"].append(f"{rel}: no longer in the trash")
                    continue
                if dest.exists():
                    dest = dest.with_name(dest.stem + "_restored" + dest.suffix)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
            for jid in g.get("jobs") or []:
                f = gdir / "_jobs" / f"{jid}.json"
                try:
                    rec = json.loads(f.read_text())
                except (OSError, ValueError):
                    out["errors"].append(f"job {jid}: its record is missing")
                    continue
                with S._lock:
                    S._jobs[jid] = rec
                S._job_file(jid).parent.mkdir(parents=True, exist_ok=True)
                S._job_file(jid).write_text(json.dumps(rec, default=str))
            shutil.rmtree(gdir, ignore_errors=True)
            out["restored"].append(g["id"])
        _save(keep)
    return out


def empty(ids: Optional[list] = None, hidden=()) -> dict:
    """Delete groups for good (all when ids is None). Returns the space freed. 5.63.0: groups of a hidden library (a
    private one without the PIN) stay, also when the whole trash is emptied."""
    freed, gone = 0, []
    with _lock:
        groups = _load()
        keep = []
        for g in groups:
            if (ids is not None and g["id"] not in ids) or _shut(g, hidden):
                keep.append(g)
                continue
            gdir = root() / g["id"]
            freed += _size(gdir)
            shutil.rmtree(gdir, ignore_errors=True)
            gone.append(g["id"])
        _save(keep)
    return {"deleted": gone, "freed_bytes": freed}


def purge() -> dict:
    """Groups past their keep time go for good; folders in the trash with no record are tidied too."""
    if KEEP_DAYS <= 0:
        return {"deleted": [], "freed_bytes": 0}
    now = datetime.now(timezone.utc).timestamp()
    with _lock:
        old = [g["id"] for g in _load() if _age_days(g, now) > KEEP_DAYS]
        known = {g["id"] for g in _load()}
    res = empty(old) if old else {"deleted": [], "freed_bytes": 0}
    if root().is_dir():
        for d in root().iterdir():
            if d.is_dir() and d.name not in known and (now - d.stat().st_mtime) > KEEP_DAYS * 86400:
                shutil.rmtree(d, ignore_errors=True)
    if res["deleted"]:
        log.info("library trash: %d group(s) past %g days deleted for good (%.1f GB)", len(res["deleted"]), KEEP_DAYS,
                 res["freed_bytes"] / 1e9)
    return res


def _age_days(g: dict, now: float) -> float:
    try:
        return (now - datetime.fromisoformat(g["deleted"]).timestamp()) / 86400
    except (KeyError, ValueError):
        return 0.0
