"""Optional extra: easymode's pretrained Ais models (.scnm), loadable from the model context menu.

The list is read from the easymode model repository on Hugging Face, only when the menu is
opened. A chosen model is downloaded to a temporary file, loaded, and the file deleted: nothing
is kept on disk. All network access runs on background threads with a timeout, and every error
is caught here; if Hugging Face is unreachable the menu says so. Nothing else in Ais uses this.
"""
import json
import os
import tempfile
import threading
import urllib.request

REPO_URL = "https://huggingface.co/mgflast/easymode-v2/resolve/main"
TIMEOUT = 10

_lock = threading.Lock()
_entries = None        # [(feature, tag, repo_path)] once fetched; [] if the fetch failed
_offline = False
_fetching = False
_downloading = dict()  # repo_path -> fraction done (0-1)
_ready = []            # [(target, temp_path or None, error or None)]


def _fetch():
    global _entries, _offline, _fetching
    entries, offline = [], False
    try:
        with urllib.request.urlopen(f"{REPO_URL}/registry.json", timeout=TIMEOUT) as r:
            registry = json.load(r)
        for feature, info in sorted(registry.items()):
            for tag, e in sorted((info or {}).get("models", {}).items()):
                weights = (e or {}).get("weights", "")
                if isinstance(weights, str) and weights.endswith(".scnm"):   # .h5 models are easymode-only
                    entries.append((feature, tag, weights))
    except Exception:
        entries, offline = [], True
    with _lock:
        _entries, _offline, _fetching = entries, offline, False


def entries():
    """[(feature, tag, repo_path)], or None while the list is being fetched (the first call starts that)."""
    global _fetching
    with _lock:
        if _entries is None and not _fetching:
            _fetching = True
            threading.Thread(target=_fetch, daemon=True, name="pretrained models list").start()
        return _entries


def offline():
    return _offline


def refresh():
    global _entries
    with _lock:
        if not _fetching:
            _entries = None
    entries()


def progress(repo_path):
    """Download progress (0-1) of a model being downloaded, else None."""
    return _downloading.get(repo_path)


def _download(repo_path, target):
    path = None
    try:
        fd, path = tempfile.mkstemp(suffix=".scnm", prefix="ais_pretrained_")
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(f"{REPO_URL}/{repo_path}", timeout=TIMEOUT) as r:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    _downloading[repo_path] = done / total
        result = (target, path, None)
    except Exception as e:
        discard(path)
        result = (target, None, e)
    with _lock:
        _downloading.pop(repo_path, None)
        _ready.append(result)


def request(repo_path, target):
    """Download a model in the background for `target`; the result shows up in take_ready()."""
    with _lock:
        if repo_path in _downloading:
            return
        _downloading[repo_path] = 0.0
    threading.Thread(target=_download, args=(repo_path, target), daemon=True, name=f"download {repo_path}").start()


def take_ready():
    """[(target, temp_path or None, error or None)] for downloads finished since the last call.
    The caller loads temp_path and then discard()s it."""
    global _ready
    if not _ready:
        return []
    with _lock:
        ready, _ready = _ready, []
    return ready


def discard(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
