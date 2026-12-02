"""ModelDive bridge: drive the running app from Python or Jupyter (ROADMAP E26).

The app (window with the local API on, or ``modeldive serve``) exposes every feature as a
capability over HTTP on 127.0.0.1. This module calls them and turns results into numpy arrays and
pandas tables when those packages are installed. Only the standard library is required.

    import modeldive
    md = modeldive.connect()                    # URL/token from env or `modeldive token`
    md.call("model.open", path="/models/qwen.gguf")
    md.view.attention.select(layer=3, head=5)   # = md.call("view.attention.select", ...)
    w = md.tensor("blk.0.attn_q.weight")        # numpy array in the tensor's shape
    df = md.results(kind="eval")                # pandas DataFrame of stored results
    png = md.snapshot("Attention", theme="dark")

In Jupyter: ``%load_ext modeldive`` then ``%md model.current`` or ``%md view.eval.read {}``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request

__all__ = ["Client", "connect", "ModelDiveError", "load_ipython_extension"]
__version__ = "0.1.0"

DEFAULT_URL = "http://127.0.0.1:8765"


class ModelDiveError(RuntimeError):
    """A capability call failed; ``code`` is the API's error code (not_found, forbidden, …)."""

    def __init__(self, code, message, status=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status


def _cli_token(binary=None):
    exe = binary or os.environ.get("MODELDIVE_BIN") or shutil.which("modeldive")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "token"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        v = json.loads(out)
        return v if isinstance(v, str) else None
    except ValueError:
        return out or None


class _Path:
    """``md.view.attention.select(layer=3)`` → ``md.call("view.attention.select", layer=3)``."""

    def __init__(self, client, parts):
        self._client, self._parts = client, parts

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Path(self._client, self._parts + [name])

    def __call__(self, **args):
        return self._client.call(".".join(self._parts), **args)

    def __repr__(self):
        return f"<capability {'.'.join(self._parts)}>"


class Client:
    def __init__(self, url=None, token=None, timeout=600):
        self.url = (url or os.environ.get("MODELDIVE_API_URL") or DEFAULT_URL).rstrip("/")
        self.token = token or os.environ.get("MODELDIVE_API_TOKEN") or _cli_token()
        self.timeout = timeout

    # -- plumbing ---------------------------------------------------------------------------
    def _request(self, method, path, body=None, raw=False, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout + 30) as r:
                payload = r.read()
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            try:
                err = json.loads(text).get("error", {})
            except ValueError:
                err = {"code": "http_%d" % e.code, "message": text[:300]}
            raise ModelDiveError(err.get("code", "failed"), err.get("message", ""), e.code) from None
        except urllib.error.URLError as e:
            raise ModelDiveError("unavailable", f"cannot reach the app at {self.url} ({e.reason}); turn on the local API (Serve view) or run `modeldive serve`") from None
        if raw:
            return payload
        return json.loads(payload.decode()) if payload else None

    # -- capabilities -----------------------------------------------------------------------
    def call(self, name, args=None, /, **kwargs):
        """Run one capability and return its result (long ones wait for the task)."""
        body = dict(args or {})
        body.update(kwargs)
        q = urllib.parse.urlencode({"timeout": int(self.timeout)})
        return self._request("POST", f"/v1/call/{urllib.parse.quote(name)}?{q}", body)

    def capabilities(self):
        r = self._request("GET", "/v1/capabilities")
        return r.get("capabilities", r) if isinstance(r, dict) else r

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Path(self, [name])

    def __dir__(self):
        return sorted(set(super().__dir__()) | {"view", "model", "views", "results", "tensors", "jobs", "runner", "workspace"})

    def health(self):
        try:
            return self._request("GET", "/health", timeout=5)
        except ModelDiveError:
            return None

    # -- conveniences returning numpy / pandas ----------------------------------------------
    def tensor(self, name, start=0, count=None):
        """A weight tensor as a numpy array (reshaped when the whole tensor is read)."""
        import numpy as np

        first = self.call("tensors.data", name=name, start=start, count=min(count or 65536, 65536))
        numel = int(first["numel"])
        want = (numel - start) if count is None else min(count, numel - start)
        parts, got = [first["values"]], len(first["values"])
        while got < want:
            r = self.call("tensors.data", name=name, start=start + got, count=min(65536, want - got))
            parts.append(r["values"])
            got += len(r["values"])
        a = np.asarray([v for p in parts for v in p], dtype=np.float32)
        shape = first.get("shape") or []
        if start == 0 and want == numel and shape:
            # GGUF lists dimensions fastest-first; safetensors slowest-first. The app reports
            # them as stored, so reshape when the product matches.
            dims = [int(d) for d in shape]
            if int(np.prod(dims)) == numel:
                a = a.reshape(dims)
        return a

    def results(self, kind=None, limit=200):
        """Stored results as a pandas DataFrame (one row per record, metrics as columns)."""
        args = {"limit": limit}
        if kind:
            args["kind"] = kind
        rows = self.call("results.list", **args).get("results", [])
        flat = []
        for r in rows:
            row = {k: r.get(k) for k in ("id", "kind", "model", "when", "title")}
            m = r.get("metrics") or {}
            if isinstance(m, dict):
                row.update(m)
            elif isinstance(m, list):
                for x in m:
                    if isinstance(x, (list, tuple)) and len(x) == 2:
                        row[x[0]] = x[1]
            flat.append(row)
        try:
            import pandas as pd

            return pd.DataFrame(flat)
        except ImportError:
            return flat

    def data(self, view_action):
        """The ``data`` part of a view action's result, e.g. ``md.data("view.eval.read")``."""
        r = self.call(view_action)
        return r.get("data", r) if isinstance(r, dict) else r

    def table(self, view_action, key):
        """A list inside a view's data as a DataFrame, e.g. ``md.table("view.dataset_link.read", "loss")``."""
        rows = self.data(view_action).get(key, [])
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:
            return rows

    def snapshot(self, view, theme=None, width=None, height=None):
        """PNG bytes of a view as the app draws it (shows inline in Jupyter via IPython.display.Image)."""
        q = {k: v for k, v in (("theme", theme), ("width", width), ("height", height)) if v}
        path = "/v1/snapshot/" + urllib.parse.quote(view) + ".png" + ("?" + urllib.parse.urlencode(q) if q else "")
        return self._request("GET", path, raw=True)

    def __repr__(self):
        return f"<modeldive.Client {self.url}>"


def connect(url=None, token=None, timeout=600):
    """A client for the running app (``MODELDIVE_API_URL`` / ``MODELDIVE_API_TOKEN`` or the CLI's token)."""
    return Client(url, token, timeout)


# -- Jupyter ----------------------------------------------------------------------------------
_client = None


def _md_magic(line):
    global _client
    if _client is None:
        _client = connect()
    line = line.strip()
    name, _, rest = line.partition(" ")
    args = json.loads(rest) if rest.strip() else {}
    return _client.call(name, **args)


def load_ipython_extension(ipython):
    """``%load_ext modeldive``: adds ``%md <capability> {json}``."""
    ipython.register_magic_function(_md_magic, magic_kind="line", magic_name="md")
