"""Command line entry point.

modeldive [MODEL]          open the GUI, optionally straight onto a model
modeldive inspect MODEL    print a summary in the terminal
"""

from __future__ import annotations

import argparse
import json
import secrets
import socket
import sys
import threading
import webbrowser
from urllib.parse import quote

from . import __version__
from .core import ModelDiveError, default_registry
from .core.numeric import clean
from .core.summary import summarize

DEFAULT_PORT = 8765


def _human(count: float, units: tuple[str, ...], base: float) -> str:
    for unit in units[:-1]:
        if abs(count) < base:
            return f"{count:.3g}{unit}"
        count /= base
    return f"{count:.3g}{units[-1]}"


def _pick_port(host: str, preferred: int) -> int:
    for port in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, port))
                return s.getsockname()[1]
        except OSError:
            continue
    raise ModelDiveError("Could not find a free port.")


def inspect(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="modeldive inspect", description="Summarise a model file or folder."
    )
    parser.add_argument("model")
    parser.add_argument("--json", action="store_true", help="print the full summary as JSON")
    parser.add_argument("--tensors", type=int, default=12, metavar="N", help="largest tensors to list")
    args = parser.parse_args(argv)

    source = default_registry().open(args.model)
    summary = clean(summarize(source))
    if args.json:
        summary["tensors"] = [t.to_dict() for t in source.tensors]
        print(json.dumps(summary, indent=2))
        return 0

    kind = summary["kind"]
    print(f"{summary['name']}  ({summary['format']})")
    print(f"  {kind['label']}" + (f": {kind['architecture']}" if kind["architecture"] else ""))
    for reason in kind["evidence"]:
        print(f"    from {reason}")
    print(f"  {_human(summary['params'], ('', 'K', 'M', 'B', 'T'), 1000)} parameters in "
          f"{summary['tensor_count']} tensors, {_human(summary['bytes'], ('B', 'KB', 'MB', 'GB', 'TB'), 1024)}")  # fmt: skip
    for row in summary["dtypes"]:
        print(f"    {row['dtype']:<10} {row['tensors']:>6} tensors  "
              f"{_human(row['params'], ('', 'K', 'M', 'B', 'T'), 1000):>7} params")  # fmt: skip
    largest = sorted(source.tensors, key=lambda t: -t.numel)[: args.tensors]
    if largest:
        print("  Largest tensors:")
        width = max(len(t.name) for t in largest)
        for t in largest:
            print(f"    {t.name:<{width}}  {t.dtype:<9} {'x'.join(map(str, t.shape)) or 'scalar'}")
    return 0


def serve(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="modeldive", description=__doc__.strip().splitlines()[0])
    parser.add_argument("model", nargs="?", help="model file or folder to open")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    parser.add_argument("--version", action="version", version=f"modeldive {__version__}")
    args = parser.parse_args(argv)

    import uvicorn

    from .server.app import create_app

    host = "127.0.0.1"
    port = _pick_port(host, args.port)
    token = secrets.token_urlsafe(24)
    # The token rides in the URL fragment, which browsers never send to a
    # server or write to its logs.
    url = f"http://{host}:{port}/#token={token}"
    if args.model:
        url += f"&open={quote(args.model, safe='')}"
    print(f"ModelDive {__version__} is running at:\n\n  {url}\n\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(token=token), host=host, port=port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv[:1] == ["inspect"]:
            return inspect(argv[1:])
        return serve(argv)
    except ModelDiveError as exc:
        print(f"modeldive: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
