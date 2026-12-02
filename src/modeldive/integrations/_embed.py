"""Shared by integrations that embed a third-party web app."""

# Sent with every response of an embedded viewer. The viewers are other
# projects' code, and both try to reach outside services (analytics, version
# checks, web fonts). This policy makes the browser refuse any request that
# does not go back to the local server that served the page, so nothing about
# the user or their model can leave the machine, whatever the viewer's code does.
# 'unsafe-inline' and 'unsafe-eval' stay because both apps rely on them; they
# widen what local script may do, not where data may go.
VIEWER_CSP = "; ".join(
    [
        "default-src 'self' data: blob:",
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob:",
        "style-src 'self' 'unsafe-inline'",
        "connect-src 'self' data: blob:",
        "worker-src 'self' blob:",
        "form-action 'none'",
        "base-uri 'self'",
        # Only ModelDive itself, which is always local, may put a viewer in a frame.
        "frame-ancestors 'self' http://127.0.0.1:* http://localhost:*",
    ]
)
VIEWER_HEADERS = {"Content-Security-Policy": VIEWER_CSP, "Referrer-Policy": "no-referrer"}
