# Security Policy

## Reporting a Vulnerability

Please **do not put the details of a vulnerability in a public GitHub issue**.

1. If the repository's **Security** tab has a **Report a vulnerability** button
   ([direct link](https://github.com/AbdullahAfifyKhalil/ModelDive/security/advisories/new)), use it:
   the report is private.
2. If there is no such button, open a normal issue titled "Security: private contact request". Say
   only that you have a report and how you can be reached; no details, no reproducer. A maintainer
   will answer with a private channel.

In the private report, include:
- The ModelDive version (`modeldive --version` or the About view) and OS/architecture.
- A minimal reproducer (small model file, crafted archive, or HTTP/MCP request).
- Expected vs. actual impact.

We aim to acknowledge reports within seven days and coordinate a fix before public disclosure.

## Security Scope

ModelDive opens untrusted binary model files (GGUF, safetensors, ONNX, PyTorch pickle, TFLite,
Core ML, archives, bioinformatics containers) and runs an optional local HTTP/MCP server. In scope:

- **Memory safety & parser DoS**: crashes, panics, hangs, or unbounded allocations triggered by
  malformed model, dataset, or bioinformatics files.
- **Arbitrary code execution from model files**: the PyTorch pickle reader uses a restricted
  scanner that never imports globals or executes bytecode; any bypass is a critical vulnerability.
- **Local HTTP API / MCP / WebXR server**: authentication bypass, scope escalation, cross-origin
  requests accepted from non-local origins (DNS rebinding), or binding beyond `127.0.0.1` without
  explicit user opt-in. Headset mode is that opt-in for the local network: a device pairs with the
  QR link or a 6-digit code that lasts ten minutes, is used once, and is replaced after five wrong
  tries.
- **Updates**: anything that makes the in-app updater install a file whose SHA-256 is not listed in
  a `SHA256SUMS.txt` signed by the release key ([`RELEASE_ED25519.pub`](RELEASE_ED25519.pub)).
- **Secret exposure**: leakage of stored Hugging Face, Kaggle, or API tokens to logs, crash
  reports, settings files, or unauthenticated endpoints.

## Secret Storage & Privacy

- API keys and tokens are stored in the OS credential store (macOS Keychain, Windows Credential
  Manager, or Linux Secret Service) when available, or in `0600` files under `<settings>/secrets/`.
  They are never written to `settings.json`, crash reports, or logs.
- ModelDive has **zero telemetry** and runs models completely locally. Aside from the
  GitHub Releases update check (once a day, can be switched off in Settings), network requests occur only on explicit
  user actions (Hugging Face Hub, Kaggle, bioinformatics databases, or a configured hosted assistant).
