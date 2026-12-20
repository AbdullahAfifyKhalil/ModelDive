# Security Policy

## Reporting a Vulnerability

Please **do not open a public GitHub issue** for security vulnerabilities. Use GitHub's private
vulnerability reporting on the repository's **Security** tab
([Report a vulnerability](https://github.com/AbdullahAfifyKhalil/ModelDive/security/advisories/new)).

Include:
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
  explicit user opt-in.
- **Secret exposure**: leakage of stored Hugging Face, Kaggle, or API tokens to logs, crash
  reports, settings files, or unauthenticated endpoints.

## Secret Storage & Privacy

- API keys and tokens are stored in the OS credential store (macOS Keychain, Windows Credential
  Manager, or Linux Secret Service) when available, or in `0600` files under `<settings>/secrets/`.
  They are never written to `settings.json`, crash reports, or logs.
- ModelDive has **zero telemetry** and runs models completely locally. Aside from the optional
  GitHub Releases update check (toggleable in Settings), network requests occur only on explicit
  user actions (Hugging Face Hub, Kaggle, bioinformatics databases, or a configured hosted assistant).
