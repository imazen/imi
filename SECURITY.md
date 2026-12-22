# Security Policy

## Supported Versions

The `imij`, `imij-set`, and `imij-table` crates are currently pre-publication (`0.1.0`) on the `main` branch. Security fixes are applied to `main`.

| Version | Supported |
| --- | --- |
| `main` (`0.1.x`) | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities (including decoder crashes, panics on untrusted inputs, unbounded memory allocations, or web/tooling issues) privately via GitHub Security Advisories:

https://github.com/imazen/imi/security/advisories/new

Alternatively, email `lilith@imazen.io` with reproduction details (such as a minimal `.imij` / `.imijset` / `.imitab` input or command line).

Please avoid opening public issues or PRs for undisclosed vulnerabilities until we have confirmed the report and prepared a fix. We aim to acknowledge reports within 7 days.
