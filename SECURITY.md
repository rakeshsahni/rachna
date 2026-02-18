# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability in Rachna, please report it responsibly.

**Do NOT open a public GitHub issue for security vulnerabilities.**

Instead, please use [GitHub Security Advisories](https://github.com/rakeshsahni/rachna/security/advisories/new) to report vulnerabilities privately.

### What to include:

- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

### Response timeline:

- **Acknowledgment**: Within 48 hours
- **Assessment**: Within 7 days
- **Fix**: Dependent on severity, typically within 30 days

## Security Design Principles

Rachna follows these security principles:

1. **Fully offline**: After initial setup, no network calls are made
2. **No telemetry**: Zero analytics, tracking, or data collection
3. **No secrets**: No API keys required for core functionality
4. **User-space install**: No root/admin privileges required
5. **Auditable**: All source code is open-source (MIT license)
6. **Version-bounded dependencies**: All packages have minimum version bounds
7. **No eval()**: No dynamic code execution from user input
8. **Input sanitization**: All user inputs are sanitized before processing
