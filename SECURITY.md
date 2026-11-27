# Security Policy

## Supported Versions

| Version / Branch | Supported |
| :--- | :---: |
| `main` (Latest Gemini + PyBullet Hardened Build) | :white_check_mark: |
| Legacy pre-hardening commits (`< 1.0`) | :x: |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, exposed credentials, or safety-bypass exploits in the autonomous decision pipeline.

Instead, report vulnerabilities privately via **[GitHub Private Vulnerability Reporting](https://github.com/Sanjay-1029/REROUTE/security/advisories/new)** on this repository:

1. Provide a concise description of the vulnerability and affected file/line numbers.
2. Include a minimal offline reproduction script if applicable.
3. Allow up to **72 hours** for initial triage and response.

## API Key & Credential Guidelines

- **Never commit `.env`:** Keep `GEMINI_API_KEY` exclusively in local environment variables or an untracked `.env` file (enforced via `.gitignore`).
- **Rotate leaked keys immediately:** If an API key is ever pasted into logs, commits, or pull requests, revoke and regenerate it immediately in Google AI Studio.
- **Untrusted Model Output:** All LLM outputs are treated as untrusted advisory proposals and must pass `RerouteRecommendationSchema` (Pydantic), `recommendation_validator.py`, and `decision_selector.py` Wilson LCB risk gates before execution.
