# Security

Please report vulnerabilities privately, through a
[security advisory](https://github.com/ruuOnChain/reverse-engineer-any-fund/security/advisories/new) or by direct message to
[@RuuOnChain](https://x.com/RuuOnChain), and not as a public issue.

What to know when you use the library:

- It makes no network calls and needs no credentials. If a version of it asks for a key, it is not ours.
- `--load file.py` and installed plugins **run code**. Only load files that you have read.
- Blueprints are TOML and cannot run code. They can still describe a ruinous portfolio.
- 13F files are parsed with the standard XML parser, and files with a DTD are refused.

Only the latest release receives fixes.
