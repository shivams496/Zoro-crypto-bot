"""Screen tracked files for common credential spills without printing their values.

This is a preventive check, not a substitute for provider secret scanning or
an audit of historical commits, binary archives, and deployed configuration.
"""

import re
from pathlib import Path, PurePosixPath
from subprocess import check_output


TOKEN_RULES = {
    "Telegram bot token": r"\b\d{7,12}:[A-Za-z0-9_-]{30,}\b",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{25,}\b",
    "Resend API key": r"\bre_[A-Za-z0-9_-]{20,}\b",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
    "Private key": r"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----",
    "Gmail app password assignment": r"""(?im)^\s*GMAIL_APP_PASSWORD\s*[:=]\s*["']?[a-z]{4}(?: ?[a-z]{4}){3}["']?\s*(?:#.*)?$""",
    "Binance key assignment": r"""(?im)^\s*BINANCE_(?:TESTNET_)?(?:API_KEY|API_SECRET|SECRET)\s*[:=]\s*["']?[A-Za-z0-9]{50,}["']?\s*(?:#.*)?$""",
}

TEXT_SUFFIXES = {
    ".py", ".sh", ".ps1", ".md", ".txt", ".json", ".toml", ".ini",
    ".cfg", ".yaml", ".yml", ".html", ".css", ".js", ".ts", ".example", ".sql",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3"}


def forbidden_path(path):
    p = PurePosixPath(path)
    return (p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example")
            or p.suffix.lower() in SENSITIVE_SUFFIXES)


def inspect_text(source):
    """Return rule names and line numbers only, never matched credential text."""
    findings = []
    for label, rule in TOKEN_RULES.items():
        for match in re.finditer(rule, source):
            findings.append((label, source.count("\n", 0, match.start()) + 1))
    return findings


def main():
    files = check_output(["git", "ls-files", "-z"]).decode().split("\0")
    failed = False
    for name in filter(None, files):
        if forbidden_path(name):
            print(f"Forbidden tracked file: {name}")
            failed = True
            continue
        path = Path(name)
        if path.is_symlink():
            print(f"Unexpected tracked symbolic link: {name}")
            failed = True
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            "Dockerfile", ".gitignore", ".dockerignore", ".gitattributes",
        }:
            continue
        for rule, line in inspect_text(path.read_text(encoding="utf-8")):
            print(f"Possible credential: {name}:{line} ({rule})")
            failed = True
    if not failed:
        print("Tracked text credential-pattern checks passed")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
