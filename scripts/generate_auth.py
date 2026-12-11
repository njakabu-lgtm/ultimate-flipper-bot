#!/usr/bin/env python3
"""Generate a Streamlit-Authenticator secrets block.

Usage:
    python scripts/generate_auth.py --write
    python scripts/generate_auth.py --username kanha --email me@example.com

The password is read with getpass unless --password is supplied. Only the
bcrypt hash is written; the plaintext password is never stored.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import secrets
import sys
from pathlib import Path

USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_PATH = Path(".streamlit/secrets.toml")


def toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def build_block(
    username: str, email: str, name: str, password_hash: str
) -> str:
    cookie_key = secrets.token_hex(32)
    return (
        "[auth]\n"
        f"cookie = {{ name = \"flipper_auth\", key = \"{cookie_key}\", expiry_days = 1 }}\n"
        "\n"
        f"[auth.credentials.usernames.{username}]\n"
        f"email = {toml_string(email)}\n"
        f"name = {toml_string(name)}\n"
        f"password = {toml_string(password_hash)}\n"
        "\n"
        "# Add the dashboard's GitHub access. The token needs Contents: read\n"
        "# and Actions: read/write for this repository.\n"
        "# [github]\n"
        "# token = \"github_pat_...\"\n"
        "# owner = \"your-github-name\"\n"
        "# repo = \"ultimate-flipper-bot\"\n"
        "# workflow = \"mt5_bot.yml\"\n"
        "# ref = \"main\"\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Streamlit auth secrets")
    parser.add_argument("--username", default="kanha")
    parser.add_argument("--email", default="kanha@example.com")
    parser.add_argument("--name", default="Kanha")
    parser.add_argument("--password", help="password (omit for a secure prompt)")
    parser.add_argument(
        "--write",
        action="store_true",
        help="write .streamlit/secrets.toml instead of printing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing secrets.toml",
    )
    parser.add_argument("--path", default=str(DEFAULT_PATH))
    args = parser.parse_args()

    if not USERNAME_RE.match(args.username):
        print(
            "username must contain only letters, numbers, underscore or hyphen",
            file=sys.stderr,
        )
        return 2

    password = args.password
    if password is None:
        password = getpass.getpass("Master password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("passwords do not match", file=sys.stderr)
            return 2
    if len(password) < 10:
        print("use at least 10 characters", file=sys.stderr)
        return 2

    try:
        import bcrypt
    except ImportError:
        print(
            "bcrypt is missing. Install the dashboard dependencies first:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode(
        "utf-8"
    )
    block = build_block(args.username, args.email, args.name, password_hash)

    if not args.write:
        print(block)
        return 0

    path = Path(args.path)
    if path.exists() and not args.force:
        print(
            f"{path} already exists. Re-run with --force to overwrite, or copy the "
            "printed block into it manually.",
            file=sys.stderr,
        )
        return 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(block, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    print(f"Wrote {path}")
    print("Add the [github] section, then start the dashboard:")
    print("  streamlit run dashboard.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
