"""User accounts, password hashing (PBKDF2-SHA256, 200k iterations) and personalisation profiles."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

LOGIN_FREE_FAILS = 5        # failures allowed per username in 15 minutes before a delay applies
LOGIN_MAX_DELAY = 300       # the delay doubles with each further failure, up to 5 minutes (never a hard lock)
SPRAY_LIMIT = 50            # failures across ALL usernames in 5 minutes -> everyone waits 10 s between tries

ROLES = ["student", "staff", "office", "admin"]
DEFAULT_PROFILE = {"persona": "friendly", "group": None, "staff_code": None, "home_view": "My week",
                   "enabled_tools": None, "show_tool_steps": True, "show_costs": None,
                   "must_change_password": False}


def clean_name(name: str) -> str:
    """Display names go into the system prompt: plain text, one line, at most 60 characters."""
    return re.sub(r"[^\w .,'()-]", "", name or "").strip()[:60]


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


class Auth:
    def __init__(self, db):
        self.db = db

    def create_user(self, username: str, password: str, display_name: str, role: str = "student",
                    profile: dict | None = None):
        username = username.strip().lower()
        if not username or not username.replace("_", "").replace(".", "").isalnum():
            raise ValueError("Username may contain letters, digits, dots and underscores only.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if role not in ROLES:
            raise ValueError("Unknown role.")
        if self.db.q("SELECT 1 FROM users WHERE username=?", (username,)):
            raise ValueError("That username is taken.")
        salt = secrets.token_hex(16)
        self.db.x("INSERT INTO users VALUES (?,?,?,?,?,?,?)",
                  (username, clean_name(display_name) or username, role, salt, _hash(password, salt),
                   json.dumps({**DEFAULT_PROFILE, **(profile or {})}), time.time()))

    def wait_seconds(self, username: str) -> int:
        """Seconds before this username may try again (stored in the database, so it survives restarts)."""
        now = time.time()
        self.db.x("DELETE FROM login_failures WHERE ts < ?", (now - 86400,))
        mine = [r["ts"] for r in self.db.q("SELECT ts FROM login_failures WHERE username=? AND ts>? ORDER BY ts",
                                           (username, now - 900))]
        wait = 0.0
        if len(mine) >= LOGIN_FREE_FAILS:
            delay = min(LOGIN_MAX_DELAY, 15 * 2 ** (len(mine) - LOGIN_FREE_FAILS))
            wait = mine[-1] + delay - now
        recent = self.db.q("SELECT COUNT(*) n, MAX(ts) last FROM login_failures WHERE ts>?", (now - 300,))[0]
        if recent["n"] >= SPRAY_LIMIT:
            wait = max(wait, recent["last"] + 10 - now)
        return max(0, int(wait + 0.999))

    def locked(self, username: str) -> bool:
        return self.wait_seconds(username) > 0

    def login(self, username: str, password: str) -> dict | None:
        """Returns the user, or None. Raises PermissionError while the account is throttled."""
        username = username.strip().lower()
        wait = self.wait_seconds(username)
        if wait:
            raise PermissionError(f"Too many failed sign-in attempts. Try again in {wait} seconds.")
        r = self.db.q("SELECT * FROM users WHERE username=?", (username,))
        ok = bool(r) and hmac.compare_digest(_hash(password, r[0]["salt"]), r[0]["pw_hash"])
        if not r:
            _hash(password, "00" * 16)  # constant-ish time for unknown users
        if not ok:
            self.db.x("INSERT INTO login_failures VALUES (?,?)", (username[:64], time.time()))
            return None
        self.db.x("DELETE FROM login_failures WHERE username=?", (username,))
        return self.user(username)

    def user(self, username: str) -> dict | None:
        r = self.db.q("SELECT username, display_name, role, profile FROM users WHERE username=?", (username,))
        if not r:
            return None
        u = r[0]
        u["profile"] = {**DEFAULT_PROFILE, **json.loads(u["profile"] or "{}")}
        return u

    def update_profile(self, username: str, **changes):
        if "display_name" in changes:
            self.db.x("UPDATE users SET display_name=? WHERE username=?",
                      (clean_name(changes.pop("display_name")) or username, username))
        u = self.user(username)
        prof = {**u["profile"], **changes}
        self.db.x("UPDATE users SET profile=? WHERE username=?", (json.dumps(prof), username))
        return prof

    def set_password(self, username: str, password: str):
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        salt = secrets.token_hex(16)
        self.db.x("UPDATE users SET salt=?, pw_hash=? WHERE username=?", (salt, _hash(password, salt), username))
        self.update_profile(username, must_change_password=False)

    def set_role(self, username: str, role: str):
        if role not in ROLES:
            raise ValueError("Unknown role.")
        self.db.x("UPDATE users SET role=? WHERE username=?", (role, username))

    def users(self):
        return self.db.q("SELECT username, display_name, role, created FROM users ORDER BY created")

    def ensure_demo_users(self, secrets_dir: str | Path | None = None):
        """First run only.

        admin: password from TT_ADMIN_PASSWORD, otherwise a random one written to data/initial_admin_password.txt
               (owner-only permissions) and printed once to the console; it must be changed at first sign-in.
        demo accounts (student, mz, office): only when TT_DEMO=1 is set explicitly; password from
               TT_<NAME>_PASSWORD or "<name>-demo-2026". Never set TT_DEMO=1 on a real deployment.
        """
        if self.db.q("SELECT 1 FROM users LIMIT 1"):
            return []
        made = []
        pw = os.environ.get("TT_ADMIN_PASSWORD")
        generated = not pw
        if generated:
            pw = secrets.token_urlsafe(12)
            f = Path(secrets_dir or Path(self.db.path).parent) / "initial_admin_password.txt"
            f.write_text(pw + "\n")
            os.chmod(f, 0o600)
            print(f"[timetable] admin password generated and saved to {f}; change it after signing in.")
        self.create_user("admin", pw, "Timetable Admin", "admin",
                         {"persona": "concise", "must_change_password": generated})
        made.append("admin")
        if os.environ.get("TT_DEMO") == "1":
            demo = [("office", "Timetabling Office", "office", {"persona": "formal"}),
                    ("mz", "MZ (lecturer)", "staff", {"persona": "concise", "staff_code": "MZ"}),
                    ("student", "CS4 Student", "student", {"persona": "friendly", "group": "CS4"})]
            for name, disp, role, prof in demo:
                self.create_user(name, os.environ.get(f"TT_{name.upper()}_PASSWORD", f"{name}-demo-2026"), disp,
                                 role, prof)
                made.append(name)
        return made
