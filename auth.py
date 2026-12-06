"""
auth.py
-------
Minimal, dependency-free authentication for the HR Dashboard and Scientist
Portal (this sandbox has no internet access to install a third-party auth
library, and for a small internal tool this is a reasonable stdlib-only
substitute).

Passwords are hashed with PBKDF2-HMAC-SHA256 (stdlib `hashlib`) plus a
random per-user salt — never stored or compared in plain text. This is
adequate for an internal prototype; for a real DRDO deployment, replace
this with your organization's actual identity provider / SSO before
handling real staff credentials.
"""

import os
import hashlib
import binascii
import pandas as pd
import storage

PBKDF2_ITERATIONS = 200_000

DEFAULT_HR_USERNAME = "hr_admin"
DEFAULT_HR_PASSWORD = "ChangeMe@123"  # seeded once; change immediately after first login


def _hash_password(password: str, salt: bytes = None):
    if salt is None:
        salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return binascii.hexlify(dk).decode(), binascii.hexlify(salt).decode()


def _verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    try:
        salt = binascii.unhexlify(salt_hex)
    except (binascii.Error, TypeError):
        return False
    dk, _ = _hash_password(password, salt)
    return dk == hash_hex


def create_user(username: str, password: str, role: str, display_name: str, scientist_id: str = None) -> bool:
    """Returns False if the username is already taken."""
    username = username.strip()
    if not username or storage.username_taken(username):
        return False
    pw_hash, salt = _hash_password(password)
    storage.add_user({
        "username": username,
        "password_hash": pw_hash,
        "salt": salt,
        "role": role,
        "scientist_id": scientist_id,
        "display_name": display_name,
    })
    return True


def verify_login(username: str, password: str, role: str):
    """Returns the user record (dict) on success, or None on failure."""
    user = storage.get_user(username.strip())
    if not user or user.get("role") != role:
        return None
    if _verify_password(password, user["salt"], user["password_hash"]):
        return user
    return None


def change_password(username: str, new_password: str):
    pw_hash, salt = _hash_password(new_password)
    storage.update_user_password(username, pw_hash, salt)


def seed_default_hr_admin():
    """Ensures at least one HR login exists so the dashboard is reachable on
    a fresh install. Safe to call repeatedly — it only creates the account
    if no HR user exists yet."""
    users = storage.load_users()
    if users.empty or not (users["role"] == "hr").any():
        create_user(DEFAULT_HR_USERNAME, DEFAULT_HR_PASSWORD, "hr", "HR Administrator")
