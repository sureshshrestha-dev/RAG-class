import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import secrets
import time

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pymongo.errors import PyMongoError

from src.core.db import db

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET") or secrets.token_urlsafe(32)
security = HTTPBearer(auto_error=False)

USERS: dict[str, dict] = {}
USERS_COLLECTION = "users"


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored 'salt_hex:digest_hex' PBKDF2 hash."""
    try:
        salt_hex, digest_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


async def _find_user(user_id: str) -> dict | None:
    if db.db is not None:
        try:
            doc = await db.db[USERS_COLLECTION].find_one({"user_id": user_id}, {"_id": 0})
            if doc is not None:
                return doc
        except PyMongoError:
            pass
    return USERS.get(user_id)


async def register_user(user_id: str, password: str) -> dict:
    """Register a new user account with a hashed password."""
    clean_id = user_id.strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if await _find_user(clean_id) is not None:
        raise HTTPException(status_code=409, detail="User already exists.")

    record = {
        "user_id": clean_id,
        "password_hash": hash_password(password),
        "role": "user",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    USERS[clean_id] = record
    if db.db is not None:
        try:
            await db.db[USERS_COLLECTION].insert_one(dict(record))
        except PyMongoError:
            pass
    return {"user_id": clean_id, "role": "user"}


async def authenticate_user(user_id: str, password: str) -> dict:
    """Verify user_id and password, raising 401 on mismatch."""
    user = await _find_user(user_id.strip())
    if user is None or not password or not verify_password(password, user.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user_id or password.",
        )
    return {"user_id": user["user_id"], "role": user.get("role", "user")}


def create_access_token(
    user_id: str,
    role: str = "user",
    expires_minutes: int = 1440,
) -> str:
    """Create a signed HS256 JWT access token."""
    header = _b64_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64_encode(
        json.dumps(
            {
                "sub": user_id,
                "role": role,
                "exp": int(time.time()) + expires_minutes * 60,
            }
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64_encode(signature)}"


def decode_access_token(token: str) -> dict:
    """Verify HS256 signature and expiration, returning {'user_id', 'role'}."""
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid token signature.")

        claims = json.loads(_b64_decode(payload_b64))
        if claims.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired.")
        user_id = claims.get("sub")
        if not user_id:
            raise ValueError("Missing subject.")
        return {"user_id": str(user_id), "role": str(claims.get("role", "user"))}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired bearer token: {exc}",
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict:
    """FastAPI dependency that authenticates the caller via Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization Bearer token is required.",
        )
    return decode_access_token(credentials.credentials)


def require_human_agent(current_user: dict = Depends(get_current_user)) -> dict:
    """FastAPI dependency restricting human-takeover and ticket-management routes to staff."""
    if current_user.get("role") not in ("agent", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Human agent or admin role required.",
        )
    return current_user
