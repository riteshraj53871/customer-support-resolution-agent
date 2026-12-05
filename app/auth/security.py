
from datetime import datetime, timedelta, timezone

import jwt

from app.config import settings

ALGORITHM = "HS256"


def create_token(subject: str, role: str = "customer", minutes: int = 60) -> str:
    if not settings.jwt_secret:
        raise RuntimeError("JWT_SECRET is not set")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """Raises jwt.PyJWTError if the token is invalid, tampered with, or expired."""
    if not settings.jwt_secret:
        raise RuntimeError("JWT_SECRET is not set")
    return jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[ALGORITHM],  # pin the algorithm; never trust the token's own header
        options={"require": ["exp", "sub"]},
    )
