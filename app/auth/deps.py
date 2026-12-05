
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.security import decode_token
from app.db.models import Customer
from app.db.session import get_session

bearer = HTTPBearer(auto_error=False)


def get_current_customer(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    session: Session = Depends(get_session),
) -> Customer:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    try:
        claims = decode_token(creds.credentials)
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")

    if claims.get("role") != "customer":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Customer access required")

    customer = session.scalar(
        select(Customer).where(Customer.external_auth_subject == claims["sub"])
    )
    if customer is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    return customer