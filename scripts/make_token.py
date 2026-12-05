"""Issue a dev token.  Usage: python -m scripts.make_token asha [customer|reviewer]"""
import sys

from app.auth.security import create_token

name = sys.argv[1]
role = sys.argv[2] if len(sys.argv) > 2 else "customer"
print(create_token(f"auth|{name}", role=role))
