import os
from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe
from typing import Protocol

import jwt
from fastapi import HTTPException
from fastapi.security import HTTPBearer

from face_service.models import AuthCredentials

JWT_ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(hours=24)
HTTP_BEARER = HTTPBearer(bearerFormat="JWT")


class AuthTokenProtocol(Protocol):
    def issue(self, username: str) -> str: ...

    def verify(self, token: str) -> str: ...


class AuthToken(AuthTokenProtocol):
    def __init__(self) -> None:
        self.secret = os.environ["JWT_SECRET"].encode("utf-8")
        if len(self.secret) < 32:
            raise ValueError("JWT_SECRET must contain at least 32 bytes")

    def issue(self, username: str) -> str:
        return jwt.encode(
            {
                "sub": username,
                "jti": token_urlsafe(),
                "exp": datetime.now(UTC) + TOKEN_LIFETIME,
            },
            self.secret,
            algorithm=JWT_ALGORITHM,
        )

    def verify(self, token: str) -> str:
        claims = jwt.decode(
            token,
            self.secret,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
        return str(claims["sub"])


class AuthRepository:
    def __init__(self, token: AuthTokenProtocol) -> None:
        self.token = token
        self.users: dict[str, AuthCredentials] = {}
        self.tokens: dict[str, str] = {}

    def register(self, username: str, password: str) -> None:
        user = AuthCredentials(username=username, password=password)
        if self.users.setdefault(username, user) is not user:
            raise HTTPException(status_code=409, detail="Пользователь уже существует")

    def create_token(self, username: str, password: str) -> str:
        user = self.users.get(username)
        if user is None or user.password != password:
            raise HTTPException(status_code=401, detail="Неверный логин или пароль")
        token = self.token.issue(username)
        self.tokens[username] = token
        return token

    def require_token(self, token: str) -> str:
        try:
            username = self.token.verify(token)
            if self.tokens.get(username) != token:
                raise jwt.InvalidTokenError("Токен отсутствует в хранилище")
            return username
        except jwt.InvalidTokenError as error:
            raise HTTPException(
                status_code=401,
                detail="Недействительный или просроченный токен",
                headers={"WWW-Authenticate": "Bearer"},
            ) from error


auth_repository = AuthRepository(token=AuthToken())
