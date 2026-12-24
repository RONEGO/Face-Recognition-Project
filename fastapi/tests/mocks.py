from face_service.auth import AuthTokenProtocol


class AuthTokenMock(AuthTokenProtocol):
    def issue(self, username: str) -> str:
        return username

    def verify(self, token: str) -> str:
        return token
