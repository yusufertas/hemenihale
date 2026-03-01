import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.auth.dependencies import AccessTokenBearer, RefreshTokenBearer
from src.auth.schemas import UserCreateModel, UserLoginModel
from src.auth.service import UserService
from src.auth.utils import (
    ACCESS_TOKEN_EXPIRY,
    create_access_token,
    create_url_safe_token,
    decode_token,
    decode_url_safe_token,
    generate_passwd_hash,
    verify_password,
)
from src.db.models import User
from src.errors import (
    AccessTokenRequired,
    InvalidCredentials,
    InvalidToken,
    RefreshTokenRequired,
    RevokedToken,
    UserAlreadyExists,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_user(**kwargs) -> User:
    defaults = dict(
        uid=uuid.uuid4(),
        email="test@test.com",
        phone="05050505050",
        first_name="Test",
        last_name="User",
        password_hash=generate_passwd_hash("password123"),
        role="buyer",
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    defaults.update(kwargs)
    return User(**defaults)


def _make_session(return_user=None) -> AsyncMock:
    session = AsyncMock()
    exec_result = MagicMock()
    exec_result.first.return_value = return_user
    session.exec = AsyncMock(return_value=exec_result)
    session.add = MagicMock()
    session.commit = AsyncMock()
    return session


def _override_session(session):
    """Return a FastAPI dependency override that yields the given session."""

    async def _override():
        yield session

    return _override


@pytest.fixture
def mock_user():
    return _make_user()


@pytest.fixture
def test_app():
    """Fresh FastAPI app with auth router and minimal exception handlers."""
    from src.auth.routes import auth_router

    app = FastAPI()
    app.include_router(auth_router, prefix="/api/v1/auth", tags=["auth"])

    @app.exception_handler(UserAlreadyExists)
    async def _user_exists(req, exc):
        return JSONResponse({"error": "user_exists"}, status_code=403)

    @app.exception_handler(InvalidCredentials)
    async def _invalid_creds(req, exc):
        return JSONResponse({"error": "invalid_credentials"}, status_code=400)

    @app.exception_handler(InvalidToken)
    async def _invalid_token(req, exc):
        return JSONResponse({"error": "invalid_token"}, status_code=401)

    @app.exception_handler(AccessTokenRequired)
    async def _access_token_req(req, exc):
        return JSONResponse({"error": "access_token_required"}, status_code=401)

    @app.exception_handler(RefreshTokenRequired)
    async def _refresh_token_req(req, exc):
        return JSONResponse({"error": "refresh_token_required"}, status_code=403)

    @app.exception_handler(RevokedToken)
    async def _revoked_token(req, exc):
        return JSONResponse({"error": "revoked_token"}, status_code=401)

    return app


# ---------------------------------------------------------------------------
# 1. generate_passwd_hash
# ---------------------------------------------------------------------------


class TestGeneratePasswdHash:
    def test_returns_string(self):
        assert isinstance(generate_passwd_hash("secret"), str)

    def test_different_from_plaintext(self):
        pwd = "secret"
        assert generate_passwd_hash(pwd) != pwd

    def test_unique_hashes_for_same_password(self):
        pwd = "secret"
        assert generate_passwd_hash(pwd) != generate_passwd_hash(pwd)

    def test_bcrypt_prefix(self):
        assert generate_passwd_hash("secret").startswith("$2b$")


# ---------------------------------------------------------------------------
# 2. verify_password
# ---------------------------------------------------------------------------


class TestVerifyPassword:
    def test_correct_password_returns_true(self):
        hashed = generate_passwd_hash("correct")
        assert verify_password("correct", hashed) is True

    def test_wrong_password_returns_false(self):
        hashed = generate_passwd_hash("correct")
        assert verify_password("wrong", hashed) is False

    def test_case_sensitive(self):
        hashed = generate_passwd_hash("Secret")
        assert verify_password("secret", hashed) is False


# ---------------------------------------------------------------------------
# 3. create_access_token / decode_token
# ---------------------------------------------------------------------------


class TestCreateAndDecodeToken:
    def test_returns_non_empty_string(self):
        token = create_access_token({"email": "a@b.com"})
        assert isinstance(token, str) and len(token) > 0

    def test_access_token_has_refresh_false(self):
        token = create_access_token({"email": "a@b.com"})
        assert decode_token(token)["refresh"] is False

    def test_refresh_token_has_refresh_true(self):
        token = create_access_token({"email": "a@b.com"}, refresh=True)
        assert decode_token(token)["refresh"] is True

    def test_user_data_preserved(self):
        user_data = {"email": "a@b.com", "user_uid": str(uuid.uuid4())}
        token = create_access_token(user_data)
        assert decode_token(token)["user"] == user_data

    def test_token_contains_jti(self):
        token = create_access_token({"email": "a@b.com"})
        data = decode_token(token)
        assert "jti" in data and len(data["jti"]) > 0

    def test_two_tokens_have_different_jtis(self):
        user_data = {"email": "a@b.com"}
        jti1 = decode_token(create_access_token(user_data))["jti"]
        jti2 = decode_token(create_access_token(user_data))["jti"]
        assert jti1 != jti2

    def test_custom_expiry_token_is_valid(self):
        token = create_access_token({"email": "a@b.com"}, expiry=timedelta(minutes=5))
        assert decode_token(token) is not None

    def test_default_expiry_token_can_be_decoded(self):
        # Just verify the token with default expiry decodes successfully
        token = create_access_token({"email": "a@b.com"})
        data = decode_token(token)
        assert data is not None
        assert "exp" in data


class TestDecodeToken:
    def test_valid_token_returns_dict(self):
        token = create_access_token({"email": "a@b.com"})
        assert isinstance(decode_token(token), dict)

    def test_invalid_token_returns_none(self):
        assert decode_token("not.a.jwt.token") is None

    def test_expired_token_returns_none(self):
        # Use a large negative delta so the token is expired regardless of timezone
        token = create_access_token(
            {"email": "a@b.com"}, expiry=timedelta(days=-1)
        )
        assert decode_token(token) is None

    def test_tampered_signature_returns_none(self):
        token = create_access_token({"email": "a@b.com"})
        assert decode_token(token[:-5] + "XXXXX") is None

    def test_empty_string_returns_none(self):
        assert decode_token("") is None


# ---------------------------------------------------------------------------
# 4. URL-safe tokens
# ---------------------------------------------------------------------------


class TestUrlSafeToken:
    def test_roundtrip(self):
        data = {"email": "a@b.com", "uid": "123"}
        assert decode_url_safe_token(create_url_safe_token(data)) == data

    def test_returns_string(self):
        assert isinstance(create_url_safe_token({"k": "v"}), str)

    def test_different_data_different_tokens(self):
        t1 = create_url_safe_token({"email": "a@b.com"})
        t2 = create_url_safe_token({"email": "b@b.com"})
        assert t1 != t2

    def test_invalid_token_returns_none(self):
        assert decode_url_safe_token("not-a-valid-token") is None

    def test_empty_string_returns_none(self):
        assert decode_url_safe_token("") is None


# ---------------------------------------------------------------------------
# 5. UserCreateModel
# ---------------------------------------------------------------------------


class TestUserCreateModel:
    _VALID = {
        "first_name": "John",
        "last_name": "Doe",
        "phone": "05050505050",
        "email": "john@example.com",
        "password": "testpass123",
        "role": "buyer",
    }

    def _data(self, **overrides):
        return {**self._VALID, **overrides}

    def test_valid_buyer(self):
        m = UserCreateModel(**self._VALID)
        assert m.first_name == "John"
        assert m.role == "buyer"

    def test_valid_seller(self):
        assert UserCreateModel(**self._data(role="seller")).role == "seller"

    def test_invalid_role_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(role="admin"))

    def test_password_too_short_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(password="abc"))

    def test_first_name_too_long_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(first_name="A" * 26))

    def test_last_name_too_long_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(last_name="B" * 26))

    def test_email_too_long_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(email="a" * 35 + "@co.com"))

    def test_phone_too_long_raises(self):
        with pytest.raises(ValidationError):
            UserCreateModel(**self._data(phone="0" * 16))


# ---------------------------------------------------------------------------
# 6. UserLoginModel
# ---------------------------------------------------------------------------


class TestUserLoginModel:
    def test_email_only_valid(self):
        m = UserLoginModel(email="a@b.com", password="password123")
        assert m.email == "a@b.com"
        assert m.phone is None

    def test_phone_only_valid(self):
        m = UserLoginModel(phone="05050505050", password="password123")
        assert m.phone == "05050505050"
        assert m.email is None

    def test_both_email_and_phone_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            UserLoginModel(email="a@b.com", phone="050", password="password123")
        assert "not both" in str(exc_info.value)

    def test_neither_identifier_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            UserLoginModel(password="password123")
        assert "email or a phone" in str(exc_info.value)

    def test_password_too_short_raises(self):
        with pytest.raises(ValidationError):
            UserLoginModel(email="a@b.com", password="abc")


# ---------------------------------------------------------------------------
# 7. UserService
# ---------------------------------------------------------------------------


class TestUserService:
    @pytest.mark.asyncio
    async def test_get_user_by_email_found(self):
        user = _make_user()
        result = await UserService().get_user_by_email(
            "test@test.com", _make_session(return_user=user)
        )
        assert result is user

    @pytest.mark.asyncio
    async def test_get_user_by_email_not_found(self):
        result = await UserService().get_user_by_email(
            "nobody@test.com", _make_session(return_user=None)
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_get_user_by_phone_found(self):
        user = _make_user()
        result = await UserService().get_user_by_phone(
            "05050505050", _make_session(return_user=user)
        )
        assert result is user

    @pytest.mark.asyncio
    async def test_get_user_by_phone_not_found(self):
        result = await UserService().get_user_by_phone(
            "00000000000", _make_session(return_user=None)
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_user_exists_returns_true(self):
        result = await UserService().user_exists(
            "test@test.com", _make_session(return_user=_make_user())
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_user_exists_returns_false(self):
        result = await UserService().user_exists(
            "nobody@test.com", _make_session(return_user=None)
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_create_user_adds_and_commits(self):
        session = _make_session()
        user_data = UserCreateModel(
            first_name="Jane",
            last_name="Doe",
            phone="05050505050",
            email="jane@test.com",
            password="password123",
            role="seller",
        )
        result = await UserService().create_user(user_data, session)

        session.add.assert_called_once()
        session.commit.assert_awaited_once()
        assert result.email == "jane@test.com"

    @pytest.mark.asyncio
    async def test_create_user_hashes_password(self):
        session = _make_session()
        user_data = UserCreateModel(
            first_name="Jane",
            last_name="Doe",
            phone="05050505050",
            email="jane@test.com",
            password="plaintext123",
            role="buyer",
        )
        result = await UserService().create_user(user_data, session)

        assert result.password_hash != "plaintext123"
        assert verify_password("plaintext123", result.password_hash)

    @pytest.mark.asyncio
    async def test_update_user_sets_fields(self):
        user = _make_user(first_name="Old", last_name="Name")
        session = AsyncMock()
        session.commit = AsyncMock()

        result = await UserService().update_user(
            user, {"first_name": "New", "last_name": "Updated"}, session
        )

        assert result.first_name == "New"
        assert result.last_name == "Updated"
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_update_user_returns_same_object(self):
        user = _make_user()
        session = AsyncMock()
        session.commit = AsyncMock()
        result = await UserService().update_user(user, {"first_name": "X"}, session)
        assert result is user


# ---------------------------------------------------------------------------
# 8. Dependencies
# ---------------------------------------------------------------------------


class TestTokenBearerTokenValid:
    def test_valid_token_returns_true(self):
        token = create_access_token({"email": "a@b.com"})
        assert AccessTokenBearer().token_valid(token) is True

    def test_invalid_token_returns_false(self):
        assert AccessTokenBearer().token_valid("garbage") is False

    def test_expired_token_returns_false(self):
        token = create_access_token(
            {"email": "a@b.com"}, expiry=timedelta(days=-1)
        )
        assert AccessTokenBearer().token_valid(token) is False


class TestAccessTokenBearerVerify:
    def test_access_token_does_not_raise(self):
        AccessTokenBearer().verify_token_data({"refresh": False})

    def test_refresh_token_raises(self):
        with pytest.raises(AccessTokenRequired):
            AccessTokenBearer().verify_token_data({"refresh": True})


class TestRefreshTokenBearerVerify:
    def test_refresh_token_does_not_raise(self):
        RefreshTokenBearer().verify_token_data({"refresh": True})

    def test_access_token_raises(self):
        with pytest.raises(RefreshTokenRequired):
            RefreshTokenBearer().verify_token_data({"refresh": False})


# ---------------------------------------------------------------------------
# 9. Routes – POST /signup
# ---------------------------------------------------------------------------


class TestSignupRoute:
    @pytest.mark.asyncio
    async def test_signup_success(self, test_app):
        from src.db.main import get_session

        session = _make_session(return_user=None)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/signup",
                json={
                    "first_name": "John",
                    "last_name": "Doe",
                    "phone": "05050505050",
                    "email": "new@test.com",
                    "password": "password123",
                    "role": "buyer",
                },
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 201
        body = resp.json()
        assert "message" in body
        assert "user" in body

    @pytest.mark.asyncio
    async def test_signup_user_already_exists_returns_403(self, test_app, mock_user):
        from src.db.main import get_session

        session = _make_session(return_user=mock_user)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/signup",
                json={
                    "first_name": "John",
                    "last_name": "Doe",
                    "phone": "05050505050",
                    "email": "test@test.com",
                    "password": "password123",
                    "role": "buyer",
                },
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_signup_missing_fields_returns_422(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/signup", json={"email": "x@x.com"}
            )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_signup_invalid_role_returns_422(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/signup",
                json={
                    "first_name": "X",
                    "last_name": "Y",
                    "phone": "050",
                    "email": "x@x.com",
                    "password": "pass1234",
                    "role": "superadmin",
                },
            )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 10. Routes – POST /login
# ---------------------------------------------------------------------------


class TestLoginRoute:
    @pytest.mark.asyncio
    async def test_login_with_email_success(self, test_app, mock_user):
        from src.db.main import get_session

        session = _make_session(return_user=mock_user)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "test@test.com", "password": "password123"},
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 200
        body = resp.json()
        assert body["message"] == "Login successful"
        assert "access_token" in body
        assert "refresh_token" in body
        assert body["user"]["email"] == mock_user.email

    @pytest.mark.asyncio
    async def test_login_with_phone_success(self, test_app, mock_user):
        from src.db.main import get_session

        session = _make_session(return_user=mock_user)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={"phone": "05050505050", "password": "password123"},
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    @pytest.mark.asyncio
    async def test_login_wrong_password_returns_400(self, test_app, mock_user):
        from src.db.main import get_session

        session = _make_session(return_user=mock_user)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "test@test.com", "password": "wrongpassword"},
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_login_user_not_found_returns_400(self, test_app):
        from src.db.main import get_session

        session = _make_session(return_user=None)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@test.com", "password": "password123"},
            )

        test_app.dependency_overrides.clear()
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_login_no_identifier_returns_422(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login", json={"password": "password123"}
            )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_login_both_identifiers_returns_422(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={
                    "email": "a@b.com",
                    "phone": "05050505050",
                    "password": "password123",
                },
            )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_login_response_includes_user_role(self, test_app, mock_user):
        from src.db.main import get_session

        session = _make_session(return_user=mock_user)
        test_app.dependency_overrides[get_session] = _override_session(session)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "test@test.com", "password": "password123"},
            )

        test_app.dependency_overrides.clear()
        assert resp.json()["user"]["role"] == "buyer"


# ---------------------------------------------------------------------------
# 11. Routes – GET /refresh_token
# ---------------------------------------------------------------------------


class TestRefreshTokenRoute:
    @pytest.mark.asyncio
    async def test_valid_refresh_token_returns_new_access_token(self, test_app):
        refresh_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())},
            refresh=True,
            expiry=timedelta(days=2),
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=False),
            ):
                resp = await client.get(
                    "/api/v1/auth/refresh_token",
                    headers={"Authorization": f"Bearer {refresh_token}"},
                )

        assert resp.status_code == 200
        assert "access_token" in resp.json()

    @pytest.mark.asyncio
    async def test_access_token_on_refresh_endpoint_returns_403(self, test_app):
        access_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())}, refresh=False
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=False),
            ):
                resp = await client.get(
                    "/api/v1/auth/refresh_token",
                    headers={"Authorization": f"Bearer {access_token}"},
                )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_no_token_returns_4xx(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.get("/api/v1/auth/refresh_token")
        assert resp.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_blocklisted_token_returns_401(self, test_app):
        refresh_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())},
            refresh=True,
            expiry=timedelta(days=2),
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=True),
            ):
                resp = await client.get(
                    "/api/v1/auth/refresh_token",
                    headers={"Authorization": f"Bearer {refresh_token}"},
                )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_token_string_returns_401(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/api/v1/auth/refresh_token",
                headers={"Authorization": "Bearer not.a.real.token"},
            )
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# 12. Routes – GET /logout
# ---------------------------------------------------------------------------


class TestLogoutRoute:
    @pytest.mark.asyncio
    async def test_logout_success(self, test_app):
        access_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())}, refresh=False
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=False),
            ), patch("src.auth.routes.add_jti_to_blocklist", new=AsyncMock()):
                resp = await client.get(
                    "/api/v1/auth/logout",
                    headers={"Authorization": f"Bearer {access_token}"},
                )

        assert resp.status_code == 200
        assert resp.json()["message"] == "Logged Out Successfully"

    @pytest.mark.asyncio
    async def test_logout_calls_add_jti_to_blocklist(self, test_app):
        access_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())}, refresh=False
        )
        mock_add = AsyncMock()

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=False),
            ), patch("src.auth.routes.add_jti_to_blocklist", new=mock_add):
                await client.get(
                    "/api/v1/auth/logout",
                    headers={"Authorization": f"Bearer {access_token}"},
                )

        mock_add.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_logout_with_refresh_token_returns_401(self, test_app):
        refresh_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())}, refresh=True
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=False),
            ):
                resp = await client.get(
                    "/api/v1/auth/logout",
                    headers={"Authorization": f"Bearer {refresh_token}"},
                )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_logout_with_blocklisted_token_returns_401(self, test_app):
        access_token = create_access_token(
            {"email": "a@b.com", "user_uid": str(uuid.uuid4())}, refresh=False
        )

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            with patch(
                "src.auth.dependencies.token_in_blocklist",
                new=AsyncMock(return_value=True),
            ):
                resp = await client.get(
                    "/api/v1/auth/logout",
                    headers={"Authorization": f"Bearer {access_token}"},
                )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_logout_no_token_returns_4xx(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.get("/api/v1/auth/logout")
        assert resp.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_logout_invalid_token_returns_401(self, test_app):
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/api/v1/auth/logout",
                headers={"Authorization": "Bearer garbage.token.here"},
            )
        assert resp.status_code == 401
