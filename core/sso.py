"""SSO OAuth authentication (Google + GitHub)."""
from __future__ import annotations

import json
import logging
import os
import secrets
import urllib.parse
from typing import Any, Optional
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GITHUB_CLIENT_ID = os.getenv("GITHUB_CLIENT_ID", "")
GITHUB_CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET", "")
OAUTH_REDIRECT_URI = os.getenv("OAUTH_REDIRECT_URI", "http://localhost:8000/api/auth/oauth/callback")


def _fetch_json(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None) -> dict[str, Any]:
    req = Request(url, data=data, headers=headers or {})
    with urlopen(req) as resp:
        return json.loads(resp.read().decode())


class OAuthProvider:
    """Base OAuth provider."""

    def __init__(self, name: str, authorize_url: str, token_url: str, user_url: str, client_id: str, client_secret: str) -> None:
        self.name = name
        self.authorize_url = authorize_url
        self.token_url = token_url
        self.user_url = user_url
        self.client_id = client_id
        self.client_secret = client_secret

    def get_authorize_url(self, state: str) -> str:
        params = urllib.parse.urlencode({
            "client_id": self.client_id,
            "redirect_uri": OAUTH_REDIRECT_URI,
            "response_type": "code",
            "scope": self.scope,
            "state": state,
        })
        return f"{self.authorize_url}?{params}"

    def exchange_code(self, code: str) -> Optional[str]:
        try:
            data = urllib.parse.urlencode({
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "redirect_uri": OAUTH_REDIRECT_URI,
                "grant_type": "authorization_code",
            }).encode()
            result = _fetch_json(self.token_url, data=data, headers={"Accept": "application/json"})
            return result.get("access_token")
        except Exception as e:
            logger.error("OAuth token exchange failed: %s", e)
            return None

    def get_user_info(self, access_token: str) -> Optional[dict[str, Any]]:
        try:
            return _fetch_json(self.user_url, headers={"Authorization": f"Bearer {access_token}"})
        except Exception as e:
            logger.error("OAuth user info failed: %s", e)
            return None


class GoogleOAuthProvider(OAuthProvider):
    scope = "openid email profile"

    def __init__(self) -> None:
        super().__init__(
            name="google",
            authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
            token_url="https://oauth2.googleapis.com/token",
            user_url="https://www.googleapis.com/oauth2/v3/userinfo",
            client_id=GOOGLE_CLIENT_ID,
            client_secret=GOOGLE_CLIENT_SECRET,
        )

    def get_user_info(self, access_token: str) -> Optional[dict[str, Any]]:
        data = super().get_user_info(access_token)
        if data:
            return {
                "provider": "google",
                "id": data.get("sub", ""),
                "email": data.get("email", ""),
                "name": data.get("name", ""),
                "avatar": data.get("picture", ""),
            }
        return None


class GitHubOAuthProvider(OAuthProvider):
    scope = "read:user user:email"

    def __init__(self) -> None:
        super().__init__(
            name="github",
            authorize_url="https://github.com/login/oauth/authorize",
            token_url="https://github.com/login/oauth/access_token",
            user_url="https://api.github.com/user",
            client_id=GITHUB_CLIENT_ID,
            client_secret=GITHUB_CLIENT_SECRET,
        )

    def get_user_info(self, access_token: str) -> Optional[dict[str, Any]]:
        data = super().get_user_info(access_token)
        if data:
            email = data.get("email", "")
            if not email:
                try:
                    emails = _fetch_json("https://api.github.com/user/emails", headers={"Authorization": f"Bearer {access_token}"})
                    for e in emails:
                        if e.get("primary"):
                            email = e.get("email", "")
                            break
                except Exception:
                    pass
            return {
                "provider": "github",
                "id": str(data.get("id", "")),
                "email": email,
                "name": data.get("name") or data.get("login", ""),
                "avatar": data.get("avatar_url", ""),
            }
        return None


class SSOManager:
    """Manages SSO authentication flows."""

    def __init__(self) -> None:
        self.providers: dict[str, OAuthProvider] = {}
        self._states: dict[str, str] = {}

        if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
            self.providers["google"] = GoogleOAuthProvider()
            logger.info("Google OAuth configured")
        if GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET:
            self.providers["github"] = GitHubOAuthProvider()
            logger.info("GitHub OAuth configured")

    def is_enabled(self) -> bool:
        return len(self.providers) > 0

    def get_providers(self) -> list[str]:
        return list(self.providers.keys())

    def get_authorize_url(self, provider: str) -> Optional[tuple[str, str]]:
        p = self.providers.get(provider)
        if p is None:
            return None
        state = secrets.token_urlsafe(32)
        self._states[state] = provider
        return state, p.get_authorize_url(state)

    def handle_callback(self, state: str, code: str) -> Optional[dict[str, Any]]:
        provider_name = self._states.pop(state, None)
        if provider_name is None:
            logger.warning("Invalid OAuth state")
            return None
        p = self.providers.get(provider_name)
        if p is None:
            return None
        token = p.exchange_code(code)
        if token is None:
            return None
        return p.get_user_info(token)


sso_manager = SSOManager()
