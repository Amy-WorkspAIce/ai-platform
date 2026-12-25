"""Role changes and password resets on the hub reach sessions already open (AMY-199)."""

import time
import uuid

from amy_common.identity import sign_token

from tests.test_accounts import SECRET, client, sign_in  # noqa: F401


def changed(**claims) -> dict:
    body = {"kind": "account-changed", "name": "sam", "aud": "ai-platform", "jti": uuid.uuid4().hex,
            "exp": time.time() + 60, **claims}  # fmt: skip
    return {"token": sign_token(SECRET, body)}


def test_role_changes_and_resets_reach_open_sessions(client):  # noqa: F811
    session = sign_in(client, "sam", "admin")["Authorization"].removeprefix("Bearer ")
    people = client.app.state.people
    assert people.actor(session).admin
    assert (
        client.post("/api/auth/hub/account-changed", json=changed(role="member")).status_code == 200
    )
    assert not people.actor(session).admin
    reset = changed(role="member", sign_out=True)
    assert client.post("/api/auth/hub/account-changed", json=reset).status_code == 200
    assert people.actor(session) is None
