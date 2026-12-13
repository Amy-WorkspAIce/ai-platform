"""Resend (rewind) and New chat from here (fork)."""

from tests.test_agent import AUTH, client  # noqa: F401 - the client fixture


def chat(c, n: int) -> str:
    conv = c.post("/api/conversations", headers=AUTH, json={"title": "Plans"}).json()
    for i in range(n):
        c.post(
            f"/api/conversations/{conv['id']}/messages",
            headers=AUTH,
            json={"role": "user", "content": f"q{i}"},
        )
        c.post(f"/api/conversations/{conv['id']}/messages", headers=AUTH,
               json={"role": "assistant", "content": f"a{i}", "meta": {"stats": {"model": "m"}}})  # fmt: skip
    return conv["id"]


def contents(c, conv_id: str) -> list[str]:
    return [
        m["content"]
        for m in c.get(f"/api/conversations/{conv_id}", headers=AUTH).json()["messages"]
    ]


def test_rewind_removes_the_message_and_what_came_after(client):  # noqa: F811
    cid = chat(client, 3)
    r = client.post(f"/api/conversations/{cid}/rewind", headers=AUTH, json={"user_index": 2})
    assert r.json() == {"message": "q2"}
    assert contents(client, cid) == ["q0", "a0", "q1", "a1"]
    # a message that got no reply (e.g. the model errored) can be rewound too
    client.post(
        f"/api/conversations/{cid}/messages", headers=AUTH, json={"role": "user", "content": "q2"}
    )
    assert (
        client.post(
            f"/api/conversations/{cid}/rewind", headers=AUTH, json={"user_index": 2}
        ).status_code
        == 200
    )
    assert contents(client, cid) == ["q0", "a0", "q1", "a1"]
    assert (
        client.post(
            f"/api/conversations/{cid}/rewind", headers=AUTH, json={"user_index": 9}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/conversations/nope/rewind", headers=AUTH, json={"user_index": 0}
        ).status_code
        == 404
    )


def test_rewind_drops_a_summary_that_covered_removed_messages(client):  # noqa: F811
    cid = chat(client, 2)
    db = client.app.state.db
    last = db.get_conversation(cid)["messages"][-1]["id"]
    db.update_conversation(cid, summary="notes", summary_upto=last)
    client.post(f"/api/conversations/{cid}/rewind", headers=AUTH, json={"user_index": 1})
    conv = db.get_conversation(cid)
    assert conv["summary"] is None and conv["summary_upto"] is None


def test_fork_copies_up_to_the_end_of_that_turn(client):  # noqa: F811
    cid = chat(client, 3)
    db = client.app.state.db
    first_reply = db.get_conversation(cid)["messages"][1]["id"]
    db.update_conversation(cid, summary="early notes", summary_upto=first_reply)
    r = client.post(f"/api/conversations/{cid}/fork", headers=AUTH, json={"user_index": 1})
    assert r.status_code == 201
    new = r.json()
    assert new["id"] != cid and new["title"] == "Plans (copy)"
    assert [m["content"] for m in new["messages"]] == ["q0", "a0", "q1", "a1"]
    assert new["messages"][1]["meta"] == {"stats": {"model": "m"}}
    assert new["summary"] == "early notes" and new["summary_upto"] == new["messages"][1]["id"]
    assert contents(client, cid) == [
        "q0",
        "a0",
        "q1",
        "a1",
        "q2",
        "a2",
    ]  # the original is untouched
