import io
import json

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.config import ProviderConfig, Settings
from app.main import create_app
from tests.test_memory_context import AUTH, FakeLLM, chat


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        api_key="k",
        ollama_url="",
        static_dir=tmp_path,
        providers=[ProviderConfig(name="fake", base_url="http://fake/v1")],
    )
    with TestClient(create_app(settings)) as c:
        yield c


def folder(client, name="Garden"):
    return client.post("/api/folders", headers=AUTH, json={"name": name}).json()


def upload(client, folder_id, name, data, mime="text/plain"):
    return client.post(
        f"/api/folders/{folder_id}/files", headers=AUTH, files={"file": (name, data, mime)}
    )


def system_of(llm):
    return llm.chat_requests[0]["messages"][0]["content"]


def test_files_are_shared_with_chats_in_the_folder_only(client):
    f = folder(client)
    small = upload(client, f["id"], "plan.md", b"# Plan\nTomatoes go in the south bed.")
    assert small.status_code == 201 and small.json()["chars"] > 0
    big = "Row notes. " * 1000
    assert upload(client, f["id"], "notes.txt", big.encode()).status_code == 201
    files = client.get(f"/api/folders/{f['id']}/files", headers=AUTH).json()
    assert [x["name"] for x in files] == ["plan.md", "notes.txt"]

    llm = FakeLLM()
    chat(client, llm, "where do tomatoes go?", folder_id=f["id"])
    system = system_of(llm)
    assert "Tomatoes go in the south bed." in system
    assert "notes.txt" in system and "Row notes. Row notes." not in system
    tools = [t["function"]["name"] for t in llm.chat_requests[0]["tools"]]
    assert "folder_files" in tools

    other = FakeLLM()
    chat(client, other, "where do tomatoes go?")
    assert "south bed" not in system_of(other)
    assert "folder_files" not in json.dumps(other.chat_requests[0].get("tools") or [])

    got = client.get(f"/api/folders/{f['id']}/files/{files[0]['id']}", headers=AUTH)
    assert got.status_code == 200 and b"south bed" in got.content
    assert (
        client.delete(f"/api/folders/{f['id']}/files/{files[0]['id']}", headers=AUTH).status_code
        == 204
    )
    assert len(client.get(f"/api/folders/{f['id']}/files", headers=AUTH).json()) == 1


def test_reading_files_with_the_tool(client):
    from app import folders

    f = folder(client)
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    pdf = upload(client, f["id"], "map.pdf", buf.getvalue(), "application/pdf").json()
    assert pdf["pages"] == 3
    upload(client, f["id"], "long.txt", ("x" * 20000).encode())
    png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
        b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00"
        b"\x00\x00\x00IEND\xaeB`\x82"
    )
    pic = upload(client, f["id"], "bed.png", png, "image/png").json()
    assert pic["image_id"]
    assert client.get(f"/api/images/{pic['image_id']}", headers=AUTH).status_code == 200

    tool = folders.files_tool(client.app, client.app.state.db, f["id"])
    run = client.portal.call
    listing = run(tool.run, {})
    assert "map.pdf (PDF, 3 pages" in listing and "bed.png (image" in listing
    assert "no text to read" in run(tool.run, {"name": "map"})
    part = run(tool.run, {"name": "long.txt"})
    assert "Read on with start=12000" in part
    assert "of 20000.]" in run(tool.run, {"name": "long.txt", "start": 12000})
    image = run(tool.run, {"name": "bed.png"})
    assert image["attachments"] == [{"type": "image", "id": pic["image_id"]}]
    assert "No file called" in run(tool.run, {"name": "nope.doc"})

    bad = upload(client, f["id"], "deck.pptx", b"PK..", "application/octet-stream")
    assert bad.status_code == 415

    assert client.delete(f"/api/folders/{f['id']}", headers=AUTH).status_code == 204
    assert not (client.app.state.settings.data_dir / "folders" / f["id"]).exists()


def test_folder_facts_stay_with_the_folder(client):
    f = folder(client, "Kitchen remodel")
    llm = FakeLLM(
        extraction={
            "add": [
                {"text": "Picked oak cabinets for the remodel", "scope": "folder"},
                {"text": "Prefers short answers", "category": "preferences", "scope": "general"},
            ],
            "update": [],
            "remove": [],
        }
    )
    chat(client, llm, "We picked oak cabinets. Keep it short please.", folder_id=f["id"])
    prompt = llm.extract_requests[0]["messages"][0]["content"]
    assert 'project folder "Kitchen remodel"' in prompt

    mine = client.get(f"/api/folders/{f['id']}/memory", headers=AUTH).json()
    assert [x["text"] for x in mine["facts"]] == ["Picked oak cabinets for the remodel"]

    inside = FakeLLM()
    chat(client, inside, "what cabinets did we pick for the remodel?", folder_id=f["id"])
    assert "oak cabinets for the remodel (this project)" in system_of(inside)

    outside = FakeLLM()
    chat(client, outside, "what cabinets did we pick for the remodel?")
    assert "oak cabinets" not in system_of(outside)

    general = FakeLLM()
    chat(client, general, "please give short answers")
    assert "Prefers short answers" in system_of(general)

    client.delete(f"/api/folders/{f['id']}", headers=AUTH)
    after = FakeLLM()
    chat(client, after, "what cabinets did we pick for the remodel?")
    assert "oak cabinets" in system_of(after)
