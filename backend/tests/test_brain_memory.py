"""With Brain installed, Amy's memory lives there (AMY-146)."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ProviderConfig, Settings
from app.main import create_app
from tests.test_memory_context import AUTH, sse


class FakeBrain:
    def __init__(self):
        self.entries = [
            {
                "id": "e1",
                "title": "Website relaunch",
                "kind": "project",
                "details": "Due in March",
                "whose": "yours",
                "background": False,
                "updated_at": 100.0,
            },
            {
                "id": "e2",
                "title": "Deploy bot",
                "kind": "thing",
                "details": "Ops runner",
                "whose": "shared",
                "background": True,
                "updated_at": 90.0,
            },
        ]
        self.learned: list[dict] = []
        self.imported: list[dict] = []
        self.recalls: list[str] = []
        self.question: dict | None = None

    def handle(self, body: dict, path: str) -> httpx.Response:
        if path == "/api/recall":
            self.recalls.append(body["query"])
            words = body["query"].lower()
            hits = [e for e in self.entries if not words or e["title"].split()[0].lower() in words]
            return httpx.Response(
                200,
                json={"entries": hits, "total": 12, "kinds": {"project": 4, "person": 8},
                      "question": self.question},
            )  # fmt: skip
        if path == "/api/learn":
            self.learned.append(body)
            changes = [
                {"action": "remembered", "text": f"{a['title']}: {a['details']}", "id": "n1"}
                for a in body.get("add", [])
            ]
            changes += [
                {"action": "removed", "text": "Old", "id": f} for f in body.get("forget", [])
            ]
            changes += [
                {"action": "updated", "text": u["details"], "id": u["id"]}
                for u in body.get("update", [])
            ]
            changes += [
                {"action": "answered", "text": "Which city?", "id": a["id"]}
                for a in body.get("answered", [])
            ]
            return httpx.Response(200, json={"changes": changes})
        if path == "/api/import/memories":
            self.imported.extend(body["memories"])
            return httpx.Response(200, json={"imported": len(body["memories"])})
        return httpx.Response(404)


class World:
    def __init__(self, extraction: dict):
        self.brain = FakeBrain()
        self.extraction = extraction
        self.chat_requests: list[dict] = []
        self.learn_prompts: list[str] = []
        self.learn_inputs: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.host == "brain":
            assert request.headers["authorization"] == "Bearer bk"
            return self.brain.handle(body, request.url.path)
        if not body.get("stream"):
            system = body["messages"][0]["content"]
            assert system.startswith("You keep this person's Brain"), system[:60]
            self.learn_prompts.append(system)
            self.learn_inputs.append(body["messages"][1]["content"])
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(self.extraction)}}]}
            )
        self.chat_requests.append(body)
        return httpx.Response(
            200, content=sse("Sure!"), headers={"content-type": "text/event-stream"}
        )


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        api_key="k",
        ollama_url="",
        static_dir=tmp_path,
        providers=[ProviderConfig(name="fake", base_url="http://fake/v1")],
        brain_url="http://brain:8550",
        brain_key="bk",
    )
    with TestClient(create_app(settings)) as c:
        yield c


def chat(client, world, message, conversation_id=None):
    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(world))
    body = {"model": "fake/m", "message": message, "conversation_id": conversation_id}
    with client.stream("POST", "/api/agent/chat", headers=AUTH, json=body) as resp:
        return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_chat_recalls_from_brain_and_learns_into_it(client):
    client.app.state.db.add_memory("Prefers concise answers", "preferences")
    world = World(
        {
            "add": [{"title": "Maya", "kind": "person", "details": "Daughter"}],
            "update": [{"id": "e1", "details": "Moved to April"}, {"id": "nope", "details": "x"}],
            "forget": ["e2"],
            "links": [],
        }
    )
    events = chat(client, world, "The website relaunch moved to April. My daughter Maya says hi")

    system = world.chat_requests[0]["messages"][0]["content"]
    assert "You have a Brain" in system and "12 entries" in system
    assert "- Website relaunch (project): Due in March" in system
    assert world.brain.imported == [{"text": "Prefers concise answers", "category": "preferences"}]

    learned = world.brain.learned[0]
    assert learned["add"] == [{"title": "Maya", "kind": "person", "details": "Daughter"}]
    assert learned["update"] == [{"id": "e1", "details": "Moved to April"}]
    assert learned["forget"] == []
    assert learned["source"]["label"].startswith("Chat: ")
    notes = [(e["action"], e["text"]) for e in events if e["type"] == "memory"]
    assert ("remembered", "Maya: Daughter") in notes and ("updated", "Moved to April") in notes

    conv = next(e for e in events if e.get("conversation_id"))["conversation_id"]
    log = client.get(f"/api/conversations/{conv}/details", headers=AUTH).json()["memories"]
    recalled = [m for m in log if m["action"] == "recalled"]
    assert recalled and recalled[0]["text"] == "Website relaunch" and recalled[0]["exists"]

    chat(client, world, "Thanks", conversation_id=conv)
    assert len(world.brain.imported) == 1


def test_brain_question_is_offered_once_and_its_answer_learned(client):
    world = World({"add": [], "update": [], "forget": [], "links": []})
    world.brain.question = {"id": "q1", "text": "Which city is the website relaunch for?",
                            "topic": "website"}  # fmt: skip
    events = chat(client, world, "How is the website relaunch going?")
    system = world.chat_requests[0]["messages"][0]["content"]
    assert "Which city is the website relaunch for?" in system and "at most" not in system
    assert "question id q1" in world.learn_prompts[0]
    assert not world.brain.learned
    conv = next(e for e in events if e.get("conversation_id"))["conversation_id"]

    world.extraction = {"add": [], "update": [], "forget": [], "links": [],
                        "answered": [{"id": "q1", "answer": "Lisbon"}, {"id": "q9", "answer": "x"}]}  # fmt: skip
    events = chat(client, world, "It's for Lisbon, by the way. Website relaunch.", conv)
    assert "Which city" not in world.chat_requests[1]["messages"][0]["content"]
    assert world.brain.learned[-1]["answered"] == [{"id": "q1", "answer": "Lisbon"}]
    assert ("answered", "Which city?") in [(e["action"], e["text"]) for e in events
                                           if e["type"] == "memory"]  # fmt: skip

    chat(client, world, "Website relaunch: anything else?", conv)
    assert "question id q1" not in world.learn_prompts[-1]
    assert "Which city" not in world.chat_requests[2]["messages"][0]["content"]


def test_background_knowledge_is_marked(client):
    world = World({"add": [], "update": [], "forget": [], "links": []})
    chat(client, world, "How does the deploy bot work?")
    system = world.chat_requests[0]["messages"][0]["content"]
    assert "- Deploy bot (thing, shared): Ops runner (background)" in system
    assert "don't quote or list them" in system


def test_memory_page_reads_and_writes_brain(client):
    world = World({})
    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(world))
    page = client.get("/api/memory", headers=AUTH).json()
    assert page["brain"]["total"] == 12 and page["brain"]["moved"]["moved"] == 0
    assert [f["id"] for f in page["facts"]] == ["brain:e1"]
    assert page["facts"][0]["text"] == "Website relaunch: Due in March"

    added = client.post(
        "/api/memory", headers=AUTH, json={"text": "Prefers metric units", "category": "preference"}
    )
    assert added.status_code == 201 and added.json()["id"] == "brain:n1"
    assert world.brain.learned[-1]["add"] == [
        {"title": "Prefers metric units", "kind": "preference", "details": ""}
    ]
    assert client.delete("/api/memory/brain:e1", headers=AUTH).status_code == 204
    assert world.brain.learned[-1]["forget"] == ["e1"]
    assert client.delete("/api/memory?confirm=true", headers=AUTH).status_code == 400


def test_without_brain_memory_works_as_before(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        api_key="k",
        ollama_url="",
        static_dir=tmp_path,
        providers=[ProviderConfig(name="fake", base_url="http://fake/v1")],
    )
    with TestClient(create_app(settings)) as c:
        assert not c.app.state.brain_memory.on
        assert "brain" not in c.get("/api/memory", headers=AUTH).json()


JUNK = {
    "add": [
        {"title": "Intel Arc Pro B70 (fact):", "kind": "fact",
         "details": "User found Intel Arc Pro B70 cards (~$1,299) with 32GB VRAM. Assistant "
                    "compared them favorably to RTX 4090 for local inference."},
        {"title": "Intel Arc Pro line (fact):", "kind": "topic",
         "details": "User asked about Arc Pro cards; they exist as a pro alternative."},
        {"title": "User explicitly requested adding previously shared facts to memory",
         "kind": "fact", "details": ""},
        {"title": "Me", "kind": "person", "details": "The user"},
        {"title": "Lauren", "kind": "person", "details": "Their sister."},
        {"title": "Runs an AI assistant named Amy on their server (fact): extra", "kind": "fact",
         "details": ""},
    ],
    "update": [], "forget": [],
    "links": [{"from": "Lauren", "to": "me", "type": "family_of"},
              {"from": "me", "to": "Me", "type": "related"}],
    "questions": [{"text": "How old is Lauren?", "about": "Lauren", "topic": "family",
                   "why": "To remember her"},
                  {"text": "A second one", "topic": "x", "why": ""}],
}  # fmt: skip


def test_learning_sees_only_the_person_and_drops_what_the_assistant_said(client):
    world = World(JUNK)
    chat(client, world, "My sister Lauren is visiting. Which Arc Pro card is best?")
    prompt = world.learn_prompts[0]
    assert '"me"' in prompt and "family_of" in prompt and "questions" in prompt
    learned = world.brain.learned[-1]
    assert [a["title"] for a in learned["add"]] == [
        "Lauren",
        "Runs an AI assistant named Amy on their server",
    ]
    assert learned["links"] == [{"from": "Lauren", "to": "me", "type": "family_of"}]
    assert learned["questions"] == [
        {
            "text": "How old is Lauren?",
            "about": "Lauren",
            "topic": "family",
            "why": "To remember her",
        }
    ]


def test_the_learning_model_never_sees_the_reply(client):
    world = World({"add": [], "update": [], "forget": [], "links": []})
    events = chat(client, world, "I live in Redmond.")
    conv = next(e for e in events if e.get("conversation_id"))["conversation_id"]
    chat(client, world, "My cats are Fen and Scry.", conv)
    last = world.learn_inputs[-1]
    assert "Fen and Scry" in last and "Redmond" in last
    assert "Sure!" not in last and "Assistant" not in last


def test_tidy_titles_and_screen():
    from app.brain_memory import screen, tidy_title

    assert tidy_title("Intel Arc Pro B65 (fact):") == "Intel Arc Pro B65"
    assert tidy_title("AMD vs NVIDIA (fact): AMD lacks an Arc Pro line") == "AMD vs NVIDIA"
    assert tidy_title("Developing Amy-WorkspAIce") == "Developing Amy-WorkspAIce"
    kept = screen({"add": [{"title": "Quadro RTX 6000", "details": "User asked about Quadro "
                            "cards. Assistant explained it is slower."},
                           {"title": "Has two cats named Fen and Scry", "details": ""}],
                   "update": [{"id": "e1", "details": "The assistant recommended a 4090."}],
                   "links": [], "forget": [], "answered": [], "questions": []})  # fmt: skip
    assert [a["title"] for a in kept["add"]] == ["Has two cats named Fen and Scry"]
    assert kept["update"] == []


def test_a_project_folder_is_its_project_in_brain(client):
    f = client.post("/api/folders", headers=AUTH, json={"name": "Website relaunch"}).json()
    world = World({"add": [], "update": [], "forget": [], "links": []})
    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(world))
    body = {"model": "fake/m", "message": "What's the launch date?", "folder_id": f["id"]}
    with client.stream("POST", "/api/agent/chat", headers=AUTH, json=body) as resp:
        list(resp.iter_lines())
    assert world.brain.recalls[0] == "Website relaunch: What's the launch date?"
    assert 'project folder "Website relaunch"' in world.learn_prompts[0]
    assert "part_of" in world.learn_prompts[0]
    mine = client.get(f"/api/folders/{f['id']}/memory", headers=AUTH).json()
    assert mine["brain"] is True and world.brain.recalls[-1] == "Website relaunch"
