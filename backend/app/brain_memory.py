"""Long-term memory in Brain (AMY-146).

When Brain is installed (``AMY_BRAIN_URL`` and ``AMY_BRAIN_KEY``, set by the hub), it is Amy's
only long-term memory, in place of the ``memories`` table:

- **Recall**: before each reply, Brain is asked what relates to the message (``POST
  /api/recall``) and the answer goes into the system prompt, so Amy knows it without a tool
  call. ``recall_memory`` searches Brain too.
- **Learning**: after each reply, the chat model reads the exchange next to what Brain already
  holds and returns what to add, update, link or forget, which Brain applies (``POST
  /api/learn``).
- **Moving**: the first time someone uses memory with Brain installed, their old facts are copied
  into their brain once (``POST /api/import/memories``); the table stays as a backup.

Every call is made as the person Amy is helping (a hub access token), so it reaches their own
brain and only what they may see; the app's key, with no person, reaches the owner's brain.
"""

import json
import logging
import re

import httpx

from app.providers import Provider
from app.tools import Tool

log = logging.getLogger(__name__)

RECALL_LIMIT = 8
KNOWN_LIMIT = 30
KINDS = ("person", "project", "organization", "place", "event", "fact", "preference",
         "decision", "howto", "topic", "thing")  # fmt: skip

INDEX_PROMPT = """You have a Brain: what you know about this person, their work and the people \
and projects around them ({count} entries: {kinds}). What relates to this message is listed \
below; look up more with recall_memory when knowing more would change your answer. Don't \
recite it unprompted: a greeting gets a normal greeting."""

RECALL_HEADER = """From your Brain, about this message (use it only where it helps; if the \
person corrects something, go with the correction):"""

BACKGROUND_NOTE = """Entries marked (background) are shared knowledge for you to work with: \
use them, but don't quote or list them to the person."""

LEARN_PROMPT = """You keep this person's Brain: a private record of what matters about them and \
their life and work, so future conversations can be more helpful. You see only what the person \
wrote in this chat; decide what to change.

Worth keeping: who the person is, where they live (city and region only), their preferences \
(style, tools, formats, units), their work, projects, the people and pets in their life and \
how they relate, their setup, goals, decisions, and anything they ask you to remember.
Not worth keeping: one-off tasks or questions, things only true right now, facts about the \
world (products, prices, specs, how things work), summaries of the conversation, notes about \
the chat itself ("asked to remember", "can't use a terminal"), and anything sensitive \
(passwords, keys, tokens, account or card numbers, street addresses, health or financial \
details) unless the person explicitly asks. A question about code, an error, a product or a \
task says nothing about them by itself: return empty lists for it.

The person is the entry "me": it already exists, never add it. A fact about the person is \
kind preference or fact and is linked to "me" (e.g. "Prefers metric units" related me). \
Each person or pet they mention is its own person entry, titled by name, linked to "me" \
(e.g. {{"from": "Lauren", "to": "me", "type": "family_of"}}, {{"from": "Fen", "to": "me", \
"type": "pet_of"}}). Projects they work on link with works_on from "me".

Entries have a short title (a name like "Maya" or "Website relaunch", or a few words like \
"Prefers concise answers"; never a sentence, never ending in "(fact):"), a kind ({kinds}) and \
one or two sentences of details written about the person, not about the assistant. Link \
types: works_on, works_at, manages, member_of, leads, part_of, family_of, married_to, \
friend_of, pet_of, lives_in, related.
If something already in the Brain changed, update its details instead of adding a duplicate. \
If the person asks to forget something or says it's wrong, forget it.
If what they wrote leaves an obvious gap in their own world that only they can fill (a person \
named with no relation, a project of theirs with no goal), add at most one short, friendly \
question, naming the entry it is about ("me" for them). Never ask about how something works, \
general knowledge or a team's open decisions; usually there is no question.

Already in their Brain (id: title (kind): details):
{known}

Reply with only JSON in this shape (empty lists when nothing changes):
{{"add": [{{"title": "...", "kind": "...", "details": "..."}}],
  "update": [{{"id": "...", "details": "..."}}],
  "links": [{{"from": "<title or me>", "to": "<title or me>", "type": "..."}}],
  "forget": ["id", ...],
  "questions": [{{"text": "...", "about": "<title or me>", "topic": "one or two words", \
"why": "..."}}]}}"""


FOLDER_LEARN = """

This chat is in the person's project folder "{name}": one of their projects. Its entry is \
titled "{name}" (kind project, linked works_on from "me"; add it if it isn't there yet). What \
is only about this project (its goals, decisions, setup, the people working on it) links \
part_of to "{name}". What is about the person whatever the project stays linked to "me"."""


def in_folder(query: str, folder: dict | None) -> str:
    """Recall in a folder starts from its project, so the project's entries come first."""
    return f"{folder['name']}: {query}" if folder else query


QUESTION_PROMPT = """Your Brain has a question for this person: "{text}" If it fits naturally \
at the end of your answer, you may ask it, once, in your own words. If it doesn't fit, don't \
ask; never ask it instead of helping."""

ANSWER_PROMPT = """

Earlier in this chat you may have asked the person: "{text}" (question id {id}). If the person \
answered it, add {{"answered": [{{"id": "{id}", "answer": "<their answer, in a sentence>"}}]}} \
to the JSON; otherwise leave "answered" out."""


class BrainMemory:
    def __init__(self, url: str | None, key: str | None, http, accounts=None):
        self.url = (url or "").rstrip("/")
        self.key = key or ""
        self.http = http
        self.accounts = accounts

    @property
    def on(self) -> bool:
        return bool(self.url and self.key)

    async def _post(self, path: str, body: dict, timeout: float = 15) -> dict:
        token = await self.accounts.token_for("brain") if self.accounts else None
        resp = await self.http().post(
            f"{self.url}{path}",
            json=body,
            headers={"Authorization": f"Bearer {token or self.key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def recall(self, query: str, limit: int = RECALL_LIMIT) -> dict | None:
        """{entries, total, kinds} for a message, or None if Brain can't be reached."""
        try:
            return await self._post("/api/recall", {"query": query[:8000], "limit": limit})
        except (httpx.HTTPError, ValueError, PermissionError) as exc:
            log.info("Brain recall failed: %s", exc)
            return None

    async def learn(self, found: dict, source: dict) -> list[dict]:
        try:
            body = await self._post("/api/learn", {**found, "source": source}, timeout=30)
        except (httpx.HTTPError, ValueError, PermissionError) as exc:
            log.warning("Brain didn't take what Amy learned: %s", exc)
            return [{"action": "failed", "text": f"Brain couldn't be reached ({exc})"}]
        return [c | {"id": f"brain:{c['id']}"} for c in body.get("changes") or [] if c.get("id")]

    async def move_memories(self, db) -> int | None:
        """Copy this person's old Memory facts into their brain, once. The number moved, or
        None if it already happened (or Brain can't be reached; it's tried again next time)."""
        if db.memory_moved() is not None:
            return None
        facts = db.list_memories()
        if not facts:
            db.mark_memory_moved(0)
            return 0
        body = {"memories": [{"text": f["text"], "category": f["category"]} for f in facts]}
        try:
            moved = (await self._post("/api/import/memories", body, timeout=60))["imported"]
        except (httpx.HTTPError, ValueError, KeyError, PermissionError) as exc:
            log.warning("Couldn't move memories into Brain yet: %s", exc)
            return None
        db.mark_memory_moved(int(moved))
        log.info("Moved %d memories into Brain", moved)
        return int(moved)

    def prompt(self, found: dict | None) -> str | None:
        if not found or not found.get("total"):
            return None
        kinds = ", ".join(f"{k} {n}" for k, n in (found.get("kinds") or {}).items())
        parts = [INDEX_PROMPT.format(count=found["total"], kinds=kinds or "various")]
        entries = found.get("entries") or []
        if entries:
            parts.append(RECALL_HEADER + "\n" + "\n".join(line(e) for e in entries))
            if any(e.get("background") for e in entries):
                parts.append(BACKGROUND_NOTE)
        return "\n\n".join(parts)

    def question_prompt(self, question: dict) -> str:
        return QUESTION_PROMPT.format(text=str(question.get("text") or "")[:300])

    def recall_tool(self, on_recall, folder: dict | None = None) -> Tool:
        async def run(args: dict) -> str:
            found = await self.recall(in_folder(str(args.get("query") or ""), folder), limit=15)
            if found is None:
                return "Brain can't be reached right now."
            entries = found.get("entries") or []
            on_recall(entries)
            if not entries:
                return "Nothing in the Brain about that."
            text = "\n".join(line(e) for e in entries)
            if any(e.get("background") for e in entries):
                text += "\n\n" + BACKGROUND_NOTE
            return text

        return Tool(
            "recall_memory",
            "Look up what you know about this person and their work in their Brain: people, "
            "projects, preferences, setup, decisions, anything they asked you to remember. "
            "Describe what you want to know (e.g. 'Sam's projects', 'their GPU').",
            {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up"}},
            },
            run,
            summary_arg="query",
        )

    async def extract(
        self,
        client: httpx.AsyncClient,
        *,
        provider: Provider,
        model: str,
        user_message: str,
        assistant_reply: str,
        conversation: dict,
        earlier: list[str] | None = None,
        question: dict | None = None,
        folder: dict | None = None,
    ) -> list[dict]:
        """Learn from one exchange into Brain. Returns the changes for the chat to show.
        ``question`` is a Brain question offered in this chat, which the person may answer.
        In a project ``folder``, what's only about the project is linked to its entry."""
        known_found = await self.recall(in_folder(user_message, folder), limit=KNOWN_LIMIT)
        known = [e for e in (known_found or {}).get("entries") or [] if e.get("whose") == "yours"]
        known_text = (
            "\n".join(f"{e['id']}: {e['title']} ({e['kind']}): {e['details'][:200]}" for e in known)
            or "(nothing related yet)"
        )
        exchange = f"Person: {user_message[:4000]}"
        if earlier:
            before = "\n\n".join(f"Person: {m[:1500]}" for m in earlier)
            exchange = f"Earlier in this chat:\n{before}\n\nLatest message:\n{exchange}"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": LEARN_PROMPT.format(known=known_text, kinds=", ".join(KINDS))
                    + (FOLDER_LEARN.format(name=folder["name"]) if folder else "")
                    + (
                        ANSWER_PROMPT.format(id=question["id"], text=question["text"][:300])
                        if question
                        else ""
                    ),
                },
                {"role": "user", "content": exchange},
            ],
            "stream": False,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        try:
            content = await provider.quick_reply(client, payload)
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            reason = str(exc) or type(exc).__name__
            log.warning("Brain learning failed with %s: %s", model, reason)
            return [{"action": "failed", "text": f"{model} couldn't do it ({reason})"}]
        data = json_object(content)
        if data is None:
            log.warning("Brain learning: %s didn't reply with JSON: %.300s", model, content)
            return [{"action": "failed", "text": f"{model} didn't give a usable answer"}]
        known_ids = {e["id"] for e in known}
        found = {
            "add": [x for x in data.get("add") or [] if isinstance(x, dict) and x.get("title")][
                :20
            ],
            "update": [
                x
                for x in data.get("update") or []
                if isinstance(x, dict) and x.get("id") in known_ids
            ][:20],
            "links": [x for x in data.get("links") or [] if isinstance(x, dict)][:20],
            "forget": [x for x in data.get("forget") or [] if x in known_ids][:20],
            "answered": [
                x
                for x in data.get("answered") or []
                if question
                and isinstance(x, dict)
                and x.get("id") == question["id"]
                and str(x.get("answer") or "").strip()
            ][:1],
            "questions": [
                x for x in data.get("questions") or [] if isinstance(x, dict) and x.get("text")
            ][:1],
        }
        found = screen(found)
        if not any(found.values()):
            return []
        source = {
            "app": "ai-platform",
            "id": conversation.get("id"),
            "label": f"Chat: {conversation.get('title') or 'Untitled'}"[:200],
        }
        return await self.learn(clean(found), source)


def line(e: dict) -> str:
    details = f": {e['details']}" if e.get("details") else ""
    whose = "" if e.get("whose") in (None, "yours") else f", {e['whose']}"
    background = " (background)" if e.get("background") else ""
    return f"- {e['title']} ({e['kind']}{whose}){details}{background}"


ABOUT_ASSISTANT = re.compile(
    r"\b(the )?(assistant|ai) (compared|explained|said|suggested|recommended|noted|told|"
    r"answered|replied|mentioned|thinks|found|helped)\b"
    r"|\buser asked (about|for|if|whether|how|what)\b"
    r"|\b(add|adding|save|saving|store|storing|remember|remembering)\b[^.]{0,40}"
    r"\b(to|in|into) (memory|the brain|brain)\b"
    r"|\bpreviously shared\b",
    re.I,
)
KIND_SUFFIX = re.compile(r"\s*\(\s*(" + "|".join(KINDS) + r")\s*\)\s*:?.*$", re.I | re.S)


def tidy_title(title: str) -> str:
    """A title the model wrote, without a "(fact):" style tail and anything after it."""
    return KIND_SUFFIX.sub("", " ".join(str(title).split())).rstrip(" :")


def screen(found: dict) -> dict:
    """The safety net behind the prompt: drop what is about the assistant or the chat, and
    tidy titles, whatever the model did."""
    add = []
    for x in found["add"]:
        title = tidy_title(x.get("title") or "")
        bad = ABOUT_ASSISTANT.search(f"{title} {x.get('details') or ''}")
        if title and title.lower() != "me" and not bad:
            add.append(x | {"title": title})
    links = []
    for x in found["links"]:
        ends = [tidy_title(x.get(k) or "") for k in ("from", "to")]
        if all(ends) and ends[0].lower() != ends[1].lower():
            links.append(x | {"from": ends[0], "to": ends[1]})
    return found | {
        "add": add,
        "update": [
            x for x in found["update"] if not ABOUT_ASSISTANT.search(str(x.get("details") or ""))
        ],
        "links": links,
        "questions": [
            x
            for x in found.get("questions") or []
            if not ABOUT_ASSISTANT.search(str(x.get("text") or ""))
        ],
    }


def clean(found: dict) -> dict:
    """Trim what the model wrote to the sizes Brain accepts."""
    return {
        "add": [
            {"title": str(x["title"])[:200], "kind": str(x.get("kind") or "fact")[:30],
             "details": str(x.get("details") or "")[:2000]}
            for x in found["add"]
        ],
        "update": [{"id": str(x["id"]), "details": str(x.get("details") or "")[:2000]}
                   for x in found["update"] if x.get("details")],
        "links": [{"from": str(x.get("from") or "")[:200], "to": str(x.get("to") or "")[:200],
                   "type": str(x.get("type") or "related")[:30]}
                  for x in found["links"] if x.get("from") and x.get("to")],
        "forget": [str(x) for x in found["forget"]],
        **({"questions": [{"text": str(x["text"]).strip()[:500],
                           "about": str(x.get("about") or "")[:200],
                           "topic": str(x.get("topic") or "")[:60],
                           "why": str(x.get("why") or "")[:300]}
                          for x in found["questions"]]} if found.get("questions") else {}),
        **({"answered": [{"id": str(x["id"]), "answer": str(x["answer"]).strip()[:2000]}
                         for x in found["answered"]]} if found.get("answered") else {}),
    }  # fmt: skip


def json_object(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
