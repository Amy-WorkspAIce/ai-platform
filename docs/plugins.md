# Writing a plugin

You can add to the AI Platform without forking it. There are three ways in, from most to least
common:

| You want Amy to… | Use | Who sets it up |
|---|---|---|
| **do** something in your service when asked ("file a ticket") | an MCP connector | admin, Settings → Connected apps |
| **hear** about what happens (log replies, mirror media) | an event hook | admin, Settings → Plugin hooks |
| **know** something before she answers (wiki, CRM lookup) | a context hook | admin, Settings → Plugin hooks |

## 1. Tools: MCP connectors

Anything that serves [MCP](https://modelcontextprotocol.io) over HTTP can be added by URL in
Settings → Connected apps. Its tools show up in chat; tools that change things ask the person
first. See [connectors.md](connectors.md).

## 2. Event hooks

Pick the events and a URL. For each event the AI Platform sends a `POST` with a JSON body:

```json
{
  "id": "4f1c…",
  "type": "chat.replied",
  "at": 1766050000.5,
  "person": "alex",
  "data": { "conversation_id": "…", "message": "…", "reply": "…", "model": "…", "persona": null }
}
```

| Event | `data` |
|---|---|
| `chat.replied` | `conversation_id`, `message`, `reply`, `model`, `persona` (its name, or null for Amy) |
| `memory.changed` | `conversation_id`, `changes` (each with `action`, `text`, `id`) |
| `media.created` | `kind` (`image`, `video`, `audio`), `ids`, `model`, `prompt` |
| `ping` | sent by the Test button |

Answer with any 2xx status. Anything else, or no answer in 10 seconds, is tried again after 5
and 30 seconds; after that the hook shows the error in Settings. Deliveries run in the
background and never slow a chat down.

## 3. Context hooks

Before each reply the AI Platform sends a `POST` like the one above with `"type": "context"` and

```json
"data": { "conversation_id": "…", "message": "When does the office close?", "persona": null }
```

Answer within **3 seconds** with:

```json
{ "context": "The office closes at 5pm on Fridays." }
```

The text (up to 4,000 characters) is added to Amy's instructions for that reply, under the
hook's name. An empty answer adds nothing. A slow, failing or malformed answer is skipped (the
chat goes on) and the error shows in Settings.

## Who a hook hears about

Hooks see chat content, so only admins can add them, and by default they only hear about
**admins'** chats. Turn on **Everyone** for a hook to include members' chats too; tell your
members if you do.

## Checking the signature

Every request carries:

| Header | Value |
|---|---|
| `X-Amy-Event` | the event type |
| `X-Amy-Delivery` | the payload `id` (the same across retries) |
| `X-Amy-Timestamp` | Unix seconds |
| `X-Amy-Signature` | `sha256=` + hex HMAC-SHA256 of `"<timestamp>.<raw body>"`, keyed with the hook's secret |

This is the same scheme as Tasks' webhooks, so one check works for both:

```python
import hashlib, hmac, time

def verified(secret: str, headers, body: bytes) -> bool:
    stamp = headers["X-Amy-Timestamp"]
    if abs(time.time() - int(stamp)) > 300:
        return False
    mac = hmac.new(secret.encode(), stamp.encode() + b"." + body, hashlib.sha256)
    return hmac.compare_digest("sha256=" + mac.hexdigest(), headers["X-Amy-Signature"])
```

The secret is shown under the hook in Settings. **New secret** (`PATCH /api/hooks/{id}` with
`{"new_secret": true}`) replaces it.

## API

Admins (or keys with `hooks:read` / `hooks:write`):

| | |
|---|---|
| `GET /api/hooks` | `{"hooks": [...], "events": {name: description}}` |
| `POST /api/hooks` | `{"name", "url", "kind": "events" \| "context", "events": [...], "everyone": false}` |
| `PATCH /api/hooks/{id}` | any of those, plus `enabled`, `new_secret` |
| `DELETE /api/hooks/{id}` | remove it |
| `POST /api/hooks/{id}/test` | send a `ping`; `{"ok", "status", "error"}` |
