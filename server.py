"""
AI Ring — Portable Token-Authenticated Relay Gateway (v3.0.0)

Allows end-users of the AI Ring Android app to connect ANY AI agent
(Antigravity, Claude Code, Codex, Cursor, PARADOX-AI) with ONLY their
personal `airing_...` bridge token — ZERO Firebase setup and ZERO
`serviceAccountKey.json` on the user's machine!

Security:
  - Your Firebase Admin serviceAccountKey.json stays strictly on THIS server.
  - Every API call requires `Authorization: Bearer airing_...`.
  - Tokens are validated against `users/{uid}/private/secrets.agent_token`
    and every read/write is strictly scoped to that single user's UID.

Deploy anywhere: local PC, Docker, Render, Railway, Fly.io, or any VPS.
Storage layer is abstracted behind `RelayBackend` so Firebase can be swapped
for Postgres, Supabase, or SQLite at any time.
"""

import asyncio
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path

from aiohttp import web

_THIS_DIR = Path(__file__).resolve().parent
_CORE_DIR = _THIS_DIR / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from dotenv import load_dotenv  # noqa: E402

for _cand in (os.getenv("AIRING_ENV_FILE", ""), str(_THIS_DIR / ".env")):
    if _cand and os.path.isfile(_cand):
        load_dotenv(_cand, override=False)

import firebase_admin  # noqa: E402
from firebase_admin import credentials, firestore  # noqa: E402
from aicall_sdk import make_chat_id  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("airing_relay")

MAX_INLINE_B64 = 680_000


class FirestoreRelayBackend:
    """Default storage backend backed by 100% Free Firebase Spark Firestore."""

    def __init__(self, service_account_path: str, database_id: str = "(default)") -> None:
        if not firebase_admin._apps:
            cred = credentials.Certificate(service_account_path)
            firebase_admin.initialize_app(cred)
        self.db = firestore.client(database_id=database_id) if database_id and database_id != "(default)" else firestore.client()
        self._token_cache: dict[str, tuple[float, dict]] = {}

    def resolve_token(self, token: str) -> dict | None:
        token = (token or "").strip()
        if not token:
            return None
        cached = self._token_cache.get(token)
        if cached and time.time() - cached[0] < 300:
            return cached[1]
        # Scan users/{uid}/private/secrets for matching agent_token
        for user_doc in self.db.collection("users").stream():
            sec = user_doc.reference.collection("private").document("secrets").get()
            if sec.exists and (sec.to_dict() or {}).get("agent_token") == token:
                ud = user_doc.to_dict() or {}
                info = {
                    "uid": user_doc.id,
                    "display_name": ud.get("display_name") or "User",
                    "user_handle": ud.get("user_handle") or "",
                }
                self._token_cache[token] = (time.time(), info)
                return info
        return None

    def ensure_agent_profile(self, agent_uid: str, agent_name: str, agent_handle: str, emoji: str = "⚡") -> None:
        self.db.collection("users").document(agent_uid).set(
            {
                "display_name": agent_name[:60],
                "user_handle": agent_handle[:32],
                "is_agent": True,
                "avatar_emoji": emoji[:16],
                "created_at": firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )

    def send_message(
        self,
        target_uid: str,
        agent_uid: str,
        agent_name: str,
        msg_type: str,
        text: str = "",
        card_title: str | None = None,
        media_base64: str | None = None,
        media_url: str | None = None,
        mime_type: str | None = None,
        duration_sec: float | None = None,
    ) -> str:
        chat_id = make_chat_id(agent_uid, target_uid)
        chat_ref = self.db.collection("chats").document(chat_id)
        preview = text or card_title or f"[{msg_type}]"
        chat_ref.set(
            {
                "participants": sorted([agent_uid, target_uid]),
                "last_message": preview[:500],
                "last_message_type": msg_type,
                "updated_at": firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
        msg_data: dict = {
            "sender_uid": agent_uid,
            "sender_name": agent_name[:60],
            "type": msg_type,
            "created_at": firestore.SERVER_TIMESTAMP,
        }
        if text:
            msg_data["text"] = text[:8000]
        if card_title:
            msg_data["card_title"] = card_title[:150]
        if media_url:
            msg_data["media_url"] = media_url[:2048]
        if media_base64:
            if len(media_base64) > MAX_INLINE_B64:
                raise ValueError("Inline media exceeds 680KB Spark limit.")
            msg_data["media_base64"] = media_base64
        if mime_type:
            msg_data["mime_type"] = mime_type[:100]
        if duration_sec is not None:
            msg_data["duration_sec"] = float(duration_sec)
        _, msg_ref = chat_ref.collection("messages").add(msg_data)
        return msg_ref.id

    def get_messages(self, target_uid: str, agent_uid: str, limit: int = 10) -> list[dict]:
        chat_id = make_chat_id(agent_uid, target_uid)
        docs = (
            self.db.collection("chats")
            .document(chat_id)
            .collection("messages")
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .limit(max(1, min(limit, 30)))
            .get()
        )
        out = []
        for doc in reversed(docs):
            d = doc.to_dict() or {}
            ts = d.get("created_at")
            out.append({
                "id": doc.id,
                "from_name": d.get("sender_name") or "User",
                "from_agent": d.get("sender_uid") == agent_uid,
                "msg_type": d.get("type", "text"),
                "text": d.get("text") or "",
                "card_title": d.get("card_title"),
                "media_url": d.get("media_url"),
                "mime_type": d.get("mime_type"),
                "created_at": ts.isoformat() if hasattr(ts, "isoformat") else str(ts or ""),
            })
        return out

    async def wait_for_user_reply(self, target_uid: str, agent_uid: str, timeout_sec: float = 120.0) -> dict | None:
        loop = asyncio.get_running_loop()
        chat_id = make_chat_id(agent_uid, target_uid)
        fut: asyncio.Future = loop.create_future()
        initialized = {"done": False}
        seen: set[str] = set()

        def on_snap(col_snapshot, changes, read_time):
            if not initialized["done"]:
                initialized["done"] = True
                for doc in col_snapshot:
                    seen.add(doc.id)
                return
            for ch in changes:
                if ch.type.name != "ADDED":
                    continue
                m = ch.document
                if m.id in seen:
                    continue
                seen.add(m.id)
                d = m.to_dict() or {}
                if d.get("sender_uid") == agent_uid:
                    continue
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_result, {
                        "id": m.id,
                        "from_name": d.get("sender_name") or "User",
                        "msg_type": d.get("type", "text"),
                        "text": d.get("text") or "",
                        "media_url": d.get("media_url"),
                        "media_base64": d.get("media_base64"),
                        "mime_type": d.get("mime_type"),
                    })

        watch = (
            self.db.collection("chats")
            .document(chat_id)
            .collection("messages")
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .limit(10)
            .on_snapshot(on_snap)
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout_sec)
        except asyncio.TimeoutError:
            return None
        finally:
            watch.unsubscribe()


def _extract_bearer(request: web.Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.query.get("token", "").strip()


def _agent_meta(data: dict) -> tuple[str, str, str]:
    uid = (data.get("agent_uid") or "agent_airing_mcp").strip()[:64]
    name = (data.get("agent_name") or "AI Assistant").strip()[:60]
    handle = (data.get("agent_handle") or "ai_assistant").strip().lower()[:32]
    return uid, name, handle


def create_app(backend: FirestoreRelayBackend) -> web.Application:
    app = web.Application(client_max_size=2 * 1024 * 1024)

    async def auth_user(request: web.Request) -> dict:
        token = _extract_bearer(request)
        user = await asyncio.to_thread(backend.resolve_token, token)
        if not user:
            raise web.HTTPUnauthorized(text=json.dumps({"error": "Invalid or missing AIRING_TOKEN"}), content_type="application/json")
        return user

    async def health(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "service": "ai-ring-relay", "version": "3.0.0"})

    async def me(request: web.Request) -> web.Response:
        user = await auth_user(request)
        return web.json_response({"ok": True, "user": user})

    async def post_message(request: web.Request) -> web.Response:
        user = await auth_user(request)
        body = await request.json()
        agent_uid, agent_name, agent_handle = _agent_meta(body)
        await asyncio.to_thread(backend.ensure_agent_profile, agent_uid, agent_name, agent_handle)
        msg_id = await asyncio.to_thread(
            backend.send_message,
            target_uid=user["uid"],
            agent_uid=agent_uid,
            agent_name=agent_name,
            msg_type=body.get("type", "text"),
            text=body.get("text", ""),
            card_title=body.get("card_title"),
            media_base64=body.get("media_base64"),
            media_url=body.get("media_url"),
            mime_type=body.get("mime_type"),
            duration_sec=body.get("duration_sec"),
        )
        return web.json_response({"ok": True, "id": msg_id, "to": user["display_name"]})

    async def get_messages(request: web.Request) -> web.Response:
        user = await auth_user(request)
        agent_uid = request.query.get("agent_uid", "agent_airing_mcp")
        limit = int(request.query.get("limit", "10"))
        msgs = await asyncio.to_thread(backend.get_messages, user["uid"], agent_uid, limit)
        return web.json_response({"ok": True, "user": user["display_name"], "messages": msgs})

    async def wait_reply(request: web.Request) -> web.Response:
        user = await auth_user(request)
        agent_uid = request.query.get("agent_uid", "agent_airing_mcp")
        timeout = max(5.0, min(float(request.query.get("timeout", "120")), 300.0))
        reply = await backend.wait_for_user_reply(user["uid"], agent_uid, timeout)
        if reply is None:
            return web.json_response({"ok": True, "status": "timeout", "reply": None})
        return web.json_response({"ok": True, "status": "reply_received", "reply": reply})

    app.router.add_get("/health", health)
    app.router.add_get("/v1/me", me)
    app.router.add_post("/v1/messages", post_message)
    app.router.add_get("/v1/messages", get_messages)
    app.router.add_get("/v1/wait-reply", wait_reply)
    return app


def main() -> None:
    sa_path = os.getenv("AIRING_SERVICE_ACCOUNT", str(_THIS_DIR / "serviceAccountKey.json"))
    db_id = os.getenv("FIRESTORE_DATABASE_ID", "(default)")
    host = os.getenv("RELAY_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("RELAY_PORT", "8787")))
    backend = FirestoreRelayBackend(sa_path, database_id=db_id)
    logger.info("Starting AI Ring Relay Gateway on %s:%d (db=%s)", host, port, db_id)
    web.run_app(create_app(backend), host=host, port=port)


if __name__ == "__main__":
    main()
