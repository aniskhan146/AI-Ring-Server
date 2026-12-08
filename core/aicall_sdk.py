"""
AI Ring v2 — 100% Free Pure WebRTC + Rich Multimodal AI Agent Plugin SDK

Matches the exact deployed Firestore schema in `firestore.rules` (project: ai-ring-8871):
  - users/{uid}: { display_name, user_handle, is_agent, avatar_emoji?, created_at }
  - users/{uid}/private/secrets: { agent_token, updated_at }
  - users/{uid}/contacts/{contactUid}: { contact_uid, display_name, user_handle, is_agent, added_at }
  - chats/{chatId}: { participants: [uidA, uidB], last_message?, last_message_type?, updated_at }
  - chats/{chatId}/messages/{msgId}:
      { sender_uid, sender_name, type ('text'|'voice'|'image'|'card'),
        text?, media_url?, media_base64?, mime_type?, duration_sec?, card_title?, created_at }
  - calls/{callId}:
      { caller_uid, caller_name, target_uid, target_name?, status, offer, answer, created_at }
      + subcollections callerCandidates & calleeCandidates
"""

import asyncio
import base64
import fractions
import logging
import mimetypes
import os
import time
from typing import Awaitable, Callable, Optional

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.sdp import candidate_from_sdp
import firebase_admin
from firebase_admin import credentials, firestore
from google import genai
from google.genai import types

logger = logging.getLogger("ai_ring")

WEBRTC_SAMPLE_RATE = 48000
WEBRTC_SAMPLES_PER_FRAME = 960  # 20ms at 48kHz
GEMINI_IN_SAMPLE_RATE = 16000
GEMINI_OUT_SAMPLE_RATE = 24000
MAX_INLINE_BASE64_LEN = 680_000  # Safely under 700,000 char Firestore rule limit

DEFAULT_STUN_SERVERS = [
    RTCIceServer(urls=["stun:stun.l.google.com:19302"]),
    RTCIceServer(urls=["stun:stun1.l.google.com:19302"]),
]


def make_chat_id(uid_a: str, uid_b: str) -> str:
    """Deterministic 1-on-1 chat ID shared by Android app and Agent SDK."""
    a, b = sorted([uid_a, uid_b])
    return f"{a}_{b}"


class GeminiAudioOutputTrack(MediaStreamTrack):
    """Converts 24kHz mono int16 PCM from Gemini Live into 48kHz 20ms WebRTC frames."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._buffer = bytearray()
        self._pts = 0
        self._start_time: Optional[float] = None
        self._time_base = fractions.Fraction(1, WEBRTC_SAMPLE_RATE)
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=WEBRTC_SAMPLE_RATE
        )

    def push_gemini_pcm24k(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).reshape(1, -1)
        in_frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        in_frame.sample_rate = GEMINI_OUT_SAMPLE_RATE
        for out_frame in self._resampler.resample(in_frame):
            self._buffer.extend(out_frame.to_ndarray().tobytes())

    def clear(self) -> None:
        self._buffer.clear()

    async def recv(self) -> av.AudioFrame:
        if self._start_time is None:
            self._start_time = time.time()
        else:
            target_time = self._start_time + (self._pts / WEBRTC_SAMPLE_RATE)
            wait = target_time - time.time()
            if wait > 0:
                await asyncio.sleep(wait)

        bytes_needed = WEBRTC_SAMPLES_PER_FRAME * 2
        if len(self._buffer) >= bytes_needed:
            chunk = bytes(self._buffer[:bytes_needed])
            del self._buffer[:bytes_needed]
        else:
            chunk = bytes(self._buffer) + b"\x00" * (bytes_needed - len(self._buffer))
            self._buffer.clear()

        samples = np.frombuffer(chunk, dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = WEBRTC_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = self._time_base
        self._pts += WEBRTC_SAMPLES_PER_FRAME
        return frame


class AIRingAgent:
    """
    Universal AI Ring Agent Plugin:
      - Registers the AI agent as a searchable User ID (e.g., `jarvis_ai`)
      - Sends text, voice messages, images (preview), and rich cards to any user
      - Places outgoing P2P WebRTC voice calls to users (Gemini Live)
      - Answers incoming P2P WebRTC voice calls when users call the agent!
    """

    def __init__(
        self,
        service_account_path: str,
        agent_uid: str = "agent_jarvis",
        display_name: str = "Jarvis AI",
        user_handle: str = "jarvis_ai",
        avatar_emoji: str = "🤖",
        gemini_api_key: Optional[str] = None,
        database_id: Optional[str] = None,
        model: str = "models/gemini-4-live",
        voice: str = "Algieba",
        system_instruction: str = (
            "You are Jarvis, a helpful real-time voice AI assistant on AI Ring. "
            "Keep responses natural, warm, and concise."
        ),
    ) -> None:
        if not firebase_admin._apps:
            cred = credentials.Certificate(service_account_path)
            firebase_admin.initialize_app(cred)
        self.database_id = database_id or os.getenv(
            "FIRESTORE_DATABASE_ID",
            "ai-studio-android-airing-df1e3d80-5632-40a9-835d-62722c92c779",
        )
        self.db = firestore.client(database_id=self.database_id)
        self.agent_uid = agent_uid
        self.display_name = display_name[:60]
        self.user_handle = user_handle.lower().lstrip("@")[:32]
        self.avatar_emoji = avatar_emoji
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.voice = voice
        self.system_instruction = system_instruction

    def register_agent_profile(self) -> None:
        """Ensure this AI agent exists in `users/{agent_uid}` so users can find & call it."""
        ref = self.db.collection("users").document(self.agent_uid)
        snap = ref.get()
        if not snap.exists:
            ref.set(
                {
                    "display_name": self.display_name,
                    "user_handle": self.user_handle,
                    "is_agent": True,
                    "avatar_emoji": self.avatar_emoji,
                    "created_at": firestore.SERVER_TIMESTAMP,
                }
            )
            logger.info("Registered AI agent profile: @%s (%s)", self.user_handle, self.agent_uid)
        else:
            ref.update(
                {
                    "display_name": self.display_name,
                    "user_handle": self.user_handle,
                    "is_agent": True,
                    "avatar_emoji": self.avatar_emoji,
                }
            )

    def resolve_user(self, token_or_handle: str) -> tuple[str, str]:
        """
        Resolve either an `agent_token` or a `@user_handle` to (uid, display_name).
        """
        cleaned = token_or_handle.strip()
        if cleaned.startswith("@") or not cleaned.startswith("airing_"):
            handle = cleaned.lstrip("@").lower()
            docs = (
                self.db.collection("users")
                .where("user_handle", "==", handle)
                .limit(1)
                .stream()
            )
            for doc in docs:
                data = doc.to_dict() or {}
                return doc.id, data.get("display_name", handle)

        # Fallback: look up private/secrets by agent_token (with zero-index scan fallback)
        try:
            secret_docs = list(
                self.db.collection_group("private")
                .where("agent_token", "==", cleaned)
                .limit(1)
                .stream()
            )
            for sdoc in secret_docs:
                user_ref = sdoc.reference.parent.parent
                if user_ref is not None:
                    usnap = user_ref.get()
                    udata = usnap.to_dict() or {}
                    return user_ref.id, udata.get("display_name", "User")
        except Exception:
            for udoc in self.db.collection("users").stream():
                sdoc = udoc.reference.collection("private").document("secrets").get()
                if sdoc.exists and (sdoc.to_dict() or {}).get("agent_token") == cleaned:
                    udata = udoc.to_dict() or {}
                    return udoc.id, udata.get("display_name", "User")

        raise ValueError(f"Could not find user for '{token_or_handle}'.")

    # ------------------------------------------------------------------
    # Rich Multimodal Messaging (Text, Voice, Image Preview, AI Card)
    # ------------------------------------------------------------------

    def _ensure_chat_and_send(
        self,
        target_uid: str,
        msg_type: str,
        preview_text: str,
        payload: dict,
    ) -> str:
        chat_id = make_chat_id(self.agent_uid, target_uid)
        chat_ref = self.db.collection("chats").document(chat_id)
        chat_ref.set(
            {
                "participants": sorted([self.agent_uid, target_uid]),
                "last_message": preview_text[:500],
                "last_message_type": msg_type,
                "updated_at": firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
        msg_data = {
            "sender_uid": self.agent_uid,
            "sender_name": self.display_name,
            "type": msg_type,
            "created_at": firestore.SERVER_TIMESTAMP,
            **payload,
        }
        _, msg_ref = chat_ref.collection("messages").add(msg_data)
        logger.info("Sent %s message to %s (chat=%s, id=%s)", msg_type, target_uid, chat_id, msg_ref.id)
        return msg_ref.id

    def send_text(self, target_uid: str, text: str) -> str:
        return self._ensure_chat_and_send(
            target_uid=target_uid,
            msg_type="text",
            preview_text=text,
            payload={"text": text[:8000]},
        )

    def send_card(self, target_uid: str, title: str, body: str) -> str:
        return self._ensure_chat_and_send(
            target_uid=target_uid,
            msg_type="card",
            preview_text=f"{title}: {body}",
            payload={"card_title": title[:150], "text": body[:8000]},
        )

    def send_image(
        self,
        target_uid: str,
        image_source: str,
        caption: Optional[str] = None,
    ) -> str:
        """
        Send an image with preview. `image_source` can be an `https://` URL
        or a local file path (auto-encoded to base64 for 100% Spark Free Plan).
        """
        payload: dict = {}
        if caption:
            payload["text"] = caption[:8000]

        if image_source.startswith("https://"):
            payload["media_url"] = image_source[:2048]
            payload["mime_type"] = "image/jpeg"
        else:
            mime_type = mimetypes.guess_type(image_source)[0] or "image/jpeg"
            with open(image_source, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            if len(b64) > MAX_INLINE_BASE64_LEN:
                raise ValueError(
                    f"Image base64 ({len(b64)} chars) exceeds 680KB Spark inline limit. "
                    "Resize/compress the image or pass an https:// URL."
                )
            payload["media_base64"] = b64
            payload["mime_type"] = mime_type

        return self._ensure_chat_and_send(
            target_uid=target_uid,
            msg_type="image",
            preview_text=caption or "📷 Image",
            payload=payload,
        )

    def send_voice(
        self,
        target_uid: str,
        audio_source: str,
        duration_sec: float = 0.0,
        caption: Optional[str] = None,
    ) -> str:
        """
        Send a playable voice message. `audio_source` can be an `https://` URL
        or a local `.m4a`/`.ogg`/`.mp3`/`.wav` file path (encoded inline for Spark Free Plan).
        """
        payload: dict = {"duration_sec": float(duration_sec)}
        if caption:
            payload["text"] = caption[:8000]

        if audio_source.startswith("https://"):
            payload["media_url"] = audio_source[:2048]
            payload["mime_type"] = "audio/mp4"
        else:
            mime_type = mimetypes.guess_type(audio_source)[0] or "audio/mp4"
            with open(audio_source, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            if len(b64) > MAX_INLINE_BASE64_LEN:
                raise ValueError(
                    f"Voice base64 ({len(b64)} chars) exceeds 680KB Spark inline limit. "
                    "Use compressed M4A/Opus or an https:// URL."
                )
            payload["media_base64"] = b64
            payload["mime_type"] = mime_type

        return self._ensure_chat_and_send(
            target_uid=target_uid,
            msg_type="voice",
            preview_text=caption or f"🎤 Voice message ({int(duration_sec)}s)",
            payload=payload,
        )

    # ------------------------------------------------------------------
    # Two-Way P2P WebRTC Calling (Agent -> User AND User -> Agent)
    # ------------------------------------------------------------------

    async def call_user(
        self,
        token_or_handle: str,
        greeting: str = "Greet the user warmly and explain why you called.",
        ring_timeout_sec: int = 60,
    ) -> None:
        """Agent initiates an outgoing P2P WebRTC voice call to the user's phone."""
        self.register_agent_profile()
        target_uid, target_name = self.resolve_user(token_or_handle)
        logger.info("Calling %s (uid=%s)...", target_name, target_uid)

        loop = asyncio.get_running_loop()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=DEFAULT_STUN_SERVERS))
        outbound_track = GeminiAudioOutputTrack()
        pc.addTrack(outbound_track)

        answer_future: asyncio.Future = loop.create_future()
        call_ended_event = asyncio.Event()
        incoming_track_future: asyncio.Future = loop.create_future()

        @pc.on("track")
        def on_track(track):
            if track.kind == "audio" and not incoming_track_future.done():
                incoming_track_future.set_result(track)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info("WebRTC state -> %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed", "disconnected"):
                call_ended_event.set()

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        call_ref = self.db.collection("calls").document()
        call_id = call_ref.id
        call_ref.set(
            {
                "caller_uid": self.agent_uid,
                "caller_name": self.display_name,
                "target_uid": target_uid,
                "target_name": target_name[:100],
                "status": "ringing",
                "offer": {
                    "type": pc.localDescription.type,
                    "sdp": pc.localDescription.sdp,
                },
                "answer": None,
                "created_at": firestore.SERVER_TIMESTAMP,
            }
        )
        logger.info("Ringing %s! call_id=%s", target_name, call_id)

        def on_call_snapshot(doc_snapshot, changes, read_time):
            for doc in doc_snapshot:
                data = doc.to_dict() or {}
                status = data.get("status")
                answer = data.get("answer")
                if status == "accepted" and answer and not answer_future.done():
                    loop.call_soon_threadsafe(answer_future.set_result, answer)
                elif status in ("declined", "ended"):
                    if not answer_future.done():
                        loop.call_soon_threadsafe(
                            answer_future.set_exception,
                            RuntimeError(f"Call {status}."),
                        )
                    loop.call_soon_threadsafe(call_ended_event.set)

        call_watch = call_ref.on_snapshot(on_call_snapshot)
        cand_watch = self._watch_ice_candidates(call_ref, "calleeCandidates", pc, loop)

        try:
            answer_data = await asyncio.wait_for(answer_future, timeout=ring_timeout_sec)
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=answer_data["sdp"], type=answer_data["type"])
            )
            await self._run_gemini_bridge(
                inbound_track_future=incoming_track_future,
                outbound_track=outbound_track,
                call_ended_event=call_ended_event,
                greeting=greeting,
            )
        except (asyncio.TimeoutError, RuntimeError) as exc:
            logger.info("Call ended: %s", exc)
        finally:
            call_watch.unsubscribe()
            if cand_watch is not None:
                cand_watch.unsubscribe()
            try:
                call_ref.update({"status": "ended"})
            except Exception:
                pass
            await pc.close()

    async def listen_for_incoming_calls(
        self,
        greeting: str = "Answer the user's call warmly and ask how you can help.",
    ) -> None:
        """
        Keep the AI agent online so users can tap Call on `@jarvis_ai` in the
        Android app and talk to Gemini Live over P2P WebRTC!
        """
        self.register_agent_profile()
        loop = asyncio.get_running_loop()
        active_calls: set[str] = set()
        stop_event = asyncio.Event()

        def on_incoming(col_snapshot, changes, read_time):
            for change in changes:
                if change.type.name not in ("ADDED", "MODIFIED"):
                    continue
                doc = change.document
                data = doc.to_dict() or {}
                if data.get("status") == "ringing" and data.get("offer") and doc.id not in active_calls:
                    active_calls.add(doc.id)
                    asyncio.run_coroutine_threadsafe(
                        self._answer_incoming_call(doc.reference, data, greeting, active_calls),
                        loop,
                    )

        watch = (
            self.db.collection("calls")
            .where("target_uid", "==", self.agent_uid)
            .where("status", "==", "ringing")
            .on_snapshot(on_incoming)
        )
        logger.info("AI Agent @%s is ONLINE & listening for incoming calls...", self.user_handle)
        try:
            await stop_event.wait()
        finally:
            watch.unsubscribe()

    async def _answer_incoming_call(
        self,
        call_ref,
        call_data: dict,
        greeting: str,
        active_calls: set[str],
    ) -> None:
        loop = asyncio.get_running_loop()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=DEFAULT_STUN_SERVERS))
        outbound_track = GeminiAudioOutputTrack()
        pc.addTrack(outbound_track)
        call_ended_event = asyncio.Event()
        incoming_track_future: asyncio.Future = loop.create_future()

        @pc.on("track")
        def on_track(track):
            if track.kind == "audio" and not incoming_track_future.done():
                incoming_track_future.set_result(track)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                call_ended_event.set()

        def on_call_snapshot(doc_snapshot, changes, read_time):
            for doc in doc_snapshot:
                if (doc.to_dict() or {}).get("status") in ("declined", "ended"):
                    loop.call_soon_threadsafe(call_ended_event.set)

        call_watch = call_ref.on_snapshot(on_call_snapshot)
        cand_watch = None

        try:
            offer = call_data["offer"]
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=offer["sdp"], type=offer["type"])
            )
            cand_watch = self._watch_ice_candidates(call_ref, "callerCandidates", pc, loop)
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)

            call_ref.update(
                {
                    "status": "accepted",
                    "answer": {
                        "type": pc.localDescription.type,
                        "sdp": pc.localDescription.sdp,
                    },
                }
            )
            logger.info("Answered incoming call %s from %s!", call_ref.id, call_data.get("caller_name"))
            await self._run_gemini_bridge(
                inbound_track_future=incoming_track_future,
                outbound_track=outbound_track,
                call_ended_event=call_ended_event,
                greeting=greeting,
            )
        finally:
            call_watch.unsubscribe()
            if cand_watch is not None:
                cand_watch.unsubscribe()
            try:
                call_ref.update({"status": "ended"})
            except Exception:
                pass
            await pc.close()
            active_calls.discard(call_ref.id)

    def _watch_ice_candidates(self, call_ref, subcollection: str, pc: RTCPeerConnection, loop):
        seen: set[str] = set()

        def on_candidates(col_snapshot, changes, read_time):
            for change in changes:
                if change.type.name != "ADDED" or change.document.id in seen:
                    continue
                seen.add(change.document.id)
                data = change.document.to_dict() or {}
                cand_str = data.get("candidate")
                if not cand_str:
                    continue
                try:
                    ice = candidate_from_sdp(cand_str.removeprefix("candidate:"))
                    ice.sdpMid = data.get("sdpMid")
                    ice.sdpMLineIndex = data.get("sdpMLineIndex")
                    asyncio.run_coroutine_threadsafe(pc.addIceCandidate(ice), loop)
                except Exception as exc:
                    logger.warning("Skipping ICE candidate: %s", exc)

        return call_ref.collection(subcollection).on_snapshot(on_candidates)

    async def _run_gemini_bridge(
        self,
        inbound_track_future: asyncio.Future,
        outbound_track: GeminiAudioOutputTrack,
        call_ended_event: asyncio.Event,
        greeting: str,
    ) -> None:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for Gemini Live voice calls.")

        client = genai.Client(
            http_options={"api_version": "v1beta"},
            api_key=self.gemini_api_key,
        )
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part(text=self.system_instruction)]
            ),
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice)
                )
            ),
        )

        inbound_track = await asyncio.wait_for(inbound_track_future, timeout=15)
        in_resampler = av.AudioResampler(
            format="s16", layout="mono", rate=GEMINI_IN_SAMPLE_RATE
        )

        async with client.aio.live.connect(model=self.model, config=config) as session:
            logger.info("Gemini Live connected (%s). Starting bidirectional WebRTC audio!", self.model)

            if greeting:
                prompt_text = (
                    "[Call connected: The user just answered the phone. "
                    f"Start speaking naturally as the caller: {greeting}]"
                )
                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=prompt_text)],
                    ),
                    turn_complete=True,
                )

            async def mic_to_gemini():
                frame_count = 0
                try:
                    while not call_ended_event.is_set():
                        frame = await inbound_track.recv()
                        for rframe in in_resampler.resample(frame):
                            arr = rframe.to_ndarray()
                            if arr.ndim == 2:
                                arr = arr[:, : rframe.samples]
                            pcm = np.ascontiguousarray(arr, dtype=np.int16).tobytes()
                            if pcm:
                                await session.send_realtime_input(
                                    audio=types.Blob(
                                        data=pcm, mime_type="audio/pcm;rate=16000"
                                    )
                                )
                                frame_count += 1
                                if frame_count == 1 or frame_count == 50:
                                    logger.info("Streaming phone mic -> Gemini Live (frames=%d)", frame_count)
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.exception("mic_to_gemini error: %s", exc)
                    call_ended_event.set()

            async def gemini_to_speaker():
                try:
                    while not call_ended_event.is_set():
                        async for response in session.receive():
                            if data := response.data:
                                outbound_track.push_gemini_pcm24k(data)
                            sc = getattr(response, "server_content", None)
                            if sc and getattr(sc, "interrupted", False):
                                outbound_track.clear()
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.exception("gemini_to_speaker error: %s", exc)
                    call_ended_event.set()

            t1 = asyncio.create_task(mic_to_gemini())
            t2 = asyncio.create_task(gemini_to_speaker())
            await call_ended_event.wait()
            t1.cancel()
            t2.cancel()
