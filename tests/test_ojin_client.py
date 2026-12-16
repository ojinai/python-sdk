"""Unit tests for OjinClient server-message handling robustness."""

import asyncio
import contextlib
import json
import logging

import pytest

from ojin.entities.interaction_messages import (
    ErrorResponseMessage,
    InteractionInputMessage,
)
from ojin.entities.session_messages import SessionUpdateMessage, SessionUpdatePayload
from ojin.ojin_client import OjinClient
from ojin.ojin_client_messages import (
    FrameType,
    OjinAudioInputMessage,
    OjinCancelInteractionMessage,
    OjinInteractionResponseMessage,
    OjinSessionReadyMessage,
    OjinSessionReadyPing,
    OjinWebRTCStatusMessage,
)

# Canonical webrtcStatus wire literals (parent design §1.3, protocol v2). In
# v2 the message survives only as an async post-connect notification — a
# mid-session room drop is ``disconnected`` then ``failed(REJOIN_FAILED)``;
# parser drift from these shapes must fail here.
WEBRTC_STATUS_DISCONNECTED = {
    "type": "webrtcStatus",
    "payload": {
        "status": "disconnected",
        "provider": "daily",
        "timestamp": 1789000000000,
    },
}
WEBRTC_STATUS_FAILED = {
    "type": "webrtcStatus",
    "payload": {
        "status": "failed",
        "provider": "daily",
        "error": {"code": "REJOIN_FAILED", "message": "publisher dropped"},
        "timestamp": 1789000000000,
    },
}


def _client() -> OjinClient:
    """Return an OjinClient that is constructed but never connected (queue only)."""
    return OjinClient(ws_url="ws://test/realtime", api_key="k", config_id="c")


class _FakeWS:
    """Records everything sent over the socket; no real I/O."""

    def __init__(self) -> None:
        self.sent: list = []

    async def send(self, data) -> None:
        self.sent.append(data)


async def _drain_send_loop(client, expected_sends, real_sleep, max_iters=1000):
    """Run _process_client_messages until it has sent ``expected_sends`` frames.

    ``real_sleep`` is the un-patched ``asyncio.sleep`` (so the driver can yield even
    when the module's sleep is monkeypatched to a no-op recorder).
    """
    task = asyncio.create_task(client._process_client_messages())
    for _ in range(max_iters):
        if (
            len(client._ws.sent) >= expected_sends
            and client._pending_client_messages_queue.empty()
        ):
            break
        await real_sleep(0)
    client._running = False
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _audio_msg(pcm: bytes) -> OjinAudioInputMessage:
    return OjinAudioInputMessage(audio_int16_bytes=pcm)


async def test_cancel_drops_pending_client_messages() -> None:
    """A cancel clears audio still queued to send, so it can't outlive the barge-in."""
    client = _client()
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]

    await client.send_message(_audio_msg(b"\x01\x02" * 100))
    await client.send_message(_audio_msg(b"\x03\x04" * 100))
    assert client._pending_client_messages_queue.qsize() == 2

    await client.send_message(OjinCancelInteractionMessage())

    assert client._pending_client_messages_queue.qsize() == 0  # drained on cancel
    assert len(client._ws.sent) == 1  # only the cancel frame reached the wire


@pytest.mark.parametrize("blocked_at", ["pacing", "send"])
@pytest.mark.parametrize("cancel_count", [1, 2])
async def test_cancel_retires_inflight_audio_and_preserves_fresh_reply(
    monkeypatch, blocked_at: str, cancel_count: int
) -> None:
    """Cancel split audio across an await while keeping the next reply intact."""
    blocked = asyncio.Event()
    release = asyncio.Event()
    fresh_sent = asyncio.Event()
    real_sleep = asyncio.sleep
    fresh_audio = b"\x03\x04" * 640

    class PausedWS(_FakeWS):
        async def send(self, data) -> None:
            await super().send(data)
            if isinstance(data, bytes):
                audio = InteractionInputMessage.from_bytes(data).payload.payload
                if audio == fresh_audio:
                    fresh_sent.set()
                elif blocked_at == "send" and not blocked.is_set():
                    blocked.set()
                    await release.wait()

    async def paced_sleep(delay):
        if blocked_at == "pacing" and delay > 0 and not blocked.is_set():
            blocked.set()
            await release.wait()
        else:
            await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", paced_sleep)
    client = OjinClient(
        ws_url="ws://test/realtime",
        api_key="k",
        config_id="c",
        max_input_chunk_bytes=204800,
        send_chunk_gap_s=0.2,
    )
    client._running = True
    client._inference_server_ready = True
    client._ws = PausedWS()  # type: ignore[assignment]
    await client.send_message(_audio_msg(b"\x01\x02" * 279014))
    await client.send_message(_audio_msg(b"\x05\x06" * 640))
    task = asyncio.create_task(client._process_client_messages())
    try:
        await asyncio.wait_for(blocked.wait(), 1)
        assert client._pending_client_messages_queue.qsize() == 1
        for _ in range(cancel_count):
            await client.send_message(OjinCancelInteractionMessage())
        assert client._pending_client_messages_queue.empty()
        await client.send_message(_audio_msg(fresh_audio))
        release.set()
        await asyncio.wait_for(fresh_sent.wait(), 1)
    finally:
        client._running = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    sent = client._ws.sent
    assert [
        len(InteractionInputMessage.from_bytes(message).payload.payload)
        for message in sent
        if isinstance(message, bytes)
    ] == [204800, len(fresh_audio)]
    assert len(sent) == cancel_count + 2
    assert all(
        json.loads(message)["type"] == "cancelInteraction" for message in sent[1:-1]
    )


async def test_reply_after_cancel_survives_sender_waiting_on_empty_queue() -> None:
    """A sender awaiting its next message must use that message's generation."""
    waiting = asyncio.Event()
    sent = asyncio.Event()

    class WaitingQueue(asyncio.Queue):
        async def get(self):
            waiting.set()
            return await super().get()

    class NotifyingWS(_FakeWS):
        async def send(self, data) -> None:
            await super().send(data)
            if isinstance(data, bytes):
                sent.set()

    client = _client()
    client._running = True
    client._inference_server_ready = True
    client._ws = NotifyingWS()  # type: ignore[assignment]
    client._pending_client_messages_queue = WaitingQueue()
    task = asyncio.create_task(client._process_client_messages())
    fresh_audio = b"\x03\x04" * 640
    try:
        await asyncio.wait_for(waiting.wait(), 1)
        await client.send_message(OjinCancelInteractionMessage())
        await client.send_message(_audio_msg(fresh_audio))
        await asyncio.wait_for(sent.wait(), 1)
    finally:
        client._running = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert len(client._ws.sent) == 2
    assert (
        InteractionInputMessage.from_bytes(client._ws.sent[1]).payload.payload
        == fresh_audio
    )


async def test_large_audio_split_into_max_chunks_and_paced(monkeypatch) -> None:
    """A payload larger than the cap is split, and split chunks are gapped."""
    real_sleep = asyncio.sleep
    sleeps: list = []

    async def fake_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = OjinClient(
        ws_url="ws://t",
        api_key="k",
        config_id="c",
        max_input_chunk_bytes=4,
        send_chunk_gap_s=0.2,
    )
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]
    await client.send_message(_audio_msg(b"\x01\x02\x03\x04" * 3))

    await _drain_send_loop(client, expected_sends=3, real_sleep=real_sleep)

    assert len(client._ws.sent) == 3  # 12 bytes / 4-byte cap = 3 chunks
    # Time-based pacing: no wait before the first send, one ~gap-length sleep
    # before each later chunk (wall clock barely advances between them in-test).
    assert len(sleeps) == 2
    assert all(0.15 <= s <= 0.2 for s in sleeps)


async def test_single_message_sends_without_gap(monkeypatch) -> None:
    """One message with no backlog is sent at once — pacing never delays realtime."""
    real_sleep = asyncio.sleep
    sleeps: list = []

    async def fake_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = OjinClient(
        ws_url="ws://t", api_key="k", config_id="c", send_chunk_gap_s=0.2
    )
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]
    await client.send_message(_audio_msg(b"\x01\x02" * 10))

    await _drain_send_loop(client, expected_sends=1, real_sleep=real_sleep)

    assert len(client._ws.sent) == 1
    assert sleeps == []  # queue drained empty → no gap inserted


async def test_backlog_of_messages_is_paced(monkeypatch) -> None:
    """A queued burst of messages is spaced by the gap, one per message boundary."""
    real_sleep = asyncio.sleep
    sleeps: list = []

    async def fake_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = OjinClient(
        ws_url="ws://t", api_key="k", config_id="c", send_chunk_gap_s=0.2
    )
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]
    for _ in range(3):
        await client.send_message(_audio_msg(b"\x01\x02" * 10))

    await _drain_send_loop(client, expected_sends=3, real_sleep=real_sleep)

    assert len(client._ws.sent) == 3
    # First message goes straight out; each later one waits out the remainder of
    # the gap since the previous send.
    assert len(sleeps) == 2
    assert all(0.15 <= s <= 0.2 for s in sleeps)


async def test_interleaved_producer_is_still_paced(monkeypatch) -> None:
    """A producer that enqueues one message per await is still gap-paced.

    Regression guard for the session-7 burst (2026-07-12): the deferred-TTS
    replay enqueues messages one at a time, interleaving with this consumer so
    the queue never holds more than one item. Queue-depth-based pacing saw "no
    backlog" and sent everything back-to-back; time-based pacing spaces the
    sends regardless of how the queue interleaves.
    """
    real_sleep = asyncio.sleep
    sleeps: list = []

    async def fake_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = OjinClient(
        ws_url="ws://t", api_key="k", config_id="c", send_chunk_gap_s=0.2
    )
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]

    task = asyncio.create_task(client._process_client_messages())
    try:
        for i in range(3):
            await client.send_message(_audio_msg(b"\x01\x02" * 10))
            # Wait for THIS message to hit the wire before enqueueing the next —
            # the queue is empty at every gap decision, mimicking the replay race.
            for _ in range(200):
                if len(client._ws.sent) > i:
                    break
                await real_sleep(0)
    finally:
        client._running = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert len(client._ws.sent) == 3
    assert len(sleeps) == 2  # 2nd and 3rd sends each waited out the gap
    assert all(0.15 <= s <= 0.2 for s in sleeps)


async def test_non_json_text_surfaces_clean_error() -> None:
    """A plain-text server error (e.g. 'Model not found') becomes an error message.

    Previously json.loads() raised on the text and killed the receive loop with no
    error surfaced to consumers; now it is queued as an ErrorResponseMessage.
    """
    client = _client()
    await client._handle_server_message("Model not found")  # must not raise
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, ErrorResponseMessage)
    assert msg.payload.message == "Model not found"


async def test_empty_text_surfaces_clean_error() -> None:
    """An empty text frame is surfaced as an error rather than crashing."""
    client = _client()
    await client._handle_server_message("")  # must not raise
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, ErrorResponseMessage)


async def test_session_ready_json_still_parsed() -> None:
    """Valid sessionReady JSON is still parsed into OjinSessionReadyMessage."""
    client = _client()
    payload = {"type": "sessionReady", "payload": {"parameters": {"persona": "x"}}}
    await client._handle_server_message(json.dumps(payload))
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, OjinSessionReadyMessage)
    assert msg.parameters == {"persona": "x"}


def test_debug_queue_depths_disconnected_reports_only_parsed_queue() -> None:
    """With no websocket, only the always-readable client-owned gauges appear."""
    client = _client()
    assert client.debug_queue_depths() == {
        "server_msgs": 0,
        "ingress_bytes_total": 0,
    }
    client._available_response_messages_queue.put_nowait(
        OjinSessionReadyMessage(parameters={})
    )
    assert client.debug_queue_depths()["server_msgs"] == 1


def test_debug_queue_depths_reads_len_based_frame_queue() -> None:
    """The websockets asyncio queue exposes len() (not qsize) — read it via len()."""

    class _LenFrames:
        """Mimics websockets' custom SimpleQueue: supports len(), not qsize()."""

        def __len__(self) -> int:
            return 4

    class _Assembler:
        frames = _LenFrames()
        paused = True

    class _WS:
        recv_messages = _Assembler()
        transport = None  # skip the Unix-only FIONREAD probe in this test

    client = _client()
    client._ws = _WS()  # type: ignore[assignment]
    depths = client.debug_queue_depths()
    assert depths["ws_frames"] == 4
    assert depths["ws_paused"] == 1
    assert depths["server_msgs"] == 0


def test_debug_queue_depths_reads_qsize_based_frame_queue() -> None:
    """A stdlib queue.SimpleQueue (qsize, no len) is read via the qsize fallback."""

    class _QSizeFrames:
        def qsize(self) -> int:
            return 7

    class _Assembler:
        frames = _QSizeFrames()
        paused = False

    class _WS:
        recv_messages = _Assembler()
        transport = None

    client = _client()
    client._ws = _WS()  # type: ignore[assignment]
    depths = client.debug_queue_depths()
    assert depths["ws_frames"] == 7
    assert depths["ws_paused"] == 0


def test_debug_queue_depths_never_raises_on_broken_internals() -> None:
    """A websockets-internals shape change degrades to a missing key, not a crash."""

    class _BadWS:
        """A websocket whose internals don't match what the probe expects."""

    client = _client()
    client._ws = _BadWS()  # type: ignore[assignment]
    # Must not raise; ws gauges are simply absent, client-owned gauges present.
    assert client.debug_queue_depths() == {
        "server_msgs": 0,
        "ingress_bytes_total": 0,
    }


# ----------------------------------------------------------------------
# Direct-WebRTC (protocol v2): connect-time declaration + webrtcStatus
# inbound, plus the legacy-only sessionUpdate outbound branch
# ----------------------------------------------------------------------

ROOM_URL = "https://ojin.daily.co/room-1"
TOKEN = "tok-secret"


def _webrtc_settings():
    """Build direct-WebRTC settings for connect-declaration tests."""
    from ojin.stv.config import WebRTCSettings

    return WebRTCSettings(room_url=ROOM_URL, token=TOKEN)


def test_connect_request_pins_webrtc_query_params_and_token_header() -> None:
    """The upgrade request carries the pinned webrtc_* params + token header.

    Protocol v2 (DR-006, 2026-07-24 amendment): the proxy authors the
    sessionSetup, so the client's request travels in the WebSocket upgrade
    request — URL-encoded query params for the non-secret fields, the
    X-Ojin-Webrtc-Token header for the token.
    """
    client = _client()
    client.set_webrtc_connect_settings(_webrtc_settings())

    url, headers = client._build_connect_request()

    assert url == (
        "ws://test/realtime?config_id=c"
        "&webrtc_version=2"
        "&webrtc_provider=daily"
        "&webrtc_room_url=https%3A%2F%2Fojin.daily.co%2Froom-1"
        "&webrtc_audio_sample_rate=16000"
    )
    assert headers == {
        "Authorization": "k",  # existing credential mechanism untouched
        "X-Ojin-Webrtc-Token": TOKEN,
    }
    assert TOKEN not in url  # the token never enters a URL


def test_connect_request_without_webrtc_settings_is_unchanged() -> None:
    """Without declared settings the legacy URL/header shape is byte-identical."""
    client = _client()
    url, headers = client._build_connect_request()
    assert url == "ws://test/realtime?config_id=c"
    assert headers == {"Authorization": "k"}


def test_connect_request_keeps_dev_mode_param_with_webrtc() -> None:
    """The dev-mode query flag composes with the webrtc params."""
    client = OjinClient(
        ws_url="ws://test/realtime", api_key="k", config_id="c", mode="dev"
    )
    client.set_webrtc_connect_settings(_webrtc_settings())
    url, _headers = client._build_connect_request()
    assert url.startswith("ws://test/realtime?config_id=c&mode=dev&webrtc_version=2")


def test_connect_request_building_never_logs_the_token(caplog) -> None:
    """Building the upgrade request emits no log carrying the token."""
    import logging

    client = _client()
    client.set_webrtc_connect_settings(_webrtc_settings())
    with caplog.at_level(logging.DEBUG):
        client._build_connect_request()
    for record in caplog.records:
        assert TOKEN not in record.getMessage()


def _legacy_session_update() -> SessionUpdateMessage:
    """Build a legacy persona-re-activation sessionUpdate (v2: the only kind)."""
    return SessionUpdateMessage(
        payload=SessionUpdatePayload(
            parameters={"persona_id": "persona-1"},
            timestamp=1789000000000,
        )
    )


async def test_session_update_sent_verbatim_post_ready() -> None:
    """A SessionUpdateMessage is serialized and sent directly on the socket.

    Protocol v2 reverted sessionUpdate to legacy-only semantics (persona
    re-activation); the transport branch stays for that use.
    """
    client = _client()
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]

    await client.send_message(_legacy_session_update())

    assert len(client._ws.sent) == 1
    assert json.loads(client._ws.sent[0]) == {
        "type": "sessionUpdate",
        "payload": {
            "parameters": {"persona_id": "persona-1"},
            "timestamp": 1789000000000,
        },
    }
    # It bypasses the paced client-message queue like the cancel branch does.
    assert client._pending_client_messages_queue.qsize() == 0


async def test_session_update_gated_before_ready() -> None:
    """The sessionUpdate branch honors the existing readiness gates."""
    client = _client()
    client._running = True
    client._inference_server_ready = False
    client._ws = _FakeWS()  # type: ignore[assignment]

    with pytest.raises(ConnectionError):
        await client.send_message(_legacy_session_update())
    assert client._ws.sent == []


async def test_webrtc_status_routed_to_callback_never_queued() -> None:
    """A webrtcStatus goes to the registered callback, not the response queue."""
    client = _client()
    received: list[OjinWebRTCStatusMessage] = []

    async def on_status(status: OjinWebRTCStatusMessage) -> None:
        received.append(status)

    client.set_webrtc_status_callback(on_status)
    await client._handle_server_message(json.dumps(WEBRTC_STATUS_DISCONNECTED))

    assert len(received) == 1
    status = received[0]
    assert status.status == "disconnected"
    assert status.provider == "daily"
    assert status.participant_id is None
    assert status.error is None
    assert client._available_response_messages_queue.empty()

    # The receive path survives and later messages are still delivered.
    payload = {"type": "sessionReady", "payload": {"parameters": {"persona": "x"}}}
    await client._handle_server_message(json.dumps(payload))
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, OjinSessionReadyMessage)


async def test_webrtc_status_throwing_callback_is_contained(caplog) -> None:
    """A throwing status callback is caught and logged; the loop survives."""

    def on_status(status: OjinWebRTCStatusMessage) -> None:
        raise ValueError("handler boom")

    client = _client()
    client.set_webrtc_status_callback(on_status)
    await client._handle_server_message(json.dumps(WEBRTC_STATUS_FAILED))  # no raise

    assert client._available_response_messages_queue.empty()
    assert any("webrtcStatus" in record.message for record in caplog.records)

    payload = {"type": "sessionReady", "payload": {"parameters": {"persona": "x"}}}
    await client._handle_server_message(json.dumps(payload))
    assert isinstance(
        client._available_response_messages_queue.get_nowait(), OjinSessionReadyMessage
    )


async def test_webrtc_status_without_callback_is_dropped_quietly() -> None:
    """With no callback registered, a status is parsed and dropped, no raise."""
    client = _client()
    await client._handle_server_message(json.dumps(WEBRTC_STATUS_DISCONNECTED))
    assert client._available_response_messages_queue.empty()


async def test_webrtc_status_survives_cancel_drain() -> None:
    """A cancel's response-queue drain cannot lose an already-delivered status.

    The drain is real: an interaction response seeded into the drainable queue
    is discarded by the cancel, proving the callback-delivered status survived
    precisely because it never entered that queue.
    """
    client = _client()
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]
    received: list[OjinWebRTCStatusMessage] = []

    def on_status(status: OjinWebRTCStatusMessage) -> None:
        received.append(status)

    client.set_webrtc_status_callback(on_status)
    # An interaction response is sitting in the drainable queue; the status is
    # delivered out-of-band via the callback.
    seeded_response = OjinInteractionResponseMessage(
        interaction_id="i1",
        video_frame_bytes=b"",
        audio_frame_bytes=b"\x00\x00" * 320,
        is_final_response=False,
        index=0,
        frame_type=FrameType.SPEECH,
    )
    client._available_response_messages_queue.put_nowait(seeded_response)
    await client._handle_server_message(json.dumps(WEBRTC_STATUS_FAILED))
    assert client._available_response_messages_queue.qsize() == 1  # only the seed
    # A barge-in fires before any consumer runs: cancel drains the queue.
    await client.send_message(OjinCancelInteractionMessage())

    assert len(received) == 1
    assert received[0].status == "failed"
    assert received[0].error == {
        "code": "REJOIN_FAILED",
        "message": "publisher dropped",
    }
    # The seeded interaction response was drained by the cancel; the status,
    # delivered via the callback, was never at risk.
    assert client._available_response_messages_queue.empty()


class _ClosingWS:
    """Delivers ``messages`` and then ends, as a socket the server closed does."""

    def __init__(self, messages: list, close_code: int, close_reason: str) -> None:
        self._messages = list(messages)
        self.close_code = close_code
        self.close_reason = close_reason

    def __aiter__(self) -> "_ClosingWS":
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)

    async def close(self) -> None:
        """Nothing to release."""


async def _run_receive_loop(messages: list, code: int, reason: str) -> list:
    """Run the receive loop over a server-closed socket; return what it queued."""
    client = _client()
    client._ws = _ClosingWS(messages, code, reason)
    client._running = True
    await client._receive_server_messages()
    queue = client._available_response_messages_queue
    return [queue.get_nowait() for _ in range(queue.qsize())]


async def test_close_before_session_ready_is_reported_with_the_close_reason() -> None:
    """A proxy close with no errorResponse must not look like a slow start."""
    queued = await _run_receive_loop([], 1008, "Insufficient funds")

    assert len(queued) == 1
    assert isinstance(queued[0], ErrorResponseMessage)
    assert queued[0].payload.code == "CONNECTION_CLOSED"
    assert "before the session was ready" in queued[0].payload.message
    assert "1008: Insufficient funds" in queued[0].payload.message


async def test_close_after_server_error_reports_only_the_server_error() -> None:
    """The server's own errorResponse is the cause; the close adds no second one."""
    error = {
        "type": "errorResponse",
        "payload": {
            "code": "BACKEND_UNAVAILABLE",
            "message": "No GPU became available",
            "timestamp": 1789000000000,
        },
    }
    queued = await _run_receive_loop([json.dumps(error)], 1013, "")

    assert [m.payload.code for m in queued] == ["BACKEND_UNAVAILABLE"]


async def test_close_after_session_ready_queues_no_error() -> None:
    """Only the pre-ready wait is covered; a later close stays as it was."""
    ready = {"type": "sessionReady", "payload": {"parameters": {"persona": "x"}}}
    queued = await _run_receive_loop([json.dumps(ready)], 1000, "")

    assert [type(m) for m in queued] == [OjinSessionReadyMessage]


async def test_session_ping_carries_the_startup_status() -> None:
    """A sessionPing with a payload is parsed into phase and elapsed time."""
    client = _client()
    ping = {
        "type": "sessionPing",
        "payload": {
            "phase": "waiting_for_container",
            "elapsed_ms": 12000,
            "timestamp": 1,
        },
    }
    await client._handle_server_message(json.dumps(ping))
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, OjinSessionReadyPing)
    assert (msg.phase, msg.elapsed_ms) == ("waiting_for_container", 12000)


@pytest.mark.parametrize(
    "payload",
    [
        {"phase": 5, "elapsed_ms": "abc"},
        {"phase": None, "elapsed_ms": 12.5},
        {"phase": ["x"], "elapsed_ms": True},
        {"elapsed_ms": float("nan")},  # json.dumps emits the NaN literal
        {"elapsed_ms": float("inf")},
        "not an object",
    ],
)
async def test_malformed_session_ping_never_ends_the_session(payload: object) -> None:
    """A status message with odd field types parses loosely and the session goes on."""
    bad_ping = json.dumps({"type": "sessionPing", "payload": payload})
    ready = json.dumps({"type": "sessionReady", "payload": {"parameters": {}}})
    queued = await _run_receive_loop([bad_ping, ready], 1000, "")

    assert [type(m) for m in queued] == [OjinSessionReadyPing, OjinSessionReadyMessage]
    ping = queued[0]
    assert ping.phase is None or isinstance(ping.phase, str)
    assert ping.elapsed_ms is None or isinstance(ping.elapsed_ms, int)


async def test_bare_session_ping_is_still_a_ping() -> None:
    """An older service's payload-less ping parses with empty status fields."""
    client = _client()
    await client._handle_server_message(json.dumps({"type": "sessionPing"}))
    msg = client._available_response_messages_queue.get_nowait()
    assert isinstance(msg, OjinSessionReadyPing)
    assert (msg.phase, msg.elapsed_ms) == (None, None)


def _error_response(code: str, message: str) -> str:
    """Return the wire text of a server ``errorResponse``."""
    return json.dumps(
        {
            "type": "errorResponse",
            "payload": {"code": code, "message": message, "timestamp": 1789000000000},
        }
    )


def _client_records(caplog) -> list[logging.LogRecord]:
    """Return the client's own records at warning level or above."""
    return [
        r
        for r in caplog.records
        if r.name == "ojin.ojin_client" and r.levelno >= logging.WARNING
    ]


async def test_voice_only_signal_logs_one_warning_and_no_traceback(caplog) -> None:
    """VOICE_ONLY_SAFE is a planned outcome: queued, logged once as a warning."""
    with caplog.at_level(logging.DEBUG, logger="ojin.ojin_client"):
        queued = await _run_receive_loop(
            [_error_response("VOICE_ONLY_SAFE", "no avatar capacity")], 1013, ""
        )

    assert [m.payload.code for m in queued] == ["VOICE_ONLY_SAFE"]
    records = _client_records(caplog)
    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].exc_info is None
    assert records[0].error_code == "VOICE_ONLY_SAFE"


async def test_server_error_logs_one_error_and_no_traceback(caplog) -> None:
    """Any other code stays an error, logged once, with no client traceback."""
    with caplog.at_level(logging.DEBUG, logger="ojin.ojin_client"):
        queued = await _run_receive_loop(
            [_error_response("BACKEND_UNAVAILABLE", "No GPU became available")],
            1013,
            "",
        )

    assert [m.payload.code for m in queued] == ["BACKEND_UNAVAILABLE"]
    records = _client_records(caplog)
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info is None
    assert records[0].error_code == "BACKEND_UNAVAILABLE"


async def test_no_backend_servers_logs_one_error_and_no_traceback(caplog) -> None:
    """The plain-text "No backend servers" error is queued and logged once."""
    with caplog.at_level(logging.DEBUG, logger="ojin.ojin_client"):
        queued = await _run_receive_loop(
            ["No backend servers available. Please try again later."], 1013, ""
        )

    assert [m.payload.code for m in queued] == ["NO_BACKEND_SERVER_AVAILABLE"]
    records = _client_records(caplog)
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info is None


async def test_server_error_ends_the_session_before_later_messages() -> None:
    """The receive loop stops at the error: a later sessionReady is not queued."""
    ready = json.dumps({"type": "sessionReady", "payload": {"parameters": {}}})
    queued = await _run_receive_loop(
        [_error_response("VOICE_ONLY_SAFE", "no avatar capacity"), ready], 1013, ""
    )

    assert [type(m) for m in queued] == [ErrorResponseMessage]


async def test_server_error_still_raises_a_runtime_error() -> None:
    """The private handler still raises a RuntimeError subclass on a server error."""
    client = _client()
    with pytest.raises(RuntimeError, match="Error in Inference Server received"):
        await client._handle_server_message(
            _error_response("VOICE_ONLY_SAFE", "no avatar capacity")
        )

    assert client._error_reported
    queued = client._available_response_messages_queue.get_nowait()
    assert isinstance(queued, ErrorResponseMessage)
