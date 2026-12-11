"""OjinClient wire behaviour of the output-hold control messages (fake websocket)."""

import asyncio
import contextlib
import json

from ojin.entities.interaction_messages import InteractionInputMessage
from ojin.ojin_client import OjinClient
from ojin.ojin_client_messages import (
    OjinAudioInputMessage,
    OjinDiscardOutputMessage,
    OjinHoldOutputMessage,
    OjinReleaseOutputMessage,
)


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list = []

    async def send(self, data) -> None:
        self.sent.append(data)


def _client() -> OjinClient:
    client = OjinClient(ws_url="ws://test/realtime", api_key="k", config_id="c")
    client._running = True
    client._inference_server_ready = True
    client._ws = _FakeWS()  # type: ignore[assignment]
    return client


def _audio(payload: bytes) -> OjinAudioInputMessage:
    return OjinAudioInputMessage(audio_int16_bytes=payload)


def _types(ws: _FakeWS) -> list[str]:
    out = []
    for data in ws.sent:
        if isinstance(data, bytes):
            out.append("audio")
        else:
            out.append(json.loads(data)["type"])
    return out


async def test_release_is_written_at_once_as_a_text_frame() -> None:
    """Release is written at once as a text frame."""
    client = _client()
    await client.send_message(OjinReleaseOutputMessage())
    assert client._ws.sent == ['{"type":"releaseOutput"}']


async def test_hold_is_queued_behind_the_previous_turns_tail() -> None:
    """A hold never overtakes audio the previous turn still has queued."""
    client = _client()
    await client.send_message(_audio(b"\x01\x02" * 100))  # previous turn's tail
    await client.send_message(OjinHoldOutputMessage())
    await client.send_message(_audio(b"\x03\x04" * 100))
    assert client._ws.sent == []  # nothing jumped the queue
    task = asyncio.create_task(client._process_client_messages())
    try:
        for _ in range(100):
            if len(client._ws.sent) == 3:
                break
            await asyncio.sleep(0.01)
    finally:
        client._running = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert _types(client._ws) == ["audio", "holdOutput", "audio"]


async def test_release_is_not_queued_behind_paced_audio() -> None:
    """Release is not queued behind paced audio."""
    client = _client()
    for _ in range(3):
        await client.send_message(_audio(b"\x01\x02" * 100))
    assert client._pending_client_messages_queue.qsize() == 3
    await client.send_message(OjinReleaseOutputMessage())
    assert _types(client._ws) == ["releaseOutput"]  # did not wait for the queue


async def test_hold_is_written_before_audio_queued_after_it() -> None:
    """Hold is written before audio queued after it."""
    client = _client()
    await client.send_message(OjinHoldOutputMessage())
    await client.send_message(_audio(b"\x03\x04" * 100))
    task = asyncio.create_task(client._process_client_messages())
    try:
        for _ in range(50):
            if len(client._ws.sent) == 2:
                break
            await asyncio.sleep(0.01)
    finally:
        client._running = False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert _types(client._ws) == ["holdOutput", "audio"]
    assert InteractionInputMessage.from_bytes(client._ws.sent[1]).payload.payload == (
        b"\x03\x04" * 100
    )


async def test_discard_drops_queued_audio_and_goes_out_as_text() -> None:
    """Discard drops queued audio and goes out as text."""
    client = _client()
    await client.send_message(OjinHoldOutputMessage())
    await client.send_message(_audio(b"\x01\x02" * 100))
    await client.send_message(_audio(b"\x03\x04" * 100))
    generation = client._outbound_generation
    await client.send_message(OjinDiscardOutputMessage())
    assert client._pending_client_messages_queue.qsize() == 0
    assert client._outbound_generation == generation + 1
    assert client._cancelled is False
    assert client._ws.sent == ['{"type":"discardOutput"}']  # queued hold dropped too
