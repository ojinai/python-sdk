"""Optional output hold: capability, request ordering, release, discard, timeout."""

import asyncio

import pytest

from ojin.ojin_client_messages import (
    FrameType,
    OjinAudioInputMessage,
    OjinCancelInteractionMessage,
    OjinDiscardOutputMessage,
    OjinHoldOutputMessage,
    OjinReleaseOutputMessage,
    OjinSessionReadyMessage,
)
from ojin.stv.config import STVConfig, WebRTCSettings
from ojin.stv.events import STVEvent
from ojin.stv.ojin_stv_client import OjinSTVClient
from ojin.stv.ojin_stv_webrtc_client import OjinSTVWebRTCClient
from tests.stv.fakes import FakeOjinClient, RecordingTracer
from tests.stv.test_webrtc_client import _frame
from tests.stv.test_webrtc_negotiation import READY_CONNECTED_PARAMETERS

RATE = 16000
HALF_SECOND = b"\x01\x02" * (RATE // 2)  # exactly the initial batch (500 ms)


def make_client(hold_ms=1500, **config):
    """Make client."""
    fake = FakeOjinClient(session_parameters=READY_CONNECTED_PARAMETERS)
    tracer = RecordingTracer()
    params = dict(READY_CONNECTED_PARAMETERS)
    if hold_ms is not None:
        params["hold_output_max_ms"] = hold_ms
    settings = {
        "loop_stall_watchdog_ms": 0,
        "stall_probe_ms": 0,
        "server_feed_initial_chunk_ms": 500,
        "server_feed_flush_idle_ms": 10000,
        "server_feed_max_lead_ms": 0,
    }
    settings.update(config)
    client = OjinSTVWebRTCClient(
        webrtc_settings=WebRTCSettings(
            room_url="https://ojin.daily.co/hold-room",
            token="hold-test-token",
            audio_sample_rate=RATE,
        ),
        client=fake,
        tracer=tracer,
        config=STVConfig(**settings),
    )
    return client, fake, tracer, OjinSessionReadyMessage(parameters=params)


async def connect(client, ready):
    """Connect."""
    await client._handle_message(ready)


def kinds(fake):
    """Kinds."""
    names = {
        OjinHoldOutputMessage: "hold",
        OjinReleaseOutputMessage: "release",
        OjinDiscardOutputMessage: "discard",
        OjinCancelInteractionMessage: "cancel",
    }
    out = []
    for message in fake.sent:
        if isinstance(message, OjinAudioInputMessage):
            out.append("audio")
        else:
            out.append(names[type(message)])
    return out


async def test_messages_serialize_to_the_wire_types() -> None:
    """Messages serialize to the wire types."""
    wire = {
        OjinHoldOutputMessage: '{"type":"holdOutput"}',
        OjinReleaseOutputMessage: '{"type":"releaseOutput"}',
        OjinDiscardOutputMessage: '{"type":"discardOutput"}',
    }
    for cls, expected in wire.items():
        assert cls().to_proxy_message().model_dump_json() == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (1500, 1500),
        (100, 100),
        (0, None),
        (-5, None),
        (True, None),
        ("1500", None),
        (1.5, None),
        (10**9, None),
        (None, None),
    ],
)
async def test_capability_parsing(value, expected) -> None:
    """Capability parsing."""
    client, _fake, _tracer, ready = make_client(hold_ms=None)
    if value is not None:
        ready.parameters["hold_output_max_ms"] = value
    await connect(client, ready)
    assert client.output_hold_max_ms == expected


async def test_old_server_never_gets_a_hold() -> None:
    """No advertised key: every call is refused and nothing goes on the wire."""
    client, fake, _tracer, ready = make_client(hold_ms=None)
    await connect(client, ready)
    assert client.output_hold_max_ms is None
    assert await client.hold_output() is False
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert await client.release_output() is False
    assert await client.discard_output() is False
    assert kinds(fake) == ["audio"]


async def test_hold_refused_before_session_ready_and_after_close() -> None:
    """Hold refused before session ready and after close."""
    client, fake, _tracer, ready = make_client()
    assert await client.hold_output() is False
    await connect(client, ready)
    await client.close()
    assert await client.hold_output() is False
    assert not [m for m in fake.sent if isinstance(m, OjinHoldOutputMessage)]


async def test_hold_precedes_the_turns_first_audio_and_release_follows() -> None:
    """Hold precedes the turns first audio and release follows."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    assert await client.hold_output() is True
    assert kinds(fake) == []  # lazy: nothing yet
    await client.start_turn()
    assert kinds(fake) == []
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio"]
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert await client.release_output() is True
    assert kinds(fake) == ["hold", "audio", "audio", "release"]


async def test_hold_waits_for_the_batcher_not_for_the_first_chunk() -> None:
    """Audio the batcher still holds is not on the wire, so neither is the hold."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND[:4000], RATE, 1)
    assert kinds(fake) == []
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio"]


async def test_previous_turn_tail_goes_out_before_the_hold() -> None:
    """The prior turn tail goes out first; the hold binds to the new turn."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND[:4000], RATE, 1)  # stays in the batcher
    assert kinds(fake) == []
    # While that audio is unplayed the avatar is not idle: the request is refused.
    assert await client.hold_output() is False
    # Once the avatar reported the previous turn finished, the tail is still owed.
    client._turn_audio_fed = False
    assert await client.hold_output() is True
    await client.start_turn()
    assert kinds(fake) == ["audio"]  # the tail, unheld
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["audio", "hold", "audio"]


async def test_hold_requested_after_the_turn_opened_binds_to_it() -> None:
    """Hold requested after the turn opened binds to it."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.start_turn()
    assert await client.hold_output() is True
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio"]


async def test_release_before_the_first_audio_sends_nothing() -> None:
    """The decision beat the TTS: the turn is simply not held."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    assert await client.release_output() is True
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["audio"]
    assert await client.release_output() is False  # nothing left to release


async def test_release_while_audio_still_batched_sends_no_hold() -> None:
    """Release while audio still batched sends no hold."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND[:4000], RATE, 1)
    assert await client.release_output() is True
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert "hold" not in kinds(fake)


async def test_second_request_is_refused_while_one_is_open() -> None:
    """Second request is refused while one is open."""
    client, _fake, _tracer, ready = make_client()
    await connect(client, ready)
    assert await client.hold_output() is True
    assert await client.hold_output() is False


async def test_hold_refused_while_the_avatar_is_speaking() -> None:
    """The server ignores a hold from a non-idle avatar; the client does not ask."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert await client.hold_output() is False
    assert kinds(fake) == ["audio"]


async def test_discard_after_hold_sends_discard_and_drops_the_turns_audio() -> None:
    """Discard after hold sends discard and drops the turns audio."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    await client.send_tts_audio(HALF_SECOND[:4000], RATE, 1)  # batched, unsent
    assert await client.discard_output() is True
    assert kinds(fake) == ["hold", "audio", "discard"]
    assert client._batcher.pending_bytes == 0
    # The discarded response's late TTS audio is dropped, not a new turn.
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio", "discard"]
    assert await client.discard_output() is False


async def test_discard_before_the_hold_reached_the_wire_sends_no_message() -> None:
    """Discard before the hold reached the wire sends no message."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND[:4000], RATE, 1)  # batched
    assert await client.discard_output() is True
    assert kinds(fake) == []
    assert client._batcher.pending_bytes == 0
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == []  # late audio of the dead turn


async def test_discard_before_the_turn_opened_only_withdraws_the_request() -> None:
    """Discard before the turn opened only withdraws the request."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    assert await client.discard_output() is True
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["audio"]  # the next turn is not held by a stale request


async def test_next_turn_after_a_discard_waits_for_the_ack_then_plays() -> None:
    """Next turn after a discard waits for the ack then plays."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    await client.discard_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio", "discard"]  # deferred, as after a cancel
    await client._handle_message(_frame(FrameType.IDLE))
    assert kinds(fake) == ["hold", "audio", "discard", "audio"]


async def test_timeout_discards_instead_of_releasing_late() -> None:
    """Timeout discards instead of releasing late."""
    client, fake, tracer, ready = make_client(hold_ms=40)
    await connect(client, ready)
    expired = []
    client.add_listener(STVEvent.OUTPUT_HOLD_EXPIRED, lambda **kw: expired.append(kw))
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    await asyncio.sleep(0.12)
    assert kinds(fake) == ["hold", "audio", "discard"]
    assert expired == [{"max_ms": 40}]
    assert ("to_server", "hold_output_expired", {"max_ms": 40}) in tracer.instants
    assert await client.release_output() is False
    assert kinds(fake) == ["hold", "audio", "discard"]  # no late release on the wire
    assert await client.hold_output() is True  # and the next hold works


async def test_expiry_event_is_emitted_even_if_the_discard_send_fails() -> None:
    """Expiry event is emitted even if the discard send fails."""
    client, fake, _tracer, ready = make_client(hold_ms=40)
    await connect(client, ready)
    expired = []
    client.add_listener(STVEvent.OUTPUT_HOLD_EXPIRED, lambda **kw: expired.append(kw))
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)

    async def failing_send(message):
        if isinstance(message, OjinDiscardOutputMessage):
            raise ConnectionError("socket closed")

    fake.send_message = failing_send
    await asyncio.sleep(0.12)
    assert expired == [{"max_ms": 40}]
    assert await client.release_output() is False


async def test_release_in_time_cancels_the_timeout() -> None:
    """Release in time cancels the timeout."""
    client, fake, _tracer, ready = make_client(hold_ms=60)
    await connect(client, ready)
    expired = []
    client.add_listener(STVEvent.OUTPUT_HOLD_EXPIRED, lambda **kw: expired.append(kw))
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert await client.release_output() is True
    await asyncio.sleep(0.15)
    assert kinds(fake) == ["hold", "audio", "release"]
    assert expired == []


async def test_barge_in_while_held_cancels_and_a_later_release_is_refused() -> None:
    """Barge in while held cancels and a later release is refused."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert await client.interrupt() is True
    assert kinds(fake) == ["hold", "audio", "cancel"]
    assert await client.release_output() is False  # the turn is dead
    assert await client.discard_output() is False


async def test_interrupt_that_sends_nothing_keeps_a_pending_request() -> None:
    """A submit-time interruption on an idle avatar is not about this turn."""
    client, fake, _tracer, ready = make_client()
    await connect(client, ready)
    assert await client.hold_output() is True
    assert await client.interrupt() is False
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    assert kinds(fake) == ["hold", "audio"]


async def test_close_cancels_the_timeout() -> None:
    """Close cancels the timeout."""
    client, fake, _tracer, ready = make_client(hold_ms=40)
    await connect(client, ready)
    await client.hold_output()
    await client.start_turn()
    await client.send_tts_audio(HALF_SECOND, RATE, 1)
    await client.close()
    await asyncio.sleep(0.1)
    assert not [m for m in fake.sent if isinstance(m, OjinDiscardOutputMessage)]


async def test_wrapper_delegates_and_legacy_mode_has_no_hold() -> None:
    """Wrapper delegates and legacy mode has no hold."""
    fake = FakeOjinClient(session_parameters=READY_CONNECTED_PARAMETERS)
    direct = OjinSTVClient(
        client=fake,
        config=STVConfig(server_feed_max_lead_ms=0, server_feed_flush_idle_ms=10000),
        webrtc=WebRTCSettings(room_url="https://ojin.daily.co/w", token="t"),
    )
    params = dict(READY_CONNECTED_PARAMETERS, hold_output_max_ms=900)
    await direct._webrtc._handle_message(OjinSessionReadyMessage(parameters=params))
    assert direct.output_hold_max_ms == 900
    assert await direct.hold_output() is True
    assert await direct.release_output() is True

    legacy = OjinSTVClient(client=FakeOjinClient())
    assert legacy.output_hold_max_ms is None
    assert await legacy.hold_output() is False
    assert await legacy.release_output() is False
    assert await legacy.discard_output() is False
