# Changelog

All notable changes to `ojin-client` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/) (pre-1.0 — see CONTRIBUTING.md).

## Unreleased

## 0.12.6 - 2026-12-16

### Fixed

- A server `errorResponse` and the "No backend servers available" message are
  now logged once, without a traceback. Before, the client logged them again
  with `logger.exception` in the message handler and in the receive loop, and
  the traceback showed only the client's own `raise`. The code `VOICE_ONLY_SAFE`
  (the service could not start the avatar and allows the caller to continue with
  voice only) now logs as a warning, so error monitors stop counting it as a
  failure; any other code still logs as an error. Callers see no change: the
  queued `ErrorResponseMessage` and the `STVEvent.ERROR` are the same, and the
  session still ends.

## 0.12.5 - 2026-12-11

### Added

- Optional output hold for direct-WebRTC sessions. A server that enables it
  advertises `hold_output_max_ms` in `sessionReady.parameters`
  (`OjinSTVClient.output_hold_max_ms`, `None` when absent). Three new text
  messages, `OjinHoldOutputMessage`, `OjinReleaseOutputMessage` and
  `OjinDiscardOutputMessage` (`holdOutput`, `releaseOutput`, `discardOutput`), and
  three client methods: `hold_output()` (refuses and sends nothing unless the key
  was advertised, the session is open and the avatar is idle), `release_output()`
  and `discard_output()`. `holdOutput` goes on the wire right before the audio
  payload that opens the turn, queued in order behind the previous turn's batched tail,
  so it always precedes that turn's audio; `releaseOutput` and `discardOutput` are
  written at once, not behind paced audio. `discard_output()` also drops the turn's unsent
  audio and ends the turn locally. A hold nobody resolves is discarded at the
  advertised bound and `STVEvent.OUTPUT_HOLD_EXPIRED` is emitted; `release_output()`
  then returns `False`. A barge-in clears the hold, except a request still waiting for its turn to open. After an expiry `hold_output()` is refused until the caller resolves the expired hold with `release_output()` (returns `False`) or `discard_output()`. `hold_output()` is also refused while the previous turn's audio is still queued or playing. Servers that do not advertise the
  key never see any of this.

## 0.12.4 - 2026-11-11

### Changed

- The `stv` extra now allows OpenCV 5; the default STV decoder and tests pass with
  `opencv-python-headless` 5.0.0.93.

## 0.12.3 - 2026-10-26

### Added

- `OjinSTVClient.played_audio_ms` exposes cumulative original speech output,
  excluding idle filler. In direct WebRTC mode it counts server-published
  speech, independent of metadata arrival timing. It does not confirm that a
  listener heard the audio. Turns and interruptions do not reset the counter.

## 0.12.2 - 2026-10-15

### Added
- `STVEvent.SESSION_STARTING` (args `phase`, `elapsed_ms`): the service's startup
  status, emitted in direct-WebRTC mode for each `sessionPing` it sends while
  the session is still starting. `OjinSessionReadyPing` now carries `phase` and
  `elapsed_ms`; a ping whose fields have unexpected types parses with them unset
  and can never end the session.
- `WebRTCSettings.startup_inactivity_timeout_s` (default 20 s).

### Changed
- The direct-WebRTC start is no longer bounded by a blind total once the service
  reports progress. From the first `sessionPing` the fixed `webrtc_join_timeout_s`
  timer is replaced by a watchdog that fails (`WEBRTC_JOIN_TIMEOUT`, naming the
  last phase reported) only after `startup_inactivity_timeout_s` of silence; the
  service's own deadlines bound the total. A service that sends no status is
  handled as before.

## 0.12.1 - 2026-10-01

### Changed
- `WebRTCSettings.webrtc_join_timeout_s` now defaults to **90 s** (was 10 s). The
  wait covers the model's cold start as well as the room join, and a cold start
  alone can take more than 30 s, so the old default failed sessions the server
  was about to start. An explicit value still wins; anything under ~60 s will
  trip on cold starts.
- The `WEBRTC_JOIN_TIMEOUT` message now starts with `Timed out:`.

### Fixed
- A connection that the server closes before `sessionReady` without sending an
  `errorResponse` (for example a failed entitlement check) is now reported at
  once as a fatal `ERROR` with code `CONNECTION_CLOSED` and the WebSocket close
  code and reason in the message. Previously nothing was reported: the WebSocket
  client waited forever and the WebRTC client waited out the whole join timeout,
  then blamed a timeout.

## 0.12.0 - 2026-09-29

### Added

- STV clients accept the server's recommended initial audio batch size before
  replaying queued TTS. Servers without a valid hint retain 1000 ms. Explicit
  `server_feed_initial_chunk_ms` settings still take precedence; the default
  `None` selects automatic tuning. The Human Portrait low-latency profile uses
  an explicit 200 ms threshold, overriding older 500 ms hints while preserving
  larger TTS bursts in full.

### Fixed

- Startup recommendations preserve whole PCM16 samples in fixed-size batching,
  including durations that fall between samples at 44.1 kHz.

## 0.11.1 - 2026-09-28

### Added
- `STVConfig.server_feed_fixed_chunk_size` opts into exact initial and steady
  audio packet sizes. Oversized TTS inputs split without padding; short tails
  still flush after the idle timeout or at a turn boundary. Default batching
  continues to send all available audio once its minimum threshold is reached.
- Server-feed traces distinguish queued audio from completed WebSocket writes,
  including audio duration, queue wait, and socket write time.

### Fixed
- Cancellation retires an in-flight audio payload even when the cancel finishes
  during its pacing delay or socket write, preserving the next reply.

## 0.11.0 - 2026-09-14

### Added
- **Direct WebRTC on `OjinSTVClient`.** Pass `webrtc=WebRTCSettings(...)` and the
  inference server publishes the avatar straight into your Daily or LiveKit room;
  omit it and the client uses the WebSocket path as before. `start()`,
  `start_turn()`, `send_tts_audio()`, `say()`, `interrupt()`, `close()` and every
  event behave the same on both transports. In WebRTC mode the media goes to the
  room, so the output (`output_stream()` / your `STVOutput`) receives no frames and
  is closed when the session ends. `OjinSTVWebRTCClient` remains available as the
  underlying engine.
- `WebRTCProvider` enum (`DAILY`, `LIVEKIT`). `WebRTCSettings.provider` accepts the
  enum or a case-insensitive string; the wire value is unchanged.
- `ojin.avatar_participant` (re-exported from `ojin` and `ojin.stv`):
  `AVATAR_PARTICIPANT_USER_NAME`, `is_avatar_participant()` (Daily participant
  dict) and `is_avatar_identity()` (LiveKit identity), so a bot sharing the room can
  recognise the `ojin-avatar` participant and not listen to it. Dependency-free.
- `STVEvent.FIRST_FRAME` now also fires in WebSocket mode, on the first video frame
  emitted, so one listener works on both transports.
- `examples/03-direct-webrtc`.

### Changed
- **BREAKING:** a server that answers a WebRTC request without a `webrtc` result, or
  with an unrecognised status, is now a fatal `ERROR` with code
  `WEBRTC_NOT_SUPPORTED`. Previously the session silently continued in "relay" mode,
  which fed audio at the declared rate to a server expecting 16 kHz and never put an
  avatar in the room.
- WebRTC failures carry a `code` per cause, so a caller can branch on it without
  parsing the message: `WEBRTC_AUTH_FAILED`, `WEBRTC_NETWORK_FAILED`,
  `WEBRTC_INVALID_SETTINGS` (mapped from the server's join error), plus
  `WEBRTC_JOIN_TIMEOUT`, `WEBRTC_ROOM_LOST` and `WEBRTC_NOT_SUPPORTED`.
  `WEBRTC_JOIN_FAILED` remains only as the fallback for an unrecognised server code.
- **BREAKING:** every fatal error in WebRTC mode (the codes above, or a server
  `errorResponse`) now closes the session: `CLOSED` follows the `ERROR`. `close()`
  is idempotent.
- **BREAKING:** `WebRTCSettings` validates at construction. An unknown `provider`,
  an empty `room_url` or `token`, or a non-positive `webrtc_join_timeout_s` raises
  `ValueError`.

### Fixed
- A `sessionReady` arriving after the WebRTC join timeout no longer marks the
  session connected, and the join timer is stopped before `SESSION_READY` handlers
  run.

## 0.10.1 - 2026-08-05

### Changed
- `STVConfig.server_feed_max_chunk_bytes` default raised from 50 KB to 200 KB.

## 0.10.0 - 2026-07-24

### Changed
- **BREAKING — direct-WebRTC protocol v2** (lockstep with the matching Ojin server release): negotiation collapses into the connect exchange.
  `OjinSTVWebRTCClient` declares its `WebRTCSettings` in the WebSocket
  **upgrade request** — non-secret fields as URL-encoded query params
  (`webrtc_version`, `webrtc_provider`, `webrtc_room_url`,
  `webrtc_audio_sample_rate`, alongside `config_id`) and the meeting token
  in the `X-Ojin-Webrtc-Token` header (same query/header split as
  `Authorization`; headers stay out of access logs). The proxy merges them
  verbatim into `sessionSetup.payload.parameters.webrtc` of the setup it
  authors; the client reads the outcome from
  `sessionReady.payload.parameters.webrtc`:
  - `status: "connected"` → direct mode from the first frame (all
    `interactionResponse` frames are 38-byte metadata frames; the v1
    pre-connected legacy-frame window no longer exists);
  - `status: "failed"` → fatal `STVEvent.ERROR(WEBRTC_JOIN_FAILED)` (error
    codes `INVALID_SETTINGS`, `AUTH`, `NETWORK`);
  - **absent key** → graceful fallback to relay mode (log + trace telemetry
    only). This **removes** v1's client-fatal `WEBRTC_UNSUPPORTED`: a server
    kill switch or an unsupporting server degrades instead of erroring.
- The v1 machinery is removed: no capability-advertisement gate, no webrtc
  `sessionUpdate` send, no REQUESTED/awaiting-ack states, no separate
  buffer-until-`connected` window (the existing "no audio before
  `sessionReady`" rule covers the rate-switch boundary; the declared
  `audio_sample_rate` applies to the whole connection). `sessionUpdate`
  reverts to legacy-only semantics (persona re-activation).
- `webrtc_join_timeout_s` now governs the **whole `sessionReady` wait** (the
  server joins the room during setup); expiry is fatal as before.
- Inbound `webrtcStatus` survives only as an async post-connect notification:
  `disconnected` (telemetry) then `failed(REJOIN_FAILED)` (fatal, fail-fast
  no-rejoin policy unchanged).

### Added
- `WebRTCSettings.version` (default `2`), plus the connect-declaration
  helpers `to_connect_query_params()` (non-secret `webrtc_*` params; never
  includes the token or `webrtc_join_timeout_s`) and `to_connect_headers()`
  (the `X-Ojin-Webrtc-Token` header). The token is never logged, never in
  `repr`, and never enters a URL.
- `OjinClient.set_webrtc_connect_settings(...)`: `connect()` then builds the
  upgrade URL with the URL-encoded `webrtc_*` query params and attaches the
  token header; the existing `Authorization`/`config_id` mechanism is
  untouched and no first message is sent.

## 0.9.0 - 2026-07-12

### Changed
- TTS audio for a turn that opens **while a barge-in is still settling server-side**
  is now **buffered and replayed** once the interruption clears, instead of being
  fed immediately. The server discards audio sent while it is still cancelling the
  prior turn, so feeding a new turn during that window left the client playing audio
  the server never rendered — desyncing every later turn. `OjinSTVClient` now defers
  the new turn's `start_turn` + audio (in arrival order) from the moment a barge-in
  turn opens until the server's idle/fade frame closes the window, then replays it.
  The interrupted turn's own trailing audio is still dropped (never replayed).

### Added
- Transport-level server-feed **send pacing** in `OjinClient`: a single audio send
  is capped at `max_input_chunk_bytes` (larger payloads are split) and consecutive
  sends are spaced at least `send_chunk_gap_s` apart **by time** — a minimum
  interval between on-wire sends — so any burst (split chunks, a queued backlog,
  or a producer enqueueing one message per await, like the deferred-TTS replay)
  is spread out, while steady-state realtime streaming (batched emits already
  ~400 ms apart) never waits. A cancel landing during the pacing sleep aborts the
  remaining chunks. Wired from new `STVConfig` knobs `server_feed_max_chunk_bytes`
  (default 51200) and `server_feed_send_gap_ms` (default 200). `OjinClient`'s own
  defaults keep the previous behaviour (no gap) for direct users.
- **Server-feed lead cap** (`STVConfig.server_feed_max_lead_ms`, default 8000; 0
  disables): the client never ships audio more than the cap ahead of local
  playback. The server renders at ~1x realtime, so sending a long answer's whole
  audio up front (272 s queued in ~25 s of wall clock, session-7 trace
  2026-07-12) only built a server-side input backlog that a barge-in cancel had
  to flush before acknowledging — ack grew 1.2 s → 2.0 s over a session, and the
  deferred next turn waits on that ack, so post-barge-in freezes grew with
  answer length. Payloads beyond the cap wait client-side and are released as
  playback advances; a barge-in discards them; `close()` flushes best-effort.
  New trace counters: `server_feed_lead_ms`, `server_feed_gated_pending`.

### Fixed
- A `CancelInteractionMessage` now **drops any audio still queued to be sent** in
  `OjinClient` (and the in-flight chunk loop bails between chunks and during the
  pacing sleep), so pre-cancel audio can't outlive the barge-in and desync the
  next turn.

## 0.8.3 - 2026-07-10

### Fixed
- Lip-sync: swap-time alignment now actually fires at real turn entries. Two
  production blockers, measured from real-session traces: (a) at a real turn entry
  the video queue is only 1-2 frames deep (just-in-time delivery), so the swap
  tick never had the 4 audible frames the anchor guard demands — alignment was
  silently skipped on every turn (0 `swap_align_trim` events across whole
  sessions), leaving ±1-frame (±40 ms) whole-turn skews uncorrected. Alignment
  is now DEFERRED: the buffer head is snapshotted at the swap and the anchor
  keeps growing from the frames popped on the following ticks, applying the
  shift a few ticks late (a skew is a constant offset, so the remainder of the
  turn still aligns). (b) The 5% absolute error tolerance was too strict for
  cross-sample-rate RMS envelopes (true offsets measured up to 4.5x it; wrong
  offsets 87-374x): a non-head match is now accepted on a best-vs-second-best
  margin (8x) under a loose sanity cap (25%), so confidence comes from how
  uniquely the signature localizes, not from an absolute error bar. Regression
  tests replay the exact RMS envelopes captured from the two misaligned turn
  entries of a recorded session.
- Lip-sync: `start_turn` no longer sends the previous turn's resampler tail to
  the server. The tail (last ~30-70 ms held by the soxr filter) belongs to
  audio that played seconds ago; sending it at the next turn boundary landed it
  at the head of the new turn's server feed, where the server rendered it as
  1-2 near-zero speech frames the local buffer does not have — a constant
  40-80 ms video-late offset for the whole turn. Measured on real sessions: every
  natural-turn entry was offset by exactly the flushed tail's duration, while
  barge-in turns (whose interrupt path already discards the tail) were clean.
  The boundary still flushes the filter so the new turn starts from clean
  state; the stale bytes are discarded, exactly like `interrupt` does.
- Lip-sync: swap-time alignment now also runs on natural turn ends (plain
  SPEECH trigger), not only on the server-marked new-turn boundary. The server
  never marks natural entries, so head anomalies there could never self-heal.
  Safe with the rewritten matcher: it only shifts on a confident envelope
  match and prefers the head, so the steady state stays untouched.
- Lip-sync: mid-speech video stalls are now repaid instead of shifting the video
  timeline permanently. When speech audio drained on a tick with no fresh video
  frame (a delivery stall → repeated frame), the video fell 40 ms behind the
  audio per repeat and never caught up — a single 300 ms network hiccup desynced
  the rest of the turn. The synchronizer now tracks the owed frames (capped at
  1 s) and skips one extra plain-speech frame per tick once frames flow again,
  never across a turn boundary. Disable with
  `STVConfig(video_repeat_catchup_enabled=False)`. Traced as `repeat_catchup`
  instants and the `repeat_catchup_drops_total` counter.
- Lip-sync: swap-time alignment now handles a server turn head with extra
  near-zero speech frames (e.g. padding minted while the server was starved of
  TTS in the turn's first-fragment gap). Previously such a head both defeated
  the aligner (the silent anchor aborted alignment) and needed a correction in
  the direction the aligner could not do — the whole turn then played 40-120 ms
  out of sync. The anchor signature now starts at the first audible frame, and
  the signed onset difference either trims leading buffer audio (server dropped
  it) or prepends silence so the audio waits for the video (server padded).
  `TickResult.align_trim_frames` (and the `swap_align_trim` trace instant) can
  now be negative — silence prepended.

## 0.8.0 - 2026-06-19

### Added
- `OjinSTVClient` now batches the audio it sends to the inference server instead
  of forwarding every TTS chunk immediately. Providers that stream small (~40 ms)
  chunks at realtime previously starved the server's 25 fps timeline (no supply
  lead builds when input rate equals output rate) and churned sub-frame residues
  that disrupted buffer swaps and lip-sync. The client now accumulates a
  lead-establishing initial chunk per `start_turn` (`server_feed_initial_chunk_ms`,
  default 1000 ms), then steady-state chunks of at least `server_feed_min_chunk_ms`
  (default 400 ms), and flushes a sub-threshold tail after
  `server_feed_flush_idle_ms` of quiet (default 200 ms). A barge-in discards the
  un-sent tail; `close` flushes it best-effort. Set
  `server_feed_batching_enabled=False` to restore per-chunk sends. The avatar
  playback path is unchanged — only the server-bound resampled copy is batched.

## 0.7.0 - 2026-06-18

### Added
- `OjinSTVClient(buffer_preinit_tts_audio=True)` (default on): input turns and TTS
  audio sent via `start_turn` / `send_tts_audio` before the session is ready
  (`SESSION_READY`) are now queued in arrival order and replayed once it is,
  instead of being dropped — so a caller can start speaking during the cold-start
  handshake (e.g. an opening line) without losing audio. A barge-in (`interrupt`)
  or `close` before the session is ready discards the queued input. Pass
  `buffer_preinit_tts_audio=False` to restore the previous drop-with-warning
  behaviour.

## 0.6.8 - 2026-06-17

### Added
- Automated release pipeline: `ojin-client` is now built and published to PyPI
  from GitHub Actions whenever the `version` in `pyproject.toml` is bumped on
  `main`, using PyPI Trusted Publishing (OIDC — no stored tokens). See
  [`.github/workflows/release.yml`](.github/workflows/release.yml).

### Changed
- Lint/type-check config: the `ruff` test-file ignores now cover nested test
  directories (`tests/stv`, `tests/integration`, …) and allow guarded lazy
  imports (`PLC0415`); `pyright` resolves imports from the project virtualenv
  and type-checks the shipped package only. The release gate runs `ruff` and
  `pytest` over the shipped package (`src`/`tests`); type-checking is advisory.
