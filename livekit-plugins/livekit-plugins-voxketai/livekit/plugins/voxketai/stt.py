# Copyright 2025 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Speech-to-Text implementation for Voxket.ai

This module provides an STT implementation that uses the Voxket.ai API.
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
import weakref
import httpx2 as httpx
import dataclasses
import voxketai
from livekit import rtc
from livekit.agents import APIConnectionError, LanguageCode, inference, stt, utils, vad
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr, DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.utils import is_given
from voxketai.exceptions import RealtimeSessionClosed
from voxketai.resources.realtime import AsyncRealtimeConnection
from voxketai.types.realtime import (
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    InputAudioBufferCommittedEvent,
    RealtimeErrorEvent,
)

from .log import logger
from .models import STTLanguages, STTModels

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
_max_session_duration = 10 * 60
_delta_transcript_interval = 0.5


@dataclass
class _STTOptions:
    model: STTModels
    language: STTLanguages
    detect_language: bool
    temperature: NotGivenOr[float] = NOT_GIVEN


class STT(stt.STT):
    def __init__(
        self,
        *,
        language: STTLanguages = "en-IN",
        detect_language: bool = False,
        model: STTModels = "megh",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        client: voxketai.AsyncVoxketAI | None = None,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript=False,
            )
        )
        if is_given(temperature):
            logger.warning(
                "temperature not supported for realtime transcriptions; ",
                "ignoring the provided value",
            )
            temperature = NOT_GIVEN

        self._vad = vad if is_given(vad) else inference.VAD(model="silero")
        self._api_key = api_key if is_given(api_key) else os.environ.get("VOXKET_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Voxket API Key is required."
                "Provide it directly or set VOXKET_API_KEY environment variable."
            )

        self._opts = _STTOptions(
            model=model, language=language, temperature=temperature, detect_language=detect_language
        )
        self._client = client or voxketai.AsyncVoxketAI(
            max_retries=0,
            api_key=self._api_key,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50,
                    max_keepalive_connections=50,
                    keepalive_expiry=120,
                ),
            ),
        )
        self._connection_stacks: dict[AsyncRealtimeConnection, AsyncExitStack] = {}
        self._streams = weakref.WeakSet[SpeechStream]()
        self._pool = utils.ConnectionPool[AsyncRealtimeConnection](
            max_session_duration=_max_session_duration,
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
        )

    async def _connect_ws(self, timeout: float) -> AsyncRealtimeConnection:
        stack = AsyncExitStack()

        try:
            connection = await stack.enter_async_context(
                self._client.realtime.connect(
                    model=self._opts.model,
                    language=None if self._opts.detect_language else self._opts.language,
                    handshake_timeout=timeout,
                )
            )
        except BaseException:
            await stack.aclose()
            raise

        self._connection_stacks[connection] = stack
        return connection

    async def _close_ws(self, ws: AsyncRealtimeConnection) -> None:
        stack = self._connection_stacks.pop(ws, None)

        if stack is not None:
            await stack.aclose()
        else:
            await ws.close()

    async def aclose(self) -> None:
        await self._pool.aclose()

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        detect_language: NotGivenOr[bool] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        resolved_model = model if is_given(model) else self._opts.model
        resolved_language = language if is_given(language) else self._opts.language
        resolved_detect_language = (
            detect_language if is_given(detect_language) else self._opts.detect_language
        )

        if is_given(temperature):
            logger.warning(
                "temperature is not supported for realtime transcriptions; ignoring it"
            )

        if not resolved_detect_language and not resolved_language:
            raise ValueError("language must be provided when detect_language=False")

        config_changed = (
            resolved_model != self._opts.model
            or resolved_language != self._opts.language
            or resolved_detect_language != self._opts.detect_language
        )

        self._opts = dataclasses.replace(
            self._opts,
            model=resolved_model,
            language=resolved_language,
            detect_language=resolved_detect_language,
            temperature=NOT_GIVEN,
        )

        if config_changed:
            self._pool.invalidate()
    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SpeechStream:
        opts = dataclasses.replace(self._opts)
        if is_given(language):
            opts.language = language
            opts.detect_language = False
        stream = SpeechStream(
            stt = self,
            pool = self._pool,
            conn_options=conn_options,
            opts = opts,
            vad_instance=self._vad
        )
        self._streams.add(stream)
        return stream

class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        *,
        stt: STT,
        conn_options: APIConnectOptions,
        pool: utils.ConnectionPool[AsyncRealtimeConnection],
        opts: _STTOptions,
        vad_instance: vad.VAD | None = None,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._pool = pool
        self._opts = opts
        self._stt: STT = stt
        self._language = LanguageCode(opts.language)
        self._request_id = ""
        self._config_lock = asyncio.Lock()
        self._reconnect_event = asyncio.Event()
        self._ws: AsyncRealtimeConnection | None = None
        self._update_task: asyncio.Task[None] | None = None
        self._speaking = False
        self._vad = vad_instance
        self._audio_duration_by_ws: dict[AsyncRealtimeConnection, float] = {}

    async def aclose(self) -> None:
        if self._update_task is not None:
            await utils.aio.gracefully_cancel(self._update_task)
        await super().aclose()

    def _start_speaking(self) -> None:
        if self._speaking:
            return
        self._speaking = True
        self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))

    def _stop_speaking(
        self, *, end_time: float = 0.0, speech_end_time: float | None = None
    ) -> None:
        if not self._speaking:
            return
        self._speaking = False
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.END_OF_SPEECH,
                speech_end_time=speech_end_time,
                alternatives=[
                    stt.SpeechData(
                        language=LanguageCode(""),
                        text="",
                        end_time=end_time + self.start_time_offset,
                    )
                ]
                if end_time > 0
                else [],
            )
        )

    @utils.log_exceptions(logger=logger)
    async def _run(self) -> None:
        closing_ws = False
        # connection_audio_offset = 0.0

        @utils.log_exceptions(logger=logger)
        async def send_task(ws: AsyncRealtimeConnection, vad_stream: vad.VADStream | None) -> None:
            nonlocal closing_ws
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                samples_per_channel=SAMPLE_RATE // 20,
            )
            try:
                async for data in self._input_ch:
                    frames: list[rtc.AudioFrame] = []
                    if isinstance(data, rtc.AudioFrame):
                        if vad_stream is not None:
                            vad_stream.push_frame(data)
                        frames.extend(audio_bstream.write(data.data.tobytes()))
                    elif isinstance(data, self._FlushSentinel):
                        frames.extend(audio_bstream.flush())
                    for frame in frames:
                        await ws.send_audio(frame.data.tobytes())
                        self._audio_duration_by_ws[ws] = (
                            self._audio_duration_by_ws.get(ws, 0.0) + frame.duration
                        )
            except (ConnectionError, OSError) as e:
                if closing_ws:
                    return
                raise APIConnectionError(
                    "VoxketAI Realtime STT connection closed unexpectedly"
                ) from e
            finally:
                if vad_stream is not None:
                    vad_stream.end_input()
            closing_ws = True

        @utils.log_exceptions(logger=logger)
        async def vad_task(ws: AsyncRealtimeConnection, vad_stream: vad.VADStream) -> None:
            try:
                async for ev in vad_stream:
                    if ev.type == vad.VADEventType.START_OF_SPEECH:
                        self._start_speaking()
                    elif ev.type == vad.VADEventType.END_OF_SPEECH:
                        speech_end_time = None
                        if (input_started_at := self._input_ch.input_started_at) is not None:
                            speech_end_time = (
                                input_started_at
                                + self.start_time_offset
                                + ev.timestamp
                                - ev.silence_duration
                            )
                        self._stop_speaking(speech_end_time=speech_end_time)
                        await ws.commit()
            except (ConnectionError, OSError) as e:
                if closing_ws:
                    return
                raise APIConnectionError(
                    "VoxketAI Realtime STT connection closed unexpectedly"
                ) from e
            finally:
                await vad_stream.aclose()

        @utils.log_exceptions(logger=logger)
        async def recv_task(ws: AsyncRealtimeConnection) -> None:
            nonlocal closing_ws
            connected_at = time.monotonic()
            current_text = ""
            current_item_id = ""
            last_interim_at = 0.0
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            try:
                while True:
                    event = await monitor.receive()
                    if isinstance(event, RealtimeErrorEvent):
                        logger.error(
                            "Voxket realtime error: %s (code=%s)",
                            event.error.message,
                            event.error.code,
                        )
                        continue
                    elif isinstance(event, ConversationItemInputAudioTranscriptionDeltaEvent):
                        if event.item_id:
                            current_item_id = event.item_id
                        if event.delta:
                            current_text += event.delta
                            now = time.monotonic()
                            if now - last_interim_at > _delta_transcript_interval:
                                self._event_ch.send_nowait(
                                    stt.SpeechEvent(
                                        type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                                        request_id=current_item_id,
                                        alternatives=[
                                            stt.SpeechData(
                                                text=current_text, language=self._language
                                            )
                                        ],
                                    )
                                )
                                last_interim_at = time.monotonic()
                    elif isinstance(event, ConversationItemInputAudioTranscriptionCompletedEvent):
                        transcript = event.transcript
                        item_id = event.item_id
                        if transcript:
                            self._event_ch.send_nowait(
                                stt.SpeechEvent(
                                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                                    request_id=item_id,
                                    alternatives=[
                                        stt.SpeechData(text=transcript, language=self._language)
                                    ],
                                )
                            )
                        current_text = ""
                        current_item_id = ""
                        now = time.monotonic()
                        if now - connected_at > _max_session_duration:
                            logger.info("Resetting Voxket realtime STT session due to timeout")
                            self._pool.remove(ws)
                            self._reconnect_event.set()
                            return
                    if isinstance(
                        event,
                        (
                            ConversationItemInputAudioTranscriptionDeltaEvent,
                            ConversationItemInputAudioTranscriptionCompletedEvent,
                            InputAudioBufferCommittedEvent,
                        ),
                    ):
                        self._mark_provider_progress()
            except RealtimeSessionClosed as e:
                if closing_ws:
                    return

                raise APIConnectionError(
                    "VoxketAI Realtime STT connection closed unexpectedly"
                ) from e

        while True:
            closing_ws = False
            self._stop_speaking()
            async with self._pool.connection(timeout=self._conn_options.timeout) as ws:
                if self._pool.last_connection_reused:
                    async with self._config_lock:
                        await ws.update_session(
                            model=self._opts.model,
                            language=None if self._opts.detect_language else self._opts.language,
                        )
                self._report_connection_acquired(
                    self._pool.last_acquire_time, self._pool.last_connection_reused
                )
                # connection_audio_offset = self._audio_duration_by_ws.get(ws,0.0)
                self._input_ch.restart_provider_clock()
                self._ws = ws
                try:
                    async with self._config_lock:
                        await ws.update_session(
                            model=self._opts.model, language=self._opts.language
                        )
                except (ConnectionError, OSError) as e:
                    self._ws = None
                    raise APIConnectionError(
                        "VoxketAI Realtime STT connection closed unexpectedly"
                    ) from e
                vad_stream = self._vad.stream() if self._vad is not None else None
                tasks = [
                    asyncio.create_task(send_task(ws, vad_stream)),
                    asyncio.create_task(recv_task(ws)),
                ]
                if vad_stream is not None:
                    tasks.append(asyncio.create_task(vad_task(ws, vad_stream)))
                tasks_group = asyncio.gather(*tasks)
                wait_reconnect_task = asyncio.create_task(self._reconnect_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        (tasks_group, wait_reconnect_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        if task != wait_reconnect_task:
                            task.result()
                    if wait_reconnect_task not in done:
                        break
                    self._reconnect_event.clear()
                finally:
                    self._ws = None
                    await utils.aio.gracefully_cancel(*tasks, wait_reconnect_task)
                    tasks_group.cancel()
                    tasks_group.exception()
                    if vad_stream is not None:
                        await vad_stream.aclose()
