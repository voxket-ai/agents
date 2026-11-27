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

import os
from contextlib import AsyncExitStack
from dataclasses import dataclass

import httpx2 as httpx

import voxketai
from livekit.agents import inference, stt, utils, vad
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from voxketai.resources.realtime import AsyncRealtimeConnection

from .log import logger
from .models import STTLanguages, STTModels

_max_session_duration = 10 * 60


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
            api_key=api_key,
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
