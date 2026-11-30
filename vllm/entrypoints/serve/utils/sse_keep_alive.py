# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSE keep-alive comments for idle streaming responses.

Reverse proxies and tunnels (Cloudflare Tunnel, NGINX ``proxy_read_timeout``,
AWS ALB, ...) can close a streaming connection when no bytes are sent for a
while. That happens while a request is queued, during prefill, or in gaps
between tokens. ``with_sse_keep_alive`` wraps the final SSE generator and emits
a comment line (``": keep-alive\n\n"``) whenever it has been idle for
``interval`` seconds. Comments are ignored by SSE-compliant clients but still
count as bytes for proxy read-timeout logic.
"""

import asyncio
import math
import os
from collections.abc import AsyncGenerator
from typing import Any

import anyio

SSE_KEEP_ALIVE_COMMENT = ": keep-alive\n\n"
DEFAULT_SSE_KEEP_ALIVE_INTERVAL_S = 15.0


def get_sse_keep_alive_interval(
    raw_request: Any = None,
    default: float = DEFAULT_SSE_KEEP_ALIVE_INTERVAL_S,
) -> float:
    """Resolve the SSE keep-alive heartbeat interval in seconds.

    Precedence:
    1. ``VLLM_SSE_KEEPALIVE_INTERVAL_S`` (or ``VLLM_SSE_KEEP_ALIVE_INTERVAL``)
       environment variable when set (``<= 0`` disables heartbeats).
    2. ``raw_request.app.state.args.sse_keep_alive_interval`` when explicitly
       configured to a positive value (or negative / ``sse_keep_alive_disabled``
       to disable).
    3. ``default`` (``15.0`` seconds).
    """
    for env_name in ("VLLM_SSE_KEEPALIVE_INTERVAL_S", "VLLM_SSE_KEEP_ALIVE_INTERVAL"):
        env_val = os.environ.get(env_name)
        if env_val is not None and env_val.strip() != "":
            try:
                val = float(env_val)
            except ValueError:
                return 0.0
            return val if 0.0 < val < float("inf") else 0.0

    app = getattr(raw_request, "app", None)
    state = getattr(app, "state", None)
    args = getattr(state, "args", None)
    if args is not None:
        if getattr(args, "sse_keep_alive_disabled", False):
            return 0.0
        arg_val = getattr(args, "sse_keep_alive_interval", None)
        if arg_val is not None:
            try:
                val = float(arg_val)
            except (TypeError, ValueError):
                val = 0.0
            if 0.0 < val < float("inf"):
                return val
            if val < 0.0:
                return 0.0

    return default if 0.0 < default < float("inf") and math.isfinite(default) else 0.0


def with_sse_keep_alive(
    generator: AsyncGenerator[str, None],
    interval: float = DEFAULT_SSE_KEEP_ALIVE_INTERVAL_S,
) -> AsyncGenerator[str, None]:
    """Emit an SSE keep-alive comment when ``generator`` is idle.

    A non-positive or non-finite ``interval`` returns ``generator`` unchanged,
    so the disabled path has zero wrapper overhead. Otherwise a keep-alive
    comment is yielded whenever no chunk arrives within ``interval`` seconds.
    """
    if not 0 < interval < float("inf"):
        return generator
    return _keep_alive_stream(generator, interval)


async def _shield_wait(task: asyncio.Task[Any]) -> asyncio.CancelledError | None:
    interrupted: asyncio.CancelledError | None = None
    while not task.done():
        try:
            # asyncio.wait() does not forward caller cancellation to children.
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            interrupted = exc
    if not task.cancelled():
        task.exception()
    return interrupted


async def _keep_alive_stream(
    generator: AsyncGenerator[str, None],
    interval: float,
) -> AsyncGenerator[str, None]:
    loop = asyncio.get_running_loop()
    last_activity = loop.time()
    timer_handle: asyncio.TimerHandle | None = None
    current_waiter: asyncio.Future[bool] | None = None
    next_task: asyncio.Task[str] | None = asyncio.Task(
        anext(generator), loop=loop, eager_start=True
    )
    cleanup_task: asyncio.Task[None] | None = None

    def _on_timer() -> None:
        nonlocal timer_handle
        now = loop.time()
        remaining = (last_activity + interval) - now
        if remaining > 1e-6:
            timer_handle = loop.call_at(now + remaining, _on_timer)
            return
        timer_handle = None
        if current_waiter is not None and not current_waiter.done():
            current_waiter.set_result(False)

    async def _run_cleanup() -> None:
        if next_task is not None:
            await _shield_wait(next_task)
        close_task = loop.create_task(generator.aclose())
        await _shield_wait(close_task)

    def _ensure_cleanup() -> asyncio.Task[None]:
        nonlocal cleanup_task
        if cleanup_task is None:
            if timer_handle is not None:
                timer_handle.cancel()
            if next_task is not None and not next_task.done():
                next_task.cancel()
            cleanup_task = loop.create_task(_run_cleanup())
        return cleanup_task

    consumer_task = asyncio.current_task()

    def _on_consumer_done(_: asyncio.Task[Any]) -> None:
        _ensure_cleanup()

    if consumer_task is not None:
        consumer_task.add_done_callback(_on_consumer_done)

    try:
        while True:
            while not next_task.done():
                watched_task = next_task
                waiter = loop.create_future()

                def _on_task_done(
                    done_task: asyncio.Task[str],
                    w: asyncio.Future[bool] = waiter,
                    expected: asyncio.Task[str] = watched_task,
                ) -> None:
                    # Bind callback state per wait so an already-queued callback
                    # from a prior task can never resolve a newer wait future.
                    if done_task is expected and not w.done():
                        w.set_result(True)

                watched_task.add_done_callback(_on_task_done)
                current_waiter = waiter
                if watched_task.done():
                    if not waiter.done():
                        waiter.set_result(True)
                elif timer_handle is None:
                    timer_handle = loop.call_at(last_activity + interval, _on_timer)
                try:
                    ready = await waiter
                finally:
                    current_waiter = None
                    watched_task.remove_done_callback(_on_task_done)
                if not ready:
                    last_activity = loop.time()
                    yield SSE_KEEP_ALIVE_COMMENT
                    if consumer_task is not None and consumer_task.cancelling():
                        await asyncio.sleep(0)
                    last_activity = loop.time()
                    continue
                last_activity = loop.time()

            try:
                chunk = next_task.result()
            except StopAsyncIteration:
                next_task = None
                return
            except BaseException:
                next_task = None
                raise

            next_task = None
            yield chunk
            if consumer_task is not None and consumer_task.cancelling():
                await asyncio.sleep(0)
            last_activity = loop.time()
            next_task = asyncio.Task(anext(generator), loop=loop, eager_start=True)
    finally:
        if consumer_task is not None:
            consumer_task.remove_done_callback(_on_consumer_done)
        # Starlette StreamingResponse cancels an AnyIO scope on client
        # disconnect. Shield cleanup so the in-flight anext() task and
        # upstream generator.aclose() complete their engine abort.
        with anyio.CancelScope(shield=True):
            interrupted = await _shield_wait(_ensure_cleanup())
            if interrupted is not None:
                raise interrupted
