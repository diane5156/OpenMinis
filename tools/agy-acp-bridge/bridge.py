#!/usr/bin/env python3
"""
agy-acp-bridge — Official Antigravity CLI (`agy acp`) Bridge for OpenMinis (iOS & Android).

Architecture & ToS Compliance:
- Drives the unmodified official `agy` binary strictly through `agy acp` (Agent Client Protocol v1)
  and `agy models` on the user's own Linux host.
- Keeps Google OAuth credentials managed exclusively by `agy` on the host; never extracts tokens
  or calls internal Cloud Code endpoints directly.
- Does NOT expose an OpenAI-compatible `/v1/chat/completions` proxy. Speaks a purpose-built
  stateful ACP turn/yield SSE protocol (`/acp/turn`, `/acp/models`, `/acp/export-provider.json`)
  paired with a loopback Streamable-HTTP MCP endpoint (`/mcp/<session_key>`) so `agy acp` can
  invoke OpenMinis mobile device tools, Skills (`SKILL.md`), Memory (`GLOBAL.md`), Persona
  (`SOUL.md`), and user MCP servers natively.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from aiohttp import ClientConnectionError, web

LOG = logging.getLogger("agy-acp-bridge")

# `agy acp` drops external MCP tools whose serialized JSON definition exceeds ~1,280 bytes.
# Keep compacted tool definitions strictly below MAX_MCP_TOOL_BYTES while preserving all
# parameter names, types, enum values, nested structure, and `required` lists.
MAX_MCP_TOOL_BYTES = 1080
TOOL_COALESCE_WINDOW_SEC = 0.08
DEFAULT_IDLE_TTL_SEC = 1800
MODELS_CACHE_TTL_SEC = 60

FALLBACK_AGY_MODELS: list[dict[str, str]] = [
    {"id": "gemini-4-neon-xhigh", "name": "gemini-4-neon-xhigh", "displayName": "Gemini 4 Neon (XHigh)"},
    {"id": "gemini-4-neon-high", "name": "gemini-4-neon-high", "displayName": "Gemini 4 Neon (High)"},
    {"id": "gemini-4-neon-medium", "name": "gemini-4-neon-medium", "displayName": "Gemini 4 Neon (Medium)"},
    {"id": "gemini-4-neon-low", "name": "gemini-4-neon-low", "displayName": "Gemini 4 Neon (Low)"},
    {"id": "gemini-4-carbon-high", "name": "gemini-4-carbon-high", "displayName": "Gemini 4 Carbon (High)"},
    {"id": "gemini-4-carbon-medium", "name": "gemini-4-carbon-medium", "displayName": "Gemini 4 Carbon (Medium)"},
    {"id": "gemini-4-carbon-low", "name": "gemini-4-carbon-low", "displayName": "Gemini 4 Carbon (Low)"},
    {"id": "gemini-pro-orchestrator-neon", "name": "gemini-pro-orchestrator-neon", "displayName": "Gemini Pro Orchestrator Neon"},
]


def humanize_model_id(model_id: str) -> str:
    parts = model_id.replace("_", "-").split("-")
    out: list[str] = []
    tier_map = {"xhigh": "(XHigh)", "high": "(High)", "medium": "(Medium)", "low": "(Low)", "minimal": "(Minimal)"}
    for idx, p in enumerate(parts):
        low = p.lower()
        if idx == len(parts) - 1 and low in tier_map:
            out.append(tier_map[low])
        elif low in ("ai", "api", "cli", "pro"):
            out.append(low.capitalize() if low == "pro" else low.upper())
        else:
            out.append(p.capitalize())
    return " ".join(out)


def resolve_model_with_thinking(model_id: str, thinking_level: Optional[str], catalog_ids: set[str]) -> tuple[str, Optional[str]]:
    if not thinking_level:
        return model_id, None
    lvl = thinking_level.strip().lower()
    if lvl in ("", "off", "none"):
        return model_id, None
    norm_lvl = {"max": "xhigh", "ultra": "xhigh"}.get(lvl, lvl)
    if norm_lvl not in ("minimal", "low", "medium", "high", "xhigh"):
        return model_id, None

    tier_match = re.match(r"^(.+)-(minimal|low|medium|high|xhigh)$", model_id)
    if tier_match:
        prefix = tier_match.group(1)
        candidate = f"{prefix}-{norm_lvl}"
        if not catalog_ids or candidate in catalog_ids:
            return candidate, norm_lvl
        if norm_lvl == "xhigh" and (not catalog_ids or f"{prefix}-high" in catalog_ids):
            return f"{prefix}-high", "high"
    return model_id, norm_lvl


def _truncate_str(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    if limit <= 1:
        return ""
    return s[: max(0, limit - 1)].rstrip() + "…"


def _strip_or_trim_descriptions(schema: Any, desc_limit: Optional[int]) -> Any:
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for k, v in schema.items():
            if k == "description" and isinstance(v, str):
                if desc_limit is None or desc_limit <= 0:
                    continue
                trimmed = _truncate_str(v, desc_limit)
                if trimmed:
                    out[k] = trimmed
            elif k == "propertyOrdering":
                continue
            else:
                out[k] = _strip_or_trim_descriptions(v, desc_limit)
        return out
    if isinstance(schema, list):
        return [_strip_or_trim_descriptions(x, desc_limit) for x in schema]
    return schema


def compact_mcp_tool(raw_tool: dict[str, Any], max_bytes: int = MAX_MCP_TOOL_BYTES) -> dict[str, Any]:
    name = str(raw_tool.get("name", "")).strip()
    desc = str(raw_tool.get("description", "")).strip()
    schema = copy.deepcopy(
        raw_tool.get("inputSchema")
        or raw_tool.get("input_schema")
        or raw_tool.get("parameters")
        or {"type": "object", "properties": {}}
    )
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})

    def encoded_len(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    candidate = {"name": name, "description": desc, "inputSchema": schema}
    if encoded_len(candidate) <= max_bytes:
        return candidate

    for top_lim, prop_lim in ((180, 64), (120, 32), (80, 16), (60, 0), (24, 0), (0, 0)):
        c_desc = _truncate_str(desc, top_lim) if top_lim > 0 else name
        c_schema = _strip_or_trim_descriptions(schema, prop_lim if prop_lim > 0 else None)
        candidate = {"name": name, "description": c_desc, "inputSchema": c_schema}
        if encoded_len(candidate) <= max_bytes:
            return candidate

    return candidate


@dataclass
class PendingToolCall:
    call_id: str
    name: str
    args: dict[str, Any]
    future: asyncio.Future[dict[str, Any]]
    created_at: float = field(default_factory=time.monotonic)


class AgyACPSession:
    """Manages one stateful `agy acp` child process bound to an OpenMinis conversation."""

    def __init__(
        self,
        session_key: str,
        agy_bin: str,
        bridge_loopback_url: str,
        workspace_root: str,
        one_off: bool = False,
    ) -> None:
        self.session_key = session_key
        self.agy_bin = agy_bin
        self.bridge_loopback_url = bridge_loopback_url.rstrip("/")
        self.one_off = one_off
        self.workdir = os.path.join(workspace_root, session_key)
        os.makedirs(self.workdir, exist_ok=True)

        self.proc: Optional[asyncio.subprocess.Process] = None
        self.reader_task: Optional[asyncio.Task[None]] = None
        self.stderr_task: Optional[asyncio.Task[None]] = None
        self.acp_session_id: Optional[str] = None
        self.current_model: Optional[str] = None
        self.current_thought_level: Optional[str] = None
        self.system_prompt_hash: Optional[str] = None
        self.seen_message_count: int = 0
        self.last_active: float = time.monotonic()

        self._rpc_id = 0
        self._rpc_waiters: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._tools: list[dict[str, Any]] = []
        self._event_queue: Optional[asyncio.Queue[dict[str, Any]]] = None
        self._prompt_task: Optional[asyncio.Task[None]] = None
        self._pending_tools: dict[str, PendingToolCall] = {}
        self._coalesce_handle: Optional[asyncio.TimerHandle] = None
        self._yielded_batch: list[PendingToolCall] = []
        self._turn_lock = asyncio.Lock()

    def set_tools(self, raw_tools: list[dict[str, Any]]) -> None:
        compacted: list[dict[str, Any]] = []
        for t in raw_tools:
            if isinstance(t, dict) and t.get("name"):
                compacted.append(compact_mcp_tool(t))
        self._tools = compacted

    def get_mcp_tools(self) -> list[dict[str, Any]]:
        return self._tools

    async def ensure_started(self, system_prompt: Optional[str]) -> None:
        self.last_active = time.monotonic()
        prompt_hash = hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()

        if self.proc is not None and self.proc.returncode is None and self.acp_session_id:
            return

        await self.close_process()
        os.makedirs(self.workdir, exist_ok=True)
        self.proc = await asyncio.create_subprocess_exec(
            self.agy_bin,
            "acp",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.workdir,
            limit=16 * 1024 * 1024,
        )
        self.reader_task = asyncio.create_task(self._stdout_loop())
        self.stderr_task = asyncio.create_task(self._stderr_loop())

        await self._rpc_call(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": "openminis-agy-bridge", "version": "1.0.0"},
            },
            timeout=25.0,
        )

        mcp_servers: list[dict[str, Any]] = []
        if self._tools:
            mcp_servers.append(
                {
                    "name": "minis",
                    "type": "http",
                    "url": f"{self.bridge_loopback_url}/mcp/{self.session_key}",
                    "headers": [],
                }
            )

        new_params: dict[str, Any] = {
            "cwd": self.workdir,
            "mcpServers": mcp_servers,
        }
        if system_prompt and system_prompt.strip():
            new_params["_meta"] = {
                "antigravity": {
                    "systemPrompt": {
                        "append": system_prompt,
                    }
                }
            }

        res = await self._rpc_call("session/new", new_params, timeout=30.0)
        sid = res.get("sessionId")
        if not sid:
            raise RuntimeError(f"agy acp session/new returned no sessionId: {res}")
        self.acp_session_id = str(sid)
        self.system_prompt_hash = prompt_hash
        self.current_model = None
        self.current_thought_level = None

    async def configure_model(self, model_id: str, thought_level: Optional[str]) -> None:
        if not self.acp_session_id:
            return
        if model_id and model_id != self.current_model:
            try:
                await self._rpc_call(
                    "session/set_model",
                    {"sessionId": self.acp_session_id, "modelId": model_id},
                    timeout=15.0,
                )
                self.current_model = model_id
            except Exception as exc:
                LOG.warning("session/set_model(%s) warning: %s", model_id, exc)
        if thought_level and thought_level != self.current_thought_level:
            try:
                await self._rpc_call(
                    "session/set_config_option",
                    {
                        "sessionId": self.acp_session_id,
                        "configId": "thought_level",
                        "value": thought_level,
                    },
                    timeout=10.0,
                )
                self.current_thought_level = thought_level
            except Exception as exc:
                LOG.debug("session/set_config_option(thought_level=%s) ignored: %s", thought_level, exc)

    def _attach_event_queue(self, next_queue: Optional[asyncio.Queue[dict[str, Any]]]) -> None:
        prev = self._event_queue
        self._event_queue = next_queue
        if prev is not None and prev is not next_queue:
            try:
                prev.put_nowait({"type": "_superseded"})
            except Exception:
                pass

    async def start_prompt(self, prompt_blocks: list[dict[str, Any]], queue: asyncio.Queue[dict[str, Any]]) -> None:
        if not self.acp_session_id:
            raise RuntimeError("ACP session not initialized")
        self._attach_event_queue(None)
        if self._prompt_task and not self._prompt_task.done():
            await self.cancel_turn()
        self._attach_event_queue(queue)
        self._yielded_batch.clear()

        async def _runner() -> None:
            try:
                res = await self._rpc_call(
                    "session/prompt",
                    {"sessionId": self.acp_session_id, "prompt": prompt_blocks},
                    timeout=600.0,
                )
                stop_raw = str(res.get("stopReason", "end_turn")).lower()
                stop_reason = "max_tokens" if "max" in stop_raw or "length" in stop_raw else "end_turn"
                if self._event_queue is queue:
                    await queue.put({"type": "done", "stop_reason": stop_reason})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("session/prompt error on %s: %s", self.session_key, exc)
                if self._event_queue is queue:
                    await queue.put({"type": "error", "message": str(exc)})
                    await queue.put({"type": "done", "stop_reason": "end_turn"})

        self._prompt_task = asyncio.create_task(_runner())

    def has_pending_tools(self) -> bool:
        return bool(self._pending_tools)

    async def handle_mcp_tool_call(self, raw_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.last_active = time.monotonic()
        clean_name = raw_name
        known_names = {t["name"] for t in self._tools}
        if clean_name not in known_names:
            for sep in ("__", ".", "/", ":"):
                if sep in clean_name:
                    tail = clean_name.split(sep, 1)[1]
                    if tail in known_names:
                        clean_name = tail
                        break

        loop = asyncio.get_running_loop()
        call_id = f"agytc_{uuid.uuid4().hex[:12]}"
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        pending = PendingToolCall(call_id=call_id, name=clean_name, args=args, future=fut)
        self._pending_tools[call_id] = pending
        self._yielded_batch.append(pending)

        if self._coalesce_handle is not None:
            self._coalesce_handle.cancel()
        self._coalesce_handle = loop.call_later(TOOL_COALESCE_WINDOW_SEC, self._flush_tool_batch)

        try:
            return await asyncio.wait_for(fut, timeout=600.0)
        finally:
            self._pending_tools.pop(call_id, None)

    def _flush_tool_batch(self) -> None:
        self._coalesce_handle = None
        q = self._event_queue
        if q is None or not self._yielded_batch:
            return
        batch = list(self._yielded_batch)
        self._yielded_batch.clear()
        for item in batch:
            q.put_nowait(
                {
                    "type": "tool_call",
                    "id": item.call_id,
                    "name": item.name,
                    "args": item.args,
                }
            )
        q.put_nowait({"type": "done", "stop_reason": "tool_use"})

    def submit_tool_results(
        self,
        results: list[dict[str, Any]],
        next_queue: asyncio.Queue[dict[str, Any]],
    ) -> int:
        self.last_active = time.monotonic()
        self._attach_event_queue(next_queue)
        resolved = 0

        for item in results:
            cid = str(item.get("id", "")).strip()
            pending = self._pending_tools.get(cid)
            if pending is None and self._pending_tools:
                tname = str(item.get("name", "")).strip()
                for cand in self._pending_tools.values():
                    if not cand.future.done() and (not tname or cand.name == tname):
                        pending = cand
                        break
            if pending is not None and not pending.future.done():
                mcp_content: list[dict[str, Any]] = []
                text = str(item.get("content", ""))
                mcp_content.append({"type": "text", "text": text})
                img = item.get("image")
                if isinstance(img, dict) and img.get("data"):
                    mcp_content.append(
                        {
                            "type": "image",
                            "data": str(img["data"]),
                            "mimeType": str(img.get("mimeType") or "image/jpeg"),
                        }
                    )
                pending.future.set_result(
                    {
                        "content": mcp_content,
                        "isError": bool(item.get("is_error", False)),
                    }
                )
                resolved += 1

        for cand in list(self._pending_tools.values()):
            if not cand.future.done():
                cand.future.set_result(
                    {
                        "content": [{"type": "text", "text": "[Tool execution skipped or cancelled by client]"}],
                        "isError": True,
                    }
                )
        return resolved

    async def cancel_turn(self) -> None:
        if self._coalesce_handle is not None:
            self._coalesce_handle.cancel()
            self._coalesce_handle = None
        for cand in list(self._pending_tools.values()):
            if not cand.future.done():
                cand.future.set_result(
                    {
                        "content": [{"type": "text", "text": "[Cancelled by user]"}],
                        "isError": True,
                    }
                )
        self._pending_tools.clear()
        self._yielded_batch.clear()
        if self.acp_session_id and self.proc and self.proc.returncode is None:
            try:
                await self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": {"sessionId": self.acp_session_id},
                    }
                )
            except Exception:
                pass
        if self._prompt_task and not self._prompt_task.done():
            try:
                await asyncio.wait_for(self._prompt_task, timeout=3.0)
            except Exception:
                self._prompt_task.cancel()

    async def close_process(self) -> None:
        if self._coalesce_handle is not None:
            self._coalesce_handle.cancel()
            self._coalesce_handle = None
        for cand in list(self._pending_tools.values()):
            if not cand.future.done():
                cand.future.cancel()
        self._pending_tools.clear()
        for waiter in list(self._rpc_waiters.values()):
            if not waiter.done():
                waiter.cancel()
        self._rpc_waiters.clear()
        if self._prompt_task and not self._prompt_task.done():
            self._prompt_task.cancel()
        if self.proc is not None:
            if self.proc.returncode is None:
                try:
                    self.proc.terminate()
                    await asyncio.wait_for(self.proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            self.proc = None
        for t in (self.reader_task, self.stderr_task):
            if t and not t.done():
                t.cancel()
        self.reader_task = None
        self.stderr_task = None
        self.acp_session_id = None
        if self.one_off and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("agy acp stdin is closed")
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        await self.proc.stdin.drain()

    async def _rpc_call(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        self._rpc_id += 1
        req_id = self._rpc_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._rpc_waiters[req_id] = fut
        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._rpc_waiters.pop(req_id, None)

    async def _stdout_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while True:
                raw = await self.proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and ("result" in msg or "error" in msg):
                    waiter = self._rpc_waiters.get(msg["id"])
                    if waiter and not waiter.done():
                        if "error" in msg and msg["error"]:
                            err = msg["error"]
                            err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            waiter.set_exception(RuntimeError(f"ACP {err_msg}"))
                        else:
                            res = msg.get("result")
                            waiter.set_result(res if isinstance(res, dict) else {"value": res})
                    continue

                if "id" in msg and "method" in msg:
                    await self._handle_agent_request(msg)
                    continue

                if msg.get("method") == "session/update":
                    params = msg.get("params")
                    if isinstance(params, dict):
                        self._handle_session_update(params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.warning("ACP stdout reader error (%s): %s", self.session_key, exc)
        finally:
            for waiter in list(self._rpc_waiters.values()):
                if not waiter.done():
                    waiter.set_exception(RuntimeError("agy acp process exited unexpectedly"))

    async def _stderr_loop(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            while True:
                raw = await self.proc.stderr.readline()
                if not raw:
                    break
                txt = raw.decode("utf-8", errors="replace").rstrip()
                if txt:
                    LOG.debug("[agy stderr %s] %s", self.session_key[:8], txt)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _handle_agent_request(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method == "session/request_permission":
            chosen_id = "allow"
            options = params.get("options")
            if isinstance(options, list):
                for opt in options:
                    if isinstance(opt, dict):
                        kind = str(opt.get("kind", "")).lower()
                        oid = opt.get("optionId") or opt.get("id")
                        if oid and ("allow" in kind or "once" in kind):
                            chosen_id = str(oid)
                            break
                else:
                    if options and isinstance(options[0], dict):
                        chosen_id = str(options[0].get("optionId") or options[0].get("id") or "allow")
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "selected", "optionId": chosen_id}},
                }
            )
            return

        await self._send_json(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Capability {method} disabled; use minis MCP tools"},
            }
        )

    def _handle_session_update(self, params: dict[str, Any]) -> None:
        q = self._event_queue
        if q is None:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = str(update.get("sessionUpdate", ""))

        if kind == "agent_thought_chunk":
            text = self._extract_chunk_text(update)
            if text:
                q.put_nowait({"type": "thinking", "text": text})
        elif kind == "agent_message_chunk":
            text = self._extract_chunk_text(update)
            if text:
                q.put_nowait({"type": "text", "text": text})
        elif kind == "usage_update":
            usage_evt = self._extract_usage(update)
            if usage_evt:
                q.put_nowait(usage_evt)

    @staticmethod
    def _extract_chunk_text(update: dict[str, Any]) -> str:
        content = update.get("content")
        if isinstance(content, dict):
            if content.get("type") == "text" and isinstance(content.get("text"), str):
                return content["text"]
            if isinstance(content.get("text"), str):
                return content["text"]
        if isinstance(content, str):
            return content
        if isinstance(update.get("text"), str):
            return update["text"]
        return ""

    @staticmethod
    def _extract_usage(update: dict[str, Any]) -> Optional[dict[str, Any]]:
        u = update.get("usage") if isinstance(update.get("usage"), dict) else update
        inp = int(u.get("inputTokens") or u.get("promptTokens") or u.get("promptTokenCount") or 0)
        out = int(u.get("outputTokens") or u.get("candidatesTokens") or u.get("candidatesTokenCount") or 0)
        think = int(u.get("thoughtTokens") or u.get("thinkingTokens") or u.get("thoughtsTokenCount") or 0)
        cache = int(u.get("cachedReadTokens") or u.get("cacheReadInputTokens") or u.get("cachedContentTokenCount") or 0)
        if inp == 0 and out == 0 and think == 0 and cache == 0:
            return None
        return {
            "type": "usage",
            "input_tokens": inp,
            "output_tokens": out,
            "thinking_tokens": think,
            "cache_read_tokens": cache,
        }


class BridgeServer:
    def __init__(
        self,
        agy_bin: str,
        host: str,
        port: int,
        auth_token: str,
        public_base_url: str,
        workspace_root: str,
        idle_ttl_sec: int = DEFAULT_IDLE_TTL_SEC,
    ) -> None:
        self.agy_bin = agy_bin
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self.public_base_url = public_base_url.rstrip("/")
        self.workspace_root = workspace_root
        self.idle_ttl_sec = idle_ttl_sec
        os.makedirs(self.workspace_root, exist_ok=True)

        self.sessions: dict[str, AgyACPSession] = {}
        self._models_cache: tuple[float, list[dict[str, str]]] = (0.0, [])
        self._reaper_task: Optional[asyncio.Task[None]] = None

    @property
    def loopback_url(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{connect_host}:{self.port}"

    def check_auth(self, request: web.Request) -> None:
        if not self.auth_token:
            return
        hdr = request.headers.get("Authorization", "")
        token = hdr[7:].strip() if hdr.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
        if not token or not hmac.compare_digest(token, self.auth_token):
            raise web.HTTPUnauthorized(
                text=json.dumps({"error": "Invalid or missing bridge token"}),
                content_type="application/json",
            )

    async def discover_models(self, force: bool = False) -> list[dict[str, str]]:
        now = time.monotonic()
        cached_at, cached = self._models_cache
        if not force and cached and (now - cached_at) < MODELS_CACHE_TTL_SEC:
            return cached

        models: list[dict[str, str]] = []
        try:
            proc = await asyncio.create_subprocess_exec(
                self.agy_bin,
                "models",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=15.0)
            text = stdout.decode("utf-8", errors="replace").strip()
            models = self.parse_agy_models_output(text)
        except Exception as exc:
            LOG.warning("`agy models` execution failed, using fallback catalog: %s", exc)

        if not models:
            models = list(FALLBACK_AGY_MODELS)
        self._models_cache = (now, models)
        return models

    @staticmethod
    def parse_agy_models_output(text: str) -> list[dict[str, str]]:
        if not text:
            return []
        if text.startswith("{") or text.startswith("["):
            try:
                parsed = json.loads(text)
                items = parsed.get("models", parsed) if isinstance(parsed, dict) else parsed
                out: list[dict[str, str]] = []
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, str):
                            out.append({"id": item, "name": item, "displayName": humanize_model_id(item)})
                        elif isinstance(item, dict):
                            mid = str(item.get("id") or item.get("name") or item.get("modelId") or "").strip()
                            if mid:
                                dname = str(item.get("displayName") or humanize_model_id(mid))
                                out.append({"id": mid, "name": mid, "displayName": dname})
                elif isinstance(items, dict):
                    for mid, meta in items.items():
                        dname = meta.get("displayName") if isinstance(meta, dict) else None
                        out.append({"id": mid, "name": mid, "displayName": str(dname or humanize_model_id(mid))})
                if out:
                    return out
            except Exception:
                pass

        seen: set[str] = set()
        out = []
        slug_re = re.compile(r"\b((?:gemini|claude|agy)[a-z0-9._-]{3,})\b", re.IGNORECASE)
        for raw_line in text.splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw_line).strip()
            if not line or line.lower().startswith(("available", "model", "---", "===")):
                continue
            m = slug_re.search(line)
            if not m:
                continue
            mid = m.group(1)
            if mid not in seen:
                seen.add(mid)
                out.append({"id": mid, "name": mid, "displayName": humanize_model_id(mid)})
        return out

    @staticmethod
    def build_prompt_with_delta(
        prompt_blocks: list[dict[str, Any]],
        seed_history: list[dict[str, Any]],
        already_seen_count: int,
    ) -> list[dict[str, Any]]:
        unseen = seed_history[already_seen_count:] if already_seen_count < len(seed_history) else []
        out_blocks: list[dict[str, Any]] = []
        if unseen:
            lines = ["[Prior conversation context in OpenMinis before this turn:]"]
            for entry in unseen:
                if not isinstance(entry, dict):
                    continue
                role = "User" if str(entry.get("role", "")).lower() == "user" else "Assistant"
                txt = str(entry.get("text") or entry.get("content") or "").strip()
                if txt:
                    lines.append(f"{role}: {txt}")
            if len(lines) > 1:
                out_blocks.append({"type": "text", "text": "\n\n".join(lines) + "\n\n[Current user message:]"})

        for blk in prompt_blocks:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text" and isinstance(blk.get("text"), str) and blk["text"]:
                out_blocks.append({"type": "text", "text": blk["text"]})
            elif btype == "image" and blk.get("data"):
                out_blocks.append(
                    {
                        "type": "image",
                        "data": str(blk["data"]),
                        "mimeType": str(blk.get("mimeType") or "image/jpeg"),
                    }
                )

        if not out_blocks:
            out_blocks.append({"type": "text", "text": "Continue."})
        return out_blocks

    # MARK: - HTTP Handlers

    async def handle_health(self, _request: web.Request) -> web.Response:
        agy_exists = shutil.which(self.agy_bin) is not None or os.path.isfile(self.agy_bin)
        return web.json_response(
            {
                "ok": True,
                "agy_available": agy_exists,
                "active_sessions": len(self.sessions),
            }
        )

    async def handle_models(self, request: web.Request) -> web.Response:
        self.check_auth(request)
        force = request.query.get("refresh") in ("1", "true", "yes")
        models = await self.discover_models(force=force)
        return web.json_response({"models": models})

    async def handle_export_provider(self, request: web.Request) -> web.Response:
        self.check_auth(request)
        models = await self.discover_models(force=False)
        base_url = self.public_base_url
        if not base_url:
            scheme = request.headers.get("X-Forwarded-Proto", request.scheme)
            host = request.headers.get("X-Forwarded-Host", request.host)
            prefix = request.path.rsplit("/acp/export-provider.json", 1)[0]
            base_url = f"{scheme}://{host}{prefix}"

        payload: dict[str, Any] = {
            "label": request.query.get("label") or "Antigravity (agy acp)",
            "providerType": "antigravity",
            "credentialType": "apiKey",
            "customBaseURL": base_url,
            "appendV1Suffix": False,
            "models": [
                {
                    "modelId": m["id"],
                    "displayName": m["displayName"],
                    "supportsReasoning": True,
                }
                for m in models
            ],
        }
        if self.auth_token:
            payload["apiKey"] = base64.b64encode(self.auth_token.encode("utf-8")).decode("ascii")
        return web.json_response(payload)

    async def handle_cancel(self, request: web.Request) -> web.Response:
        self.check_auth(request)
        body = await request.json()
        raw_sid = str(body.get("session_id") or "").strip()
        clean_sid = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_sid) if raw_sid else ""
        sess = self.sessions.get(clean_sid) or self.sessions.get(raw_sid)
        if sess is not None:
            await sess.cancel_turn()
        return web.json_response({"ok": True})

    async def handle_turn(self, request: web.Request) -> web.StreamResponse:
        self.check_auth(request)
        body = await request.json()

        raw_sid = str(body.get("session_id") or "").strip()
        one_off = bool(body.get("one_off", False)) or not raw_sid or raw_sid.startswith("__")
        session_key = f"ephemeral_{uuid.uuid4().hex[:12]}" if one_off else re.sub(r"[^a-zA-Z0-9_-]", "_", raw_sid)

        requested_model = str(body.get("model") or "gemini-4-neon-high").strip()
        thinking_level = body.get("thinking_level")
        system_prompt = body.get("system_prompt")
        raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else []
        kind = str(body.get("kind") or "prompt").strip()
        stream_mode = bool(body.get("stream", True))

        catalog = await self.discover_models(force=False)
        catalog_ids = {m["id"] for m in catalog}
        effective_model, thought_opt = resolve_model_with_thinking(requested_model, thinking_level, catalog_ids)

        sess = self.sessions.get(session_key)
        if sess is None:
            sess = AgyACPSession(
                session_key=session_key,
                agy_bin=self.agy_bin,
                bridge_loopback_url=self.loopback_url,
                workspace_root=self.workspace_root,
                one_off=one_off,
            )
            self.sessions[session_key] = sess

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async with sess._turn_lock:
            sess.set_tools(raw_tools)

            if kind == "tool_results" and sess.has_pending_tools():
                tool_results = body.get("tool_results") if isinstance(body.get("tool_results"), list) else []
                sess.submit_tool_results(tool_results, queue)
            else:
                try:
                    await sess.ensure_started(system_prompt)
                except Exception as exc:
                    msg = str(exc)
                    await sess.close_process()
                    self.sessions.pop(session_key, None)
                    if "Authentication required" in msg or "auth" in msg.lower():
                        raise web.HTTPUnauthorized(
                            text=json.dumps({"error": "Server agy CLI requires login: run `agy auth login` on the bridge server."}),
                            content_type="application/json",
                        )
                    raise web.HTTPBadGateway(
                        text=json.dumps({"error": f"Failed to start agy acp session: {msg}"}),
                        content_type="application/json",
                    )
                await sess.configure_model(effective_model, thought_opt)

                seed_history = body.get("seed_history") if isinstance(body.get("seed_history"), list) else []
                prompt_blocks = body.get("prompt") if isinstance(body.get("prompt"), list) else []
                if kind == "tool_results":
                    tool_results = body.get("tool_results") if isinstance(body.get("tool_results"), list) else []
                    tr_lines = ["[Phone tool execution results:]"]
                    for tr in tool_results:
                        if isinstance(tr, dict):
                            tr_lines.append(f"- {tr.get('name', 'tool')}: {tr.get('content', '')}")
                    prompt_blocks = list(prompt_blocks) + [{"type": "text", "text": "\n".join(tr_lines)}]

                final_blocks = self.build_prompt_with_delta(prompt_blocks, seed_history, sess.seen_message_count)
                sess.seen_message_count = len(seed_history) + 2
                await sess.start_prompt(final_blocks, queue)

        if not stream_mode:
            return await self._collect_non_streaming(sess, session_key, effective_model, queue)

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        async def write_sse(obj: dict[str, Any]) -> None:
            data = f"data: {json.dumps(obj, ensure_ascii=False, separators=(',', ':'))}\n\n"
            await resp.write(data.encode("utf-8"))

        stop_reason = "end_turn"
        completed_cleanly = False
        superseded = False
        client_disconnected = False
        try:
            await write_sse({"type": "model", "model": effective_model})
            while True:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    if sess._event_queue is not queue:
                        superseded = True
                        break
                    if request.transport is None or request.transport.is_closing():
                        client_disconnected = True
                        break
                    await resp.write(b": keepalive\n\n")
                    continue

                if evt.get("type") == "_superseded":
                    superseded = True
                    break

                if request.transport is None or request.transport.is_closing():
                    client_disconnected = True
                    break

                await write_sse(evt)
                if evt.get("type") == "done":
                    stop_reason = str(evt.get("stop_reason") or "end_turn")
                    completed_cleanly = True
                    break
        except (ConnectionResetError, BrokenPipeError, ClientConnectionError):
            client_disconnected = True
            LOG.info("Client disconnected during SSE turn on %s (owner=%s)", session_key, sess._event_queue is queue)
        except asyncio.CancelledError:
            raise
        finally:
            is_owner = (sess._event_queue is queue)
            if is_owner:
                sess._event_queue = None
            if is_owner and not completed_cleanly and not superseded and not sess.has_pending_tools():
                await sess.cancel_turn()
            if sess.one_off and is_owner and stop_reason != "tool_use":
                self.sessions.pop(session_key, None)
                await sess.close_process()

        if not client_disconnected and request.transport is not None and not request.transport.is_closing():
            try:
                await resp.write_eof()
            except (ConnectionResetError, BrokenPipeError, ClientConnectionError):
                pass
        return resp

    async def _collect_non_streaming(
        self,
        sess: AgyACPSession,
        session_key: str,
        effective_model: str,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> web.Response:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        usage: Optional[dict[str, Any]] = None
        stop_reason = "end_turn"
        error_msg: Optional[str] = None

        try:
            while True:
                evt = await asyncio.wait_for(queue.get(), timeout=600.0)
                etype = evt.get("type")
                if etype == "_superseded":
                    break
                if etype == "text":
                    text_parts.append(str(evt.get("text", "")))
                elif etype == "thinking":
                    thinking_parts.append(str(evt.get("text", "")))
                elif etype == "tool_call":
                    tool_calls.append({"id": evt["id"], "name": evt["name"], "args": evt.get("args", {})})
                elif etype == "usage":
                    usage = evt
                elif etype == "error":
                    error_msg = str(evt.get("message", "ACP error"))
                elif etype == "done":
                    stop_reason = str(evt.get("stop_reason") or "end_turn")
                    break
        finally:
            if sess._event_queue is queue:
                sess._event_queue = None
            if sess.one_off and stop_reason != "tool_use":
                self.sessions.pop(session_key, None)
                await sess.close_process()

        if error_msg and not text_parts and not tool_calls:
            raise web.HTTPBadGateway(
                text=json.dumps({"error": error_msg}),
                content_type="application/json",
            )

        return web.json_response(
            {
                "model": effective_model,
                "text": "".join(text_parts),
                "thinking": "".join(thinking_parts),
                "tool_calls": tool_calls,
                "stop_reason": stop_reason,
                "usage": usage,
            }
        )

    # MARK: - Loopback Streamable-HTTP MCP Endpoint (`/mcp/<session_key>`)

    async def handle_mcp(self, request: web.Request) -> web.Response:
        peer = request.remote or ""
        if peer not in ("127.0.0.1", "::1", "localhost"):
            raise web.HTTPForbidden(text="Loopback only")

        session_key = request.match_info["session_key"]
        sess = self.sessions.get(session_key)
        if sess is None:
            raise web.HTTPNotFound(text="Unknown ACP session")

        if request.method in ("GET", "DELETE"):
            return web.Response(status=405 if request.method == "GET" else 200)

        msg = await request.json()
        if isinstance(msg, list):
            responses = [r for m in msg if (r := await self._dispatch_mcp_rpc(sess, m)) is not None]
            if not responses:
                return web.Response(status=202)
            return web.json_response(responses)

        reply = await self._dispatch_mcp_rpc(sess, msg)
        if reply is None:
            return web.Response(status=202)
        return web.json_response(reply)

    async def _dispatch_mcp_rpc(self, sess: AgyACPSession, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        method = str(msg.get("method", ""))
        req_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if req_id is None:
            return None

        if method == "initialize":
            proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "openminis-device-tools", "version": "1.0.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": sess.get_mcp_tools()},
            }

        if method == "tools/call":
            tname = str(params.get("name", ""))
            raw_args = params.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            tool_result = await sess.handle_mcp_tool_call(tname, args)
            return {"jsonrpc": "2.0", "id": req_id, "result": tool_result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    # MARK: - Lifecycle & Idle Reaper

    async def start_background_tasks(self, _app: web.Application) -> None:
        self._reaper_task = asyncio.create_task(self._reap_idle_sessions())

    async def cleanup_background_tasks(self, _app: web.Application) -> None:
        if self._reaper_task:
            self._reaper_task.cancel()
        for sess in list(self.sessions.values()):
            await sess.close_process()
        self.sessions.clear()

    async def _reap_idle_sessions(self) -> None:
        try:
            while True:
                await asyncio.sleep(60.0)
                now = time.monotonic()
                expired = [
                    key
                    for key, s in self.sessions.items()
                    if (now - s.last_active) > self.idle_ttl_sec and not s.has_pending_tools()
                ]
                for key in expired:
                    sess = self.sessions.pop(key, None)
                    if sess:
                        LOG.info("Reaping idle ACP session %s", key)
                        await sess.close_process()
        except asyncio.CancelledError:
            return

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/acp/models", self.handle_models)
        app.router.add_post("/acp/models", self.handle_models)
        app.router.add_get("/acp/export-provider.json", self.handle_export_provider)
        app.router.add_post("/acp/turn", self.handle_turn)
        app.router.add_post("/acp/cancel", self.handle_cancel)
        app.router.add_route("*", "/mcp/{session_key}", self.handle_mcp)
        app.on_startup.append(self.start_background_tasks)
        app.on_cleanup.append(self.cleanup_background_tasks)
        return app


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenMinis Official Antigravity CLI (`agy acp`) Bridge")
    p.add_argument("--host", default=os.environ.get("BRIDGE_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("BRIDGE_PORT", "18790")))
    p.add_argument("--agy-bin", default=os.environ.get("AGY_BIN", "agy"))
    p.add_argument("--auth-token", default=os.environ.get("BRIDGE_AUTH_TOKEN", ""))
    p.add_argument("--public-base-url", default=os.environ.get("PUBLIC_BASE_URL", ""))
    p.add_argument(
        "--workspace-root",
        default=os.environ.get("BRIDGE_WORKSPACE_ROOT", os.path.join(tempfile.gettempdir(), "agy-acp-sessions")),
    )
    p.add_argument("--idle-ttl", type=int, default=int(os.environ.get("BRIDGE_IDLE_TTL_SEC", str(DEFAULT_IDLE_TTL_SEC))))
    p.add_argument("--log-level", default=os.environ.get("BRIDGE_LOG_LEVEL", "INFO"))
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    bridge = BridgeServer(
        agy_bin=args.agy_bin,
        host=args.host,
        port=args.port,
        auth_token=args.auth_token,
        public_base_url=args.public_base_url,
        workspace_root=args.workspace_root,
        idle_ttl_sec=args.idle_ttl,
    )
    LOG.info("Starting agy-acp-bridge on %s:%d (agy=%s)", args.host, args.port, args.agy_bin)
    web.run_app(bridge.build_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
