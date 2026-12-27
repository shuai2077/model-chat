#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本地 VibeThinker-3B 的 OpenAI 兼容服务，可直接接入 Agent Harness。

与 main.py 的 Transformers + CPU/GPU offload 路径相比，本模块使用仓库旁边
已有的 GGUF Q5_K_M 模型和 llama.cpp CUDA 后端：在当前 GTX 1050 Ti 4GB
机器上，模型加载由十几秒降到几秒，生成速度提升约一个数量级。

它处理 Agent Harness 真正会发送的请求：
  POST /v1/chat/completions   messages / tools / stream
  GET  /v1/models
  GET  /health

工具调用的设计
--------------
VibeThinker-3B 是推理模型，直接把 Qwen 的工具模板交给它时，容易在
<think> 中反复复述工具定义而不发出调用。本服务因此在有 tools 时走一个
受 JSON Schema 语法约束的“工具路由”步骤：
  1. 模型只在可用工具中选一个（或判断可直接回答），输出严格 JSON；
  2. 选择工具 -> 返回标准 OpenAI tool_calls chunk；
  3. 选择回答 -> 用原始完整对话流式生成 reasoning_content / content。
llama.cpp 的 GBNF 语法保证路由 JSON 一定可解析，工具名和参数不会跑偏。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llama_cpp import Llama, LlamaGrammar, StoppingCriteria, StoppingCriteriaList
from transformers import AutoTokenizer


# =============================================================================
# 常量
# =============================================================================

THINK_START = "<think>"
THINK_END = "</think>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS_TOKEN = "<|endoftext|>"
STOP_STRINGS = [IM_END, EOS_TOKEN]

DEFAULT_MODEL_PATH = os.environ.get(
    "VIBETHINKER_GGUF",
    r"F:\modelRepository\VibeThinker-3B.Q5_K_M.gguf",
)
DEFAULT_TOKENIZER_PATH = os.environ.get(
    "VIBETHINKER_TOKENIZER",
    r"F:\modelRepository\VibeThinker-3B",
)
DEFAULT_MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "vibethinker-3b-q5_k_m")


class RequestError(ValueError):
    """The request cannot be served as written (maps to HTTP 400)."""


# =============================================================================
# 流式 <think> 解析：只保留 reasoning_content 和最终 content
# =============================================================================


class ThinkSplitter:
    """Incremental parser for VibeThinker's <think>...</think> output."""

    _ANSWER_SPECIALS = (THINK_START, THINK_END, IM_START, IM_END, EOS_TOKEN)

    def __init__(self) -> None:
        self.state = "before_think"
        self.buffer = ""
        self.answer_buffer = ""
        self.reasoning_parts: List[str] = []
        self.content_parts: List[str] = []
        self.content_started = False

    def _emit_content(self, text: str) -> List[Tuple[str, str]]:
        if not text:
            return []
        if not self.content_started:
            text = text.lstrip()
            if not text:
                return []
            self.content_started = True
        self.content_parts.append(text)
        return [("content", text)]

    def _drain_answer(self, final: bool = False) -> List[Tuple[str, str]]:
        # Hold a short tail so a stray </think> or ChatML token split across
        # stream chunks is removed instead of leaking into the final answer.
        text = self.answer_buffer
        for special in self._ANSWER_SPECIALS:
            text = text.replace(special, "")
        hold = 0 if final else max(len(s) for s in self._ANSWER_SPECIALS) - 1
        if final:
            safe = text
            self.answer_buffer = ""
        elif len(text) > hold:
            safe = text[: len(text) - hold]
            self.answer_buffer = text[-hold:]
        else:
            # Keep the entire text until the next chunk: flushing it now would
            # defeat the holdback and let a tag split across chunks leak.
            safe = ""
            self.answer_buffer = text
        return self._emit_content(safe)

    def _emit_reasoning(self, text: str) -> List[Tuple[str, str]]:
        if not text:
            return []
        self.reasoning_parts.append(text)
        return [("reasoning", text)]

    def feed(self, text: str) -> List[Tuple[str, str]]:
        if not text:
            return []
        self.buffer += text
        out: List[Tuple[str, str]] = []
        start_len = len(THINK_START)
        end_len = len(THINK_END)

        while True:
            if self.state == "before_think":
                pos = self.buffer.find(THINK_START)
                if pos >= 0:
                    before = self.buffer[:pos]
                    if before.strip():
                        out.extend(self._emit_content(before))
                    self.buffer = self.buffer[pos + start_len :]
                    self.state = "thinking"
                    continue
                keep = start_len - 1
                if len(self.buffer) > keep:
                    safe = self.buffer[: len(self.buffer) - keep]
                    self.buffer = self.buffer[-keep:]
                    if safe.strip():
                        out.extend(self._emit_content(safe))
                break

            if self.state == "thinking":
                pos = self.buffer.find(THINK_END)
                if pos >= 0:
                    out.extend(self._emit_reasoning(self.buffer[:pos]))
                    self.buffer = self.buffer[pos + end_len :]
                    self.state = "answer"
                    continue
                keep = end_len - 1
                if len(self.buffer) > keep:
                    safe = self.buffer[: len(self.buffer) - keep]
                    self.buffer = self.buffer[-keep:]
                    out.extend(self._emit_reasoning(safe))
                break

            # answer
            self.answer_buffer += self.buffer
            self.buffer = ""
            out.extend(self._drain_answer(final=False))
            break

        return out

    def finish(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        if self.buffer:
            if self.state == "thinking":
                out.extend(self._emit_reasoning(self.buffer))
            else:
                self.answer_buffer += self.buffer
            self.buffer = ""
        if self.state in ("answer", "before_think"):
            out.extend(self._drain_answer(final=True))
        return out

    @property
    def has_answer(self) -> bool:
        return bool("".join(self.content_parts).strip())


# =============================================================================
# 请求数据规整
# =============================================================================


def _content_to_text(content: Any) -> str:
    """把 OpenAI 的 string / content-parts / null 统一为字符串。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "".join(parts)
    return json.dumps(content, ensure_ascii=False)


def normalize_messages(raw_messages: Any) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages, including assistant tool_calls and tool results.

    The Qwen chat template renders assistant.tool_calls by serialising
    ``function.arguments`` with Jinja's ``tojson``. OpenAI gives arguments as a
    JSON *string*, which would be rendered as a quoted string. We therefore
    parse valid JSON strings back into objects before passing them to the
    template, matching the format the local model was exposed to.
    """
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RequestError("messages must be a non-empty list")

    normalized: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_messages):
        if not isinstance(raw, dict):
            raise RequestError(f"messages[{index}] must be an object")
        role = raw.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise RequestError(f"messages[{index}].role is unsupported: {role!r}")
        text = _content_to_text(raw.get("content"))
        if role == "assistant":
            message: Dict[str, Any] = {"role": "assistant", "content": text}
            raw_calls = raw.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                calls: List[Dict[str, Any]] = []
                for call_index, call in enumerate(raw_calls):
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function")
                    if not isinstance(function, dict):
                        continue
                    name = str(function.get("name", "")).strip()
                    if not name:
                        raise RequestError(
                            f"messages[{index}].tool_calls[{call_index}] has no function name"
                        )
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        stripped = arguments.strip()
                        if stripped == "":
                            arguments = {}
                        else:
                            try:
                                arguments = json.loads(stripped)
                            except json.JSONDecodeError:
                                # Keep malformed historical text rather than
                                # failing the whole resumed conversation.
                                pass
                    calls.append(
                        {
                            "id": str(call.get("id") or f"call_history_{index}_{call_index}"),
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
                if calls:
                    message["tool_calls"] = calls
            normalized.append(message)
        elif role == "tool":
            normalized.append(
                {
                    "role": "tool",
                    "content": text,
                    "tool_call_id": str(raw.get("tool_call_id") or ""),
                }
            )
        else:
            normalized.append({"role": role, "content": text})
    return normalized


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]


def normalize_tools(raw_tools: Any) -> List[ToolSpec]:
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise RequestError("tools must be a list")

    result: List[ToolSpec] = []
    seen = set()
    for index, raw in enumerate(raw_tools):
        if not isinstance(raw, dict):
            raise RequestError(f"tools[{index}] must be an object")
        function = raw.get("function")
        if not isinstance(function, dict):
            function = raw  # tolerate flat function schemas
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RequestError(f"tools[{index}].function.name must be a non-empty string")
        name = name.strip()
        if name in seen:
            continue
        seen.add(name)
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}, "required": []}
        parameters = copy.deepcopy(parameters)
        # llama.cpp's JSON-schema-to-grammar does not need JSON-Schema's
        # dialect marker and older converters can reject it.
        parameters.pop("$schema", None)
        if "type" not in parameters:
            parameters["type"] = "object"
        result.append(
            ToolSpec(
                name=name,
                description=str(function.get("description") or ""),
                parameters=parameters,
            )
        )
    return result


def parse_tool_choice(
    tool_choice: Any,
    tools: Sequence[ToolSpec],
) -> Tuple[List[ToolSpec], bool, bool]:
    """Return (allowed_tools, allow_answer, tools_enabled)."""
    if not tools:
        return [], True, False
    if tool_choice is None or tool_choice == "auto":
        return list(tools), True, True
    if tool_choice == "none":
        return [], True, False
    if tool_choice == "required":
        return list(tools), False, True
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if isinstance(function, dict) and function.get("name"):
            wanted = str(function["name"])
            chosen = [tool for tool in tools if tool.name == wanted]
            if not chosen:
                raise RequestError(f"tool_choice names an unavailable tool: {wanted}")
            return chosen, False, True
    raise RequestError("unsupported tool_choice value")


# =============================================================================
# 引擎：llama.cpp + GGUF
# =============================================================================


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event) -> None:
        self.cancel_event = cancel_event

    def __call__(self, *args: Any, **kwargs: Any) -> bool:
        return self.cancel_event.is_set()


@dataclass
class EngineConfig:
    model_path: str = DEFAULT_MODEL_PATH
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH
    model_name: str = DEFAULT_MODEL_NAME
    n_ctx: int = 8192
    n_batch: int = 512
    n_gpu_layers: int = -1
    n_threads: int = 0
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.0
    tool_mode: str = "router"  # router | off
    router_max_tokens: int = 320
    verbose: bool = False


class VibeThinkerLlama:
    """Small, reusable wrapper around the GGUF model and its HF tokenizer."""

    def __init__(self, cfg: EngineConfig) -> None:
        if not os.path.isfile(cfg.model_path):
            raise FileNotFoundError("GGUF 模型不存在: %s" % cfg.model_path)
        if not os.path.isdir(cfg.tokenizer_path):
            raise FileNotFoundError(
                "Tokenizer 目录不存在（应为原始 HuggingFace 模型目录）: %s"
                % cfg.tokenizer_path
            )
        if cfg.n_ctx <= 0:
            raise ValueError("n_ctx 必须 > 0")
        if cfg.max_tokens <= 0:
            raise ValueError("max_tokens 必须 > 0")
        if cfg.tool_mode not in ("router", "off"):
            raise ValueError("tool_mode 只能是 router 或 off")

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.tokenizer_path,
            local_files_only=True,
            trust_remote_code=True,
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        threads = cfg.n_threads
        if threads <= 0:
            threads = max(1, (os.cpu_count() or 4) - 1)
        self.n_threads = threads

        self.llm = Llama(
            model_path=cfg.model_path,
            n_ctx=cfg.n_ctx,
            n_batch=cfg.n_batch,
            n_gpu_layers=cfg.n_gpu_layers,
            n_threads=threads,
            n_threads_batch=threads,
            use_mmap=True,
            use_mlock=False,
            verbose=cfg.verbose,
            seed=None,
        )

    # ------------------------------------------------------------------
    # token / prompt helpers
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def render_chat_prompt(self, messages: Sequence[Dict[str, Any]]) -> str:
        # No top-level tools here: tool selection is handled by the constrained
        # router. Assistant history tool_calls still render correctly.
        return self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )

    def render_with_budget(
        self,
        messages: Sequence[Dict[str, Any]],
        budget_tokens: int,
    ) -> Tuple[str, int, int]:
        """Fit the newest complete turns into the token budget.

        Older non-system turns are dropped first; the system messages and the
        latest user request (plus its tool calls/results) are kept intact.
        Returns (prompt, prompt_tokens, dropped_message_count).
        """
        msgs = [copy.deepcopy(m) for m in messages]
        prompt = self.render_chat_prompt(msgs)
        prompt_tokens = self.count_tokens(prompt)
        if prompt_tokens <= budget_tokens:
            return prompt, prompt_tokens, 0

        system_msgs: List[Dict[str, Any]] = []
        rest_start = 0
        while rest_start < len(msgs) and msgs[rest_start].get("role") == "system":
            system_msgs.append(msgs[rest_start])
            rest_start += 1
        rest = msgs[rest_start:]

        groups: List[List[Dict[str, Any]]] = []
        for message in rest:
            if message.get("role") == "user" or not groups:
                groups.append([message])
            else:
                groups[-1].append(message)

        kept: List[List[Dict[str, Any]]] = []
        for group in reversed(groups):
            trial = system_msgs + group + [m for g in kept for m in g]
            trial_prompt = self.render_chat_prompt(trial)
            if self.count_tokens(trial_prompt) <= budget_tokens:
                kept.insert(0, group)
            else:
                break

        if not kept and groups:
            # Even the newest turn alone is too long. Do not silently drop the
            # request; report it so the caller can compact or shorten it.
            trial = system_msgs + groups[-1]
            trial_tokens = self.count_tokens(self.render_chat_prompt(trial))
            raise RequestError(
                "local model context is too small for the newest turn "
                "(%d tokens > %d budget); lower max_tokens or shorten the request"
                % (trial_tokens, budget_tokens)
            )

        final_msgs = system_msgs + [m for g in kept for m in g]
        prompt = self.render_chat_prompt(final_msgs)
        prompt_tokens = self.count_tokens(prompt)
        kept_count = sum(len(g) for g in kept)
        dropped = len(rest) - kept_count
        if prompt_tokens > budget_tokens:
            raise RequestError(
                "local model context is too small for system prompt and latest turn"
            )
        return prompt, prompt_tokens, dropped

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------

    def stream_completion(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        cancel_event: Optional[threading.Event] = None,
        grammar: Optional[LlamaGrammar] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield raw llama.cpp streaming chunks for a rendered prompt."""
        stopping = None
        if cancel_event is not None:
            stopping = StoppingCriteriaList([_CancelStoppingCriteria(cancel_event)])
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repeat_penalty": float(repeat_penalty),
            "stop": STOP_STRINGS,
            "stream": True,
            "echo": False,
        }
        if grammar is not None:
            kwargs["grammar"] = grammar
        if stopping is not None:
            kwargs["stopping_criteria"] = stopping

        stream = self.llm.create_completion(**kwargs)
        try:
            for chunk in stream:
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def complete_once(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        grammar: Optional[LlamaGrammar] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, str, Dict[str, int]]:
        stopping = None
        if cancel_event is not None:
            stopping = StoppingCriteriaList([_CancelStoppingCriteria(cancel_event)])
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repeat_penalty": float(repeat_penalty),
            "stop": STOP_STRINGS,
            "stream": False,
            "echo": False,
        }
        if grammar is not None:
            kwargs["grammar"] = grammar
        if stopping is not None:
            kwargs["stopping_criteria"] = stopping
        result = self.llm.create_completion(**kwargs)
        choice = result["choices"][0]
        usage = result.get("usage") or {}
        return (
            str(choice.get("text") or ""),
            str(choice.get("finish_reason") or "stop"),
            {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
        )


# =============================================================================
# 受限工具路由
# =============================================================================


class ToolRouter:
    """Constrained tool selection for a model that is weak at native tool calls."""

    def __init__(self, engine: VibeThinkerLlama, max_tokens: int = 320) -> None:
        self.engine = engine
        self.max_tokens = max_tokens
        self._grammar_cache: Dict[str, LlamaGrammar] = {}
        self._schema_cache: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _build_decision_schema(
        tools: Sequence[ToolSpec],
        allow_answer: bool,
        loose_arguments: bool = False,
    ) -> Dict[str, Any]:
        variants: List[Dict[str, Any]] = []
        for tool in tools:
            arguments_schema = (
                {"type": "object", "properties": {}}
                if loose_arguments
                else copy.deepcopy(tool.parameters)
            )
            variants.append(
                {
                    "type": "object",
                    "properties": {
                        "action": {"const": "tool"},
                        "name": {"const": tool.name},
                        "arguments": arguments_schema,
                    },
                    "required": ["action", "name", "arguments"],
                    "additionalProperties": False,
                }
            )
        if allow_answer:
            variants.append(
                {
                    "type": "object",
                    "properties": {"action": {"const": "answer"}},
                    "required": ["action"],
                    "additionalProperties": False,
                }
            )
        if len(variants) == 1:
            return variants[0]
        return {"oneOf": variants}

    @staticmethod
    def _grammar_key(
        tools: Sequence[ToolSpec],
        allow_answer: bool,
        loose_arguments: bool,
    ) -> str:
        payload = {
            "tools": [
                {"name": t.name, "parameters": t.parameters} for t in tools
            ],
            "allow_answer": allow_answer,
            "loose_arguments": loose_arguments,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def grammar_for(
        self,
        tools: Sequence[ToolSpec],
        allow_answer: bool,
    ) -> LlamaGrammar:
        # First try exact per-tool argument schemas. If llama.cpp's converter
        # rejects an unusual third-party schema, fall back to object-typed
        # arguments: the harness will still validate them at execution time.
        for loose in (False, True):
            key = self._grammar_key(tools, allow_answer, loose)
            cached = self._grammar_cache.get(key)
            if cached is not None:
                return cached
            schema = self._build_decision_schema(tools, allow_answer, loose)
            try:
                grammar = LlamaGrammar.from_json_schema(
                    json.dumps(schema, ensure_ascii=False),
                    verbose=False,
                )
            except Exception as exc:
                if not loose:
                    print(
                        "[router] exact tool schema cannot be converted to GBNF; "
                        "using permissive object arguments: %s" % exc,
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                raise
            self._grammar_cache[key] = grammar
            self._schema_cache[key] = schema
            return grammar
        raise RuntimeError("unreachable")

    def _system_prompt(
        self,
        original_system: str,
        tools: Sequence[ToolSpec],
        allow_answer: bool,
    ) -> str:
        names = {tool.name for tool in tools}
        lines: List[str] = []
        if original_system.strip():
            lines += ["Original assistant instructions:", original_system.strip(), ""]
        lines += [
            "You are the tool-selection controller for the assistant.",
            "Decide whether the assistant should call one available tool now, or answer directly.",
            "Rules:",
            "- If the user asks for current/real-time information (such as the time or date), an external action, or something a tool can obtain or do, choose action \"tool\" with the matching tool.",
            "- If the user explicitly asks to use or calls by name a tool, choose that tool.",
            "- Never assume that you already know current/real-time information. Use the tool instead.",
            "- Choose action \"answer\" only when no tool is needed or when tool responses in the conversation already answer the latest request.",
            "- Choose at most one tool. The arguments must be a JSON object that satisfies that tool's parameter schema.",
            "- Output ONLY one JSON object. Do not output <think>, markdown fences, or explanations.",
        ]
        if allow_answer:
            lines.append(
                'Valid output forms: {"action":"tool","name":"<tool-name>","arguments":{...}} or {"action":"answer"}.'
            )
        else:
            lines.append(
                'A tool call is required. Output {"action":"tool","name":"<tool-name>","arguments":{...}}.'
            )
        lines += ["", "Available tools:"]
        for tool in tools:
            lines.append(
                "- %s: %s | arguments schema: %s"
                % (
                    tool.name,
                    tool.description.replace("\n", " "),
                    json.dumps(tool.parameters, ensure_ascii=False, separators=(",", ":")),
                )
            )
        lines += ["", "Examples of correct decisions:"]
        if "get_current_time" in names:
            lines.append(
                'User: 现在几点？ -> {"action":"tool","name":"get_current_time","arguments":{}}'
            )
            lines.append(
                'User: What time is it now? -> {"action":"tool","name":"get_current_time","arguments":{}}'
            )
        if "sleep_ms" in names:
            lines.append(
                'User: 请等待 1500 毫秒 -> {"action":"tool","name":"sleep_ms","arguments":{"ms":1500}}'
            )
            lines.append(
                'User: Wait 1500 ms -> {"action":"tool","name":"sleep_ms","arguments":{"ms":1500}}'
            )
        if allow_answer:
            lines.append('User: What is 17 + 25? -> {"action":"answer"}')
            lines.append(
                'After a tool_response already answers the latest user request -> {"action":"answer"}'
            )
        return "\n".join(lines)

    def route(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[ToolSpec],
        allow_answer: bool,
        cancel_event: threading.Event,
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, int]]]:
        """Run a constrained routing completion.

        Returns (decision, usage) or None if the router output could
        not be parsed (caller can fall back to direct answer in auto mode).
        """
        if cancel_event.is_set():
            return None
        original_system = ""
        rest = list(messages)
        if rest and rest[0].get("role") == "system":
            original_system = str(rest[0].get("content") or "")
            rest = rest[1:]
        router_system = self._system_prompt(original_system, tools, allow_answer)
        router_messages = [{"role": "system", "content": router_system}] + rest

        budget = self.engine.cfg.n_ctx - self.max_tokens - 8
        prompt, _prompt_tokens, dropped = self.engine.render_with_budget(
            router_messages, budget
        )
        if dropped:
            print(
                "[router] dropped %d old non-system messages to fit context" % dropped,
                file=sys.stderr,
                flush=True,
            )
        grammar = self.grammar_for(tools, allow_answer)
        text, _finish_reason, usage = self.engine.complete_once(
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
            top_p=0.95,
            top_k=40,
            repeat_penalty=1.0,
            grammar=grammar,
            cancel_event=cancel_event,
        )
        if cancel_event.is_set():
            return None
        data: Any
        try:
            data = json.loads(text.strip())
        except Exception:
            # Grammar should make this impossible; be defensive for an old
            # llama.cpp build. Try the first JSON object in the output.
            left = text.find("{")
            right = text.rfind("}")
            if left >= 0 and right > left:
                try:
                    data = json.loads(text[left : right + 1])
                except Exception:
                    data = None
            else:
                data = None
        if not isinstance(data, dict):
            return None
        action = data.get("action")
        if action == "tool":
            name = data.get("name")
            arguments = data.get("arguments")
            if not isinstance(name, str) or not any(t.name == name for t in tools):
                return None
            if not isinstance(arguments, dict):
                return None
            return data, usage
        if action == "answer" and allow_answer:
            return data, usage
        return None


# =============================================================================
# OpenAI Chat Completions 语义层
# =============================================================================


@dataclass
class _RequestOptions:
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    stream: bool
    tool_choice: Any


def _merge_usage(target: Dict[str, int], source: Dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        target[key] = int(target.get(key, 0)) + int(source.get(key, 0))


class AgentBackend:
    """Maps an OpenAI chat-completions request onto the local model server."""

    def __init__(self, engine: VibeThinkerLlama) -> None:
        self.engine = engine
        self.router = ToolRouter(engine, max_tokens=engine.cfg.router_max_tokens)
        self.generation_lock = threading.Lock()
        self.created_at = int(time.time())

    def _options(self, body: Dict[str, Any]) -> _RequestOptions:
        cfg = self.engine.cfg
        raw_max = body.get("max_tokens", body.get("max_completion_tokens", cfg.max_tokens))
        try:
            max_tokens = int(raw_max)
        except (TypeError, ValueError):
            raise RequestError("max_tokens must be an integer")
        if max_tokens <= 0:
            raise RequestError("max_tokens must be > 0")
        max_tokens = min(max_tokens, max(1, cfg.n_ctx - 256))
        try:
            temperature = float(body.get("temperature", cfg.temperature))
            top_p = float(body.get("top_p", cfg.top_p))
            top_k = int(body.get("top_k", cfg.top_k))
            repeat_penalty = float(body.get("repeat_penalty", cfg.repeat_penalty))
        except (TypeError, ValueError):
            raise RequestError("temperature/top_p/top_k/repeat_penalty must be numeric")
        if temperature < 0:
            raise RequestError("temperature must be >= 0")
        if not (0 < top_p <= 1):
            raise RequestError("top_p must be in (0, 1]")
        return _RequestOptions(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            stream=bool(body.get("stream", False)),
            tool_choice=body.get("tool_choice"),
        )

    def _with_final_guidance(
        self,
        messages: Sequence[Dict[str, Any]],
        tools_hidden: bool,
    ) -> List[Dict[str, Any]]:
        guidance = (
            "Answer the user's latest request directly in plain text and in the user's language. "
            "Do not wrap the answer in a JSON status object unless the user asked for JSON."
        )
        if tools_hidden:
            guidance = (
                "The needed tool results are already present in the conversation; treat them as authoritative data. "
                "Do not call any more tools. Return only the final answer, not the raw tool markup or a status wrapper. "
                + guidance
            )
            last_user_text = ""
            for message in reversed(messages):
                if message.get("role") == "user":
                    last_user_text = str(message.get("content") or "").lower()
                    break
            # Only add the verbatim-copy instruction when the user explicitly
            # asked for just/repeated tool output. Always adding it made the
            # 3B model over-deliberate on ordinary "tell me the time" prompts.
            wants_verbatim = any(
                phrase in last_user_text
                for phrase in (
                    "只回复工具",
                    "只输出工具",
                    "原样回复",
                    "原样输出",
                    "原样返回",
                    "原样告诉",
                    "verbatim",
                    "only reply with the tool",
                    "only output the tool",
                    "repeat the tool result",
                    "copy the tool result",
                )
            )
            if wants_verbatim:
                guidance += (
                    " Copy the latest tool result's exact text when the user asked for it; "
                    "do not substitute what the tool description seems to suggest."
                )
        msgs = [copy.deepcopy(m) for m in messages]
        if msgs and msgs[0].get("role") == "system":
            original = str(msgs[0].get("content") or "").rstrip()
            msgs[0]["content"] = (original + "\n\n" + guidance).lstrip()
        else:
            msgs.insert(0, {"role": "system", "content": guidance})
        return msgs

    @staticmethod
    def _new_call_id() -> str:
        return "call_" + uuid.uuid4().hex[:24]

    def generate_events(
        self,
        body: Dict[str, Any],
        cancel_event: threading.Event,
    ) -> Iterator[Dict[str, Any]]:
        """Yield backend-neutral completion events.

        Event shapes:
          {"type":"reasoning","text":...}
          {"type":"content","text":...}
          {"type":"tool_call","id":...,"name":...,"arguments":...}
          {"type":"finish","reason":"stop|length|tool_calls","usage":{...}}
        """
        messages = normalize_messages(body.get("messages"))
        tools = normalize_tools(body.get("tools"))
        allowed_tools, allow_answer, tools_enabled = parse_tool_choice(
            body.get("tool_choice"), tools
        )
        options = self._options(body)
        cfg = self.engine.cfg
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        with self.generation_lock:
            if cancel_event.is_set():
                return

            tools_hidden = bool(tools)
            # Once a tool result has just come back, local 3B routing is much
            # less reliable at deciding whether to call another tool than at
            # simply using that result. Go straight to the final-answer stage;
            # this also prevents repeated identical MCP calls observed in
            # practice with the base Qwen tool template.
            latest_is_tool = bool(messages) and messages[-1].get("role") == "tool"
            skip_router_after_tool = latest_is_tool and allow_answer
            if (
                tools_enabled
                and allowed_tools
                and cfg.tool_mode == "router"
                and not skip_router_after_tool
            ):
                routed = self.router.route(
                    messages, allowed_tools, allow_answer, cancel_event
                )
                if cancel_event.is_set():
                    return
                if routed is not None:
                    decision, route_usage = routed
                    _merge_usage(usage, route_usage)
                    if decision.get("action") == "tool":
                        name = str(decision["name"])
                        arguments = decision.get("arguments")
                        args_json = json.dumps(
                            arguments if isinstance(arguments, dict) else {},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        yield {
                            "type": "tool_call",
                            "id": self._new_call_id(),
                            "name": name,
                            "arguments": args_json,
                        }
                        yield {"type": "finish", "reason": "tool_calls", "usage": usage}
                        return
                elif not allow_answer:
                    raise RequestError(
                        "tool_choice requires a tool call, but the local router returned no valid call"
                    )
                # "answer" (or a defensive fallback) goes to the final-answer
                # stage below; tools are hidden from that stage.
                tools_hidden = True

            final_messages = self._with_final_guidance(messages, tools_hidden)
            budget = cfg.n_ctx - options.max_tokens - 8
            prompt, prompt_tokens, dropped = self.engine.render_with_budget(
                final_messages, budget
            )
            if dropped:
                print(
                    "[local-agent] dropped %d old non-system messages to fit context"
                    % dropped,
                    file=sys.stderr,
                    flush=True,
                )
            usage["prompt_tokens"] += prompt_tokens

            splitter = ThinkSplitter()
            raw_parts: List[str] = []
            llama_finish: Optional[str] = None
            for chunk in self.engine.stream_completion(
                prompt=prompt,
                max_tokens=options.max_tokens,
                temperature=options.temperature,
                top_p=options.top_p,
                top_k=options.top_k,
                repeat_penalty=options.repeat_penalty,
                cancel_event=cancel_event,
            ):
                if cancel_event.is_set():
                    return
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                text = choice.get("text") or ""
                if text:
                    raw_parts.append(text)
                    for kind, part in splitter.feed(text):
                        yield {"type": kind, "text": part}
                if choice.get("finish_reason"):
                    llama_finish = str(choice["finish_reason"])

            if cancel_event.is_set():
                return
            for kind, part in splitter.finish():
                yield {"type": kind, "text": part}

            raw_text = "".join(raw_parts)
            completion_tokens = self.engine.count_tokens(raw_text)
            usage["completion_tokens"] += completion_tokens
            usage["total_tokens"] += prompt_tokens + completion_tokens

            reason = llama_finish or "stop"
            if reason not in ("stop", "length"):
                reason = "stop"
            # No final answer after </think> means the model either ran out of
            # tokens while still thinking or stopped without answering. Report
            # "length" so the agent harness rolls the turn back instead of
            # persisting an empty or half-finished assistant message.
            if not splitter.has_answer:
                reason = "length"
            yield {"type": "finish", "reason": reason, "usage": usage}

    def complete_request(
        self,
        body: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Non-streaming chat.completion response."""
        cancel_event = cancel_event or threading.Event()
        content: List[str] = []
        reasoning: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        finish_reason = "stop"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for event in self.generate_events(body, cancel_event):
            kind = event["type"]
            if kind == "content":
                content.append(event["text"])
            elif kind == "reasoning":
                reasoning.append(event["text"])
            elif kind == "tool_call":
                tool_calls.append(
                    {
                        "id": event["id"],
                        "type": "function",
                        "function": {
                            "name": event["name"],
                            "arguments": event["arguments"],
                        },
                    }
                )
            elif kind == "finish":
                finish_reason = event["reason"]
                usage = event["usage"]
        text = "".join(content)
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": None if tool_calls else text,
        }
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:24],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model") or self.engine.cfg.model_name),
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": usage,
        }

    def stream_events(
        self,
        body: Dict[str, Any],
        cancel_event: threading.Event,
    ) -> Iterator[Dict[str, Any]]:
        """Yield OpenAI chat.completion.chunk objects, including role + usage."""
        request_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        model_name = str(body.get("model") or self.engine.cfg.model_name)

        def envelope(delta: Dict[str, Any], finish: Optional[str]) -> Dict[str, Any]:
            return {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish}
                ],
            }

        # Send role immediately so slow router steps still produce an early
        # response header/body to the client.
        yield envelope({"role": "assistant"}, None)

        for event in self.generate_events(body, cancel_event):
            kind = event["type"]
            if kind == "reasoning":
                yield envelope({"reasoning_content": event["text"]}, None)
            elif kind == "content":
                yield envelope({"content": event["text"]}, None)
            elif kind == "tool_call":
                yield envelope(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": event["id"],
                                "type": "function",
                                "function": {
                                    "name": event["name"],
                                    "arguments": event["arguments"],
                                },
                            }
                        ]
                    },
                    None,
                )
            elif kind == "finish":
                yield envelope({}, event["reason"])
                usage = event["usage"]
                yield {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                    },
                }


# =============================================================================
# HTTP 服务
# =============================================================================


class AgentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        backend: AgentBackend,
        verbose: bool = False,
    ) -> None:
        self.backend = backend
        self.verbose = verbose
        super().__init__(server_address, AgentRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Clients (including Node's fetch) close keep-alive sockets without a
        # final request read; that is normal and should not dump a traceback.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class AgentRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "VibeThinkerLocalAgent/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "verbose", False):
            sys.stderr.write("[http] " + (fmt % args) + "\n")
            sys.stderr.flush()

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_error_json(
        self,
        status: int,
        message: str,
        error_type: str = "invalid_request_error",
    ) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": error_type, "param": None, "code": None}},
        )

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise RequestError("invalid Content-Length")
        if length <= 0:
            raise RequestError("request body is empty")
        if length > 16 * 1024 * 1024:
            raise RequestError("request body is too large")
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RequestError("request body is not valid UTF-8 JSON: %s" % exc)
        if not isinstance(body, dict):
            raise RequestError("request body must be a JSON object")
        return body

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

    def _write_http_chunk(self, data: bytes) -> None:
        self.wfile.write(("%X\r\n" % len(data)).encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _write_sse(self, event: Optional[str], payload: Any) -> None:
        lines: List[str] = []
        if event:
            lines.append("event: " + event)
        if isinstance(payload, str):
            lines.append("data: " + payload)
        else:
            lines.append(
                "data: "
                + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            )
        self._write_http_chunk(("\n".join(lines) + "\n\n").encode("utf-8"))

    def _finish_sse(self) -> None:
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            pass

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        server: AgentHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthz"):
            cfg = server.backend.engine.cfg
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": "llama.cpp",
                    "model": cfg.model_name,
                    "context_length": cfg.n_ctx,
                    "gpu_layers": cfg.n_gpu_layers,
                    "tool_mode": cfg.tool_mode,
                },
            )
            return
        if path in ("/v1/models", "/models"):
            cfg = server.backend.engine.cfg
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cfg.model_name,
                            "object": "model",
                            "created": server.backend.created_at,
                            "owned_by": "local",
                        }
                    ],
                },
            )
            return
        self._send_error_json(404, "unknown path: " + path)

    def do_POST(self) -> None:  # noqa: N802
        server: AgentHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_error_json(404, "unknown path: " + path)
            return

        sse_started = False
        cancel_event = threading.Event()
        events: Optional[Iterator[Dict[str, Any]]] = None
        try:
            body = self._read_json_body()
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise RequestError("messages must be a non-empty list")
            stream = bool(body.get("stream", False))
            if stream:
                sse_started = True
                self._start_sse()
                events = server.backend.stream_events(body, cancel_event)
                for chunk in events:
                    try:
                        self._write_sse(None, chunk)
                    except OSError:
                        cancel_event.set()
                        return
                try:
                    self._write_sse(None, "[DONE]")
                    self._finish_sse()
                except OSError:
                    cancel_event.set()
                return

            normalize_messages(messages)
            response = server.backend.complete_request(body, cancel_event)
            self._send_json(200, response)
        except RequestError as exc:
            if sse_started:
                try:
                    self._write_sse(
                        "error",
                        {"error": {"message": str(exc), "type": "invalid_request_error"}},
                    )
                    self._finish_sse()
                except OSError:
                    pass
            else:
                self._send_error_json(400, str(exc))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel_event.set()
        except Exception as exc:  # pragma: no cover - defensive server guard
            traceback.print_exc(file=sys.stderr)
            if sse_started:
                try:
                    self._write_sse(
                        "error",
                        {"error": {"message": str(exc), "type": "server_error"}},
                    )
                    self._finish_sse()
                except OSError:
                    pass
            else:
                try:
                    self._send_error_json(500, "local model server error: %s" % exc, "server_error")
                except OSError:
                    pass
        finally:
            cancel_event.set()
            if events is not None:
                close = getattr(events, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass


# =============================================================================
# CLI
# =============================================================================


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VibeThinker-3B local OpenAI-compatible server for Agent Harness"
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="GGUF model path")
    parser.add_argument("--tokenizer-path", default=DEFAULT_TOKENIZER_PATH, help="HF tokenizer/model directory")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="model id returned to clients")
    parser.add_argument("--host", default=os.environ.get("LOCAL_MODEL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_env_int("LOCAL_MODEL_PORT", 8000))
    parser.add_argument("--ctx", type=int, default=_env_int("LOCAL_MODEL_CTX", 8192), help="context window")
    parser.add_argument("--batch", type=int, default=_env_int("LOCAL_MODEL_BATCH", 512))
    parser.add_argument("--gpu-layers", type=int, default=_env_int("LOCAL_MODEL_GPU_LAYERS", -1), help="-1 offloads all layers to GPU")
    parser.add_argument("--threads", type=int, default=_env_int("LOCAL_MODEL_THREADS", 0), help="0 = auto")
    parser.add_argument("--max-tokens", type=int, default=_env_int("LOCAL_MODEL_MAX_TOKENS", 1024), help="default reply budget")
    parser.add_argument("--temperature", type=float, default=_env_float("LOCAL_MODEL_TEMPERATURE", 0.7))
    parser.add_argument("--top-p", type=float, default=_env_float("LOCAL_MODEL_TOP_P", 0.95))
    parser.add_argument("--top-k", type=int, default=_env_int("LOCAL_MODEL_TOP_K", 40))
    parser.add_argument("--repeat-penalty", type=float, default=_env_float("LOCAL_MODEL_REPEAT_PENALTY", 1.0))
    parser.add_argument("--tool-mode", choices=("router", "off"), default=os.environ.get("LOCAL_MODEL_TOOL_MODE", "router"))
    parser.add_argument("--router-max-tokens", type=int, default=_env_int("LOCAL_MODEL_ROUTER_MAX_TOKENS", 320))
    parser.add_argument("--verbose", action="store_true")
    return parser


def serve(args: argparse.Namespace) -> int:
    cfg = EngineConfig(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        model_name=args.model_name,
        n_ctx=args.ctx,
        n_batch=args.batch,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repeat_penalty=args.repeat_penalty,
        tool_mode=args.tool_mode,
        router_max_tokens=args.router_max_tokens,
        verbose=args.verbose,
    )
    started = time.perf_counter()
    print("[local-agent] loading %s" % cfg.model_path, file=sys.stderr, flush=True)
    engine = VibeThinkerLlama(cfg)
    print(
        "[local-agent] model ready in %.2fs (ctx=%d, gpu_layers=%d, threads=%d, tool_mode=%s)"
        % (
            time.perf_counter() - started,
            cfg.n_ctx,
            cfg.n_gpu_layers,
            engine.n_threads,
            cfg.tool_mode,
        ),
        file=sys.stderr,
        flush=True,
    )
    backend = AgentBackend(engine)
    try:
        server = AgentHTTPServer((args.host, args.port), backend, verbose=args.verbose)
    except OSError as exc:
        print("[local-agent] cannot bind %s:%d: %s" % (args.host, args.port, exc), file=sys.stderr)
        return 2
    print(
        "[local-agent] listening on http://%s:%d/v1  (model=%s)"
        % (args.host, args.port, cfg.model_name),
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[local-agent] shutting down", file=sys.stderr, flush=True)
    finally:
        server.server_close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
