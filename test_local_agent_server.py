# -*- coding: utf-8 -*-
"""Offline unit tests for the local Agent bridge (no model loading required)."""

import unittest
import json
import threading

import local_agent_server as srv


class ThinkSplitterTests(unittest.TestCase):
    def test_tags_split_across_chunks(self):
        splitter = srv.ThinkSplitter()
        events = []
        for ch in "<think>分析过程</think>\n\n最终答案":
            events.extend(splitter.feed(ch))
        events.extend(splitter.finish())
        reasoning = "".join(t for k, t in events if k == "reasoning")
        content = "".join(t for k, t in events if k == "content")
        self.assertEqual(reasoning, "分析过程")
        self.assertEqual(content, "最终答案")
        self.assertTrue(splitter.has_answer)

    def test_unclosed_think_has_no_answer(self):
        splitter = srv.ThinkSplitter()
        events = splitter.feed("<think>一直思考，没有结束标签")
        events += splitter.finish()
        self.assertFalse(splitter.has_answer)
        self.assertEqual("".join(t for k, t in events if k == "content"), "")
        self.assertIn("一直思考", "".join(t for k, t in events if k == "reasoning"))

    def test_direct_answer_without_think(self):
        splitter = srv.ThinkSplitter()
        events = splitter.feed("就直接回答")
        events += splitter.finish()
        self.assertEqual("".join(t for k, t in events if k == "content"), "就直接回答")
        self.assertTrue(splitter.has_answer)

    def test_leading_whitespace_before_content_is_ignored(self):
        splitter = srv.ThinkSplitter()
        events = splitter.feed("<think>x</think>\n\n  answer")
        events += splitter.finish()
        self.assertEqual("".join(t for k, t in events if k == "content"), "answer")

    def test_stray_closing_think_is_filtered_from_content(self):
        splitter = srv.ThinkSplitter()
        events = []
        for ch in "<think>r</think>answer</think>more":
            events.extend(splitter.feed(ch))
        events.extend(splitter.finish())
        self.assertEqual(
            "".join(t for k, t in events if k == "content"), "answermore"
        )

    def test_direct_answer_without_think_streams_after_holdback(self):
        splitter = srv.ThinkSplitter()
        events = splitter.feed("a" * 30)
        events += splitter.finish()
        self.assertEqual("".join(t for k, t in events if k == "content"), "a" * 30)

    def test_plain_text_containing_angle_brackets_is_kept(self):
        splitter = srv.ThinkSplitter()
        events = splitter.feed("<think>x</think>Use x < y and a < b")
        events += splitter.finish()
        self.assertEqual(
            "".join(t for k, t in events if k == "content"),
            "Use x < y and a < b",
        )


class NormalizeMessagesTests(unittest.TestCase):
    def test_assistant_arguments_are_parsed_for_historical_tool_calls(self):
        msgs = srv.normalize_messages(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "echo",
                                "arguments": '{"text": "hello"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "echo:hello"},
            ]
        )
        self.assertEqual(msgs[1]["content"], "hi")
        self.assertEqual(
            msgs[2]["tool_calls"][0]["function"]["arguments"], {"text": "hello"}
        )
        self.assertEqual(msgs[3]["role"], "tool")
        self.assertEqual(msgs[3]["content"], "echo:hello")

    def test_invalid_role_is_rejected(self):
        with self.assertRaises(srv.RequestError):
            srv.normalize_messages([{"role": "developer", "content": "x"}])

    def test_tool_specs_tolerate_flat_schema_and_strip_dialect(self):
        tools = srv.normalize_tools(
            [
                {
                    "name": "flat_tool",
                    "description": "x",
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                        "required": ["a"],
                    },
                }
            ]
        )
        self.assertEqual(tools[0].name, "flat_tool")
        self.assertNotIn("$schema", tools[0].parameters)

    def test_tool_choice(self):
        tools = srv.normalize_tools(
            [
                {"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}},
            ]
        )
        self.assertEqual([t.name for t in srv.parse_tool_choice("none", tools)[0]], [])
        self.assertFalse(srv.parse_tool_choice("none", tools)[2])
        self.assertEqual([t.name for t in srv.parse_tool_choice("required", tools)[0]], ["a", "b"])
        self.assertFalse(srv.parse_tool_choice("required", tools)[1])
        chosen = srv.parse_tool_choice(
            {"type": "function", "function": {"name": "b"}}, tools
        )
        self.assertEqual([t.name for t in chosen[0]], ["b"])
        self.assertFalse(chosen[1])


class LegacyParserTests(unittest.TestCase):
    def test_transformers_stream_parser_does_not_leak_special_tokens(self):
        from main import VibeThinkerTransformers

        class Outer:
            THINK_START = "<think>"
            THINK_END = "</think>"
            IM_END = "<|im_end|>"

        parser = VibeThinkerTransformers.StreamParser(
            Outer(), print_reasoning=False, print_answer=False
        )
        parser.feed("答案<|endoftext|>")
        parser.finish()
        reasoning, answer = parser.result()
        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "答案")


class _FakeEngine:
    def __init__(self):
        self.cfg = srv.EngineConfig(n_ctx=2048, max_tokens=128, router_max_tokens=64)
        self.route_calls = 0
        self.chunks = [
            {"choices": [{"text": "<think>reason</think>answer", "finish_reason": None}]},
            {"choices": [{"text": "", "finish_reason": "stop"}]},
        ]
        self.router_result = None

    def render_with_budget(self, messages, budget):
        return json.dumps(messages, ensure_ascii=False), 10, 0

    def count_tokens(self, text):
        return len(text)

    def stream_completion(self, **kwargs):
        for chunk in self.chunks:
            yield chunk


class BackendFlowTests(unittest.TestCase):
    def _tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "echo text",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                },
            }
        ]

    def test_tool_decision_becomes_openai_tool_call(self):
        engine = _FakeEngine()
        backend = srv.AgentBackend(engine)

        def fake_route(messages, tools, allow_answer, cancel_event):
            engine.route_calls += 1
            return (
                {"action": "tool", "name": "echo", "arguments": {"text": "hi"}},
                {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            )

        backend.router.route = fake_route  # type: ignore[method-assign]
        events = list(
            backend.generate_events(
                {
                    "messages": [{"role": "user", "content": "call echo"}],
                    "tools": self._tools(),
                    "max_tokens": 64,
                },
                threading.Event(),
            )
        )
        self.assertEqual(events[0]["type"], "tool_call")
        self.assertEqual(events[0]["name"], "echo")
        self.assertEqual(events[0]["arguments"], '{"text":"hi"}')
        self.assertEqual(events[-1]["reason"], "tool_calls")
        self.assertEqual(events[-1]["usage"]["total_tokens"], 15)
        self.assertEqual(engine.route_calls, 1)

    def test_after_tool_result_skips_router_and_answers_directly(self):
        engine = _FakeEngine()
        backend = srv.AgentBackend(engine)

        def must_not_route(*args, **kwargs):
            raise AssertionError("router must not run after a tool result in auto mode")

        backend.router.route = must_not_route  # type: ignore[method-assign]
        events = list(
            backend.generate_events(
                {
                    "messages": [
                        {"role": "user", "content": "call echo"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "echo",
                                        "arguments": '{"text":"hi"}',
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "echo:hi"},
                    ],
                    "tools": self._tools(),
                    "max_tokens": 64,
                },
                threading.Event(),
            )
        )
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "content"), "answer")
        self.assertFalse(any(e["type"] == "tool_call" for e in events))
        self.assertEqual(events[-1]["reason"], "stop")


if __name__ == "__main__":
    unittest.main()
