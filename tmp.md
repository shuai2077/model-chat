# -*- coding: utf-8 -*-

"""
VibeThinker-3B + GGUF + llama.cpp

设计目标
--------
1. Primary Solver:
   - 使用 VibeThinker-3B GGUF
   - 使用 GGUF 自带 chat_template
   - 保持 <think>...</think>
   - 完整流式输出 reasoning + answer

2. Accuracy Pipeline:
   - Independent Solver
   - Adversarial Critic
   - Static Checker
   - Correction
   - Final Re-check

3. 不进行 runtime validation
   - 不 javac
   - 不 java
   - 不执行用户/模型生成代码

4. Verifier 不读取 Primary 的完整 reasoning
   - 避免 reasoning anchoring
   - 大幅减少 verifier prompt

5. Verifier 使用 JSON mode
   - 防止 VERDICT/SCORE/ISSUES 格式漂移

6. 主模型错误后：
   - 不人工修改答案
   - 不强制插入 </think>
   - 让模型重新推导
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from llama_cpp import Llama


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class PrimaryResult:
    reasoning: str
    answer: str
    raw: str
    finish_reason: str
    elapsed: float


@dataclass
class IndependentAnalysis:
    core_idea: str = ""
    key_claims: List[str] = field(default_factory=list)
    expected_result: str = ""
    edge_cases: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    raw: str = ""


@dataclass
class CriticIssue:
    severity: str
    claim: str
    reason: str
    counterexample: str = ""


@dataclass
class CriticResult:
    verdict: str
    confidence: float
    critical_error: bool
    agreement: bool
    issues: List[CriticIssue]
    raw: str


@dataclass
class StaticIssue:
    severity: str
    category: str
    message: str


@dataclass
class VerificationResult:
    passed: bool
    independent: IndependentAnalysis
    critic: CriticResult
    static_issues: List[StaticIssue]

    @property
    def critical_issues(self) -> List[str]:
        result = []

        for item in self.critic.issues:
            result.append(
                f"[{item.severity}] "
                f"{item.reason}"
            )

        for item in self.static_issues:
            result.append(
                f"[{item.severity}] "
                f"{item.message}"
            )

        return result


# ============================================================================
# VibeThinker GGUF
# ============================================================================

class VibeThinkerGGUF:

    THINK_START = "<think>"
    THINK_END = "</think>"

    IM_END = "<|im_end|>"
    EOS = "<|endoftext|>"

    def __init__(
        self,
        model_path: str,

        # --------------------------------------------------------------------
        # Context
        # --------------------------------------------------------------------
        #
        # 模型本身支持 131072 context。
        #
        # 但是本地环境不建议直接拉满。
        #
        # 32768 对你的当前机器更合理。
        #
        n_ctx: int = 32768,

        # --------------------------------------------------------------------
        # Primary generation
        # --------------------------------------------------------------------
        #
        # reasoning + answer 的总生成上限。
        #
        max_new_tokens: int = 24576,

        # --------------------------------------------------------------------
        # CPU threads
        # --------------------------------------------------------------------
        n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None,

        # --------------------------------------------------------------------
        # GPU
        #
        # 0  = CPU only
        # -1 = 尽可能 GPU offload
        #
        # 你当前日志显示 n_gpu_layers=0，
        # 所以虽然发现 GTX 1050 Ti，
        # 实际上 0/37 layers 被 offload。
        # --------------------------------------------------------------------
        n_gpu_layers: int = 0,

        # --------------------------------------------------------------------
        # Batch
        # --------------------------------------------------------------------
        n_batch: int = 512,

        # --------------------------------------------------------------------
        # Primary sampling
        # --------------------------------------------------------------------
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 0,

        repeat_penalty: float = 1.0,
        seed: int = -1,

        # --------------------------------------------------------------------
        # Verification
        # --------------------------------------------------------------------
        enable_verification: bool = True,

        # 独立求解器最大生成
        independent_max_tokens: int = 2048,

        # 对抗验证器最大生成
        critic_max_tokens: int = 2048,

        # correction 最大生成
        correction_max_tokens: int = 16384,

        # 最多 correction 次数
        max_corrections: int = 1,

        # --------------------------------------------------------------------
        # verbose
        # --------------------------------------------------------------------
        verbose: bool = True,
    ):

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"GGUF 文件不存在：\n{model_path}"
            )

        if n_ctx <= 0:
            raise ValueError("n_ctx 必须 > 0")

        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens 必须 > 0"
            )

        if independent_max_tokens <= 0:
            raise ValueError(
                "independent_max_tokens 必须 > 0"
            )

        if critic_max_tokens <= 0:
            raise ValueError(
                "critic_max_tokens 必须 > 0"
            )

        if correction_max_tokens <= 0:
            raise ValueError(
                "correction_max_tokens 必须 > 0"
            )

        self.model_path = model_path

        self.n_ctx = n_ctx
        self.max_new_tokens = max_new_tokens

        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k

        self.repeat_penalty = repeat_penalty
        self.seed = seed

        self.enable_verification = (
            enable_verification
        )

        self.independent_max_tokens = (
            independent_max_tokens
        )

        self.critic_max_tokens = (
            critic_max_tokens
        )

        self.correction_max_tokens = (
            correction_max_tokens
        )

        self.max_corrections = (
            max_corrections
        )

        # ====================================================================
        # Threads
        # ====================================================================

        if n_threads is None:

            cpu_count = (
                os.cpu_count() or 4
            )

            n_threads = max(
                1,
                cpu_count - 1,
            )

        if n_threads_batch is None:
            n_threads_batch = n_threads

        self.n_threads = n_threads
        self.n_threads_batch = n_threads_batch

        # ====================================================================
        # Load model
        # ====================================================================

        print("=" * 80)
        print("Loading VibeThinker GGUF")
        print("=" * 80)

        print(
            "Model path      :",
            model_path,
        )

        print(
            "n_ctx           :",
            n_ctx,
        )

        print(
            "max_new_tokens  :",
            max_new_tokens,
        )

        print(
            "n_threads       :",
            n_threads,
        )

        print(
            "n_gpu_layers    :",
            n_gpu_layers,
        )

        print(
            "temperature     :",
            temperature,
        )

        print(
            "top_p           :",
            top_p,
        )

        print(
            "top_k           :",
            top_k,
        )

        print("=" * 80)

        start = time.perf_counter()

        self.llm = Llama(
            model_path=model_path,

            n_ctx=n_ctx,

            n_batch=n_batch,

            n_threads=n_threads,

            n_threads_batch=n_threads_batch,

            n_gpu_layers=n_gpu_layers,

            use_mmap=True,

            use_mlock=False,

            numa=False,

            verbose=verbose,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        print()
        print("=" * 80)
        print(
            f"Model loaded in {elapsed:.2f}s"
        )
        print("=" * 80)
        print()

    # ========================================================================
    # Streaming parser
    # ========================================================================

    class StreamParser:

        def __init__(
            self,
            outer,
            print_reasoning: bool = True,
            print_answer: bool = True,
        ):

            self.outer = outer

            self.state = (
                "before_think"
            )

            self.buffer = ""

            self.reasoning_parts = []

            self.answer_parts = []

            self.print_reasoning = (
                print_reasoning
            )

            self.print_answer = (
                print_answer
            )

            self.started_reasoning = False

            self.started_answer = False

        # --------------------------------------------------------------------
        # 输出 reasoning
        # --------------------------------------------------------------------

        def emit_reasoning(
            self,
            text: str,
        ):

            if not text:
                return

            if (
                self.print_reasoning
                and not self.started_reasoning
            ):

                print()
                print()
                print("=" * 80)
                print("THINKING")
                print("=" * 80)
                print()

                self.started_reasoning = True

            if self.print_reasoning:

                print(
                    text,
                    end="",
                    flush=True,
                )

            self.reasoning_parts.append(
                text
            )

        # --------------------------------------------------------------------
        # 输出 answer
        # --------------------------------------------------------------------

        def emit_answer(
            self,
            text: str,
        ):

            if not text:
                return

            if (
                self.print_answer
                and not self.started_answer
            ):

                print()
                print()
                print("=" * 80)
                print("FINAL ANSWER")
                print("=" * 80)
                print()

                self.started_answer = True

            if self.print_answer:

                print(
                    text,
                    end="",
                    flush=True,
                )

            self.answer_parts.append(
                text
            )

        # --------------------------------------------------------------------
        # feed
        # --------------------------------------------------------------------

        def feed(
            self,
            text: str,
        ):

            if not text:
                return

            self.buffer += text

            while True:

                # ============================================================
                # before think
                # ============================================================

                if (
                    self.state
                    == "before_think"
                ):

                    pos = self.buffer.find(
                        self.outer.THINK_START
                    )

                    if pos >= 0:

                        before = (
                            self.buffer[:pos]
                        )

                        if before:

                            self.emit_answer(
                                before
                            )

                        self.buffer = (
                            self.buffer[
                                pos
                                + len(
                                    self.outer.THINK_START
                                ):
                            ]
                        )

                        self.state = (
                            "thinking"
                        )

                        continue

                    # --------------------------------------------------------
                    # 保留可能的 <think> 前缀
                    # --------------------------------------------------------

                    keep = (
                        len(
                            self.outer.THINK_START
                        )
                        - 1
                    )

                    if (
                        len(self.buffer)
                        > keep
                    ):

                        safe_len = (
                            len(self.buffer)
                            - keep
                        )

                        safe = (
                            self.buffer[
                                :safe_len
                            ]
                        )

                        self.buffer = (
                            self.buffer[
                                safe_len:
                            ]
                        )

                        self.emit_answer(
                            safe
                        )

                    break

                # ============================================================
                # thinking
                # ============================================================

                elif (
                    self.state
                    == "thinking"
                ):

                    pos = self.buffer.find(
                        self.outer.THINK_END
                    )

                    if pos >= 0:

                        reasoning = (
                            self.buffer[:pos]
                        )

                        self.emit_reasoning(
                            reasoning
                        )

                        self.buffer = (
                            self.buffer[
                                pos
                                + len(
                                    self.outer.THINK_END
                                ):
                            ]
                        )

                        self.state = (
                            "answer"
                        )

                        continue

                    # --------------------------------------------------------
                    # 保留可能的 </think> 前缀
                    # --------------------------------------------------------

                    keep = (
                        len(
                            self.outer.THINK_END
                        )
                        - 1
                    )

                    if (
                        len(self.buffer)
                        > keep
                    ):

                        safe_len = (
                            len(self.buffer)
                            - keep
                        )

                        safe = (
                            self.buffer[
                                :safe_len
                            ]
                        )

                        self.buffer = (
                            self.buffer[
                                safe_len:
                            ]
                        )

                        self.emit_reasoning(
                            safe
                        )

                    break

                # ============================================================
                # answer
                # ============================================================

                else:

                    self.emit_answer(
                        self.buffer
                    )

                    self.buffer = ""

                    break

        # --------------------------------------------------------------------
        # flush
        # --------------------------------------------------------------------

        def finish(self):

            if not self.buffer:
                return

            if (
                self.state
                == "thinking"
            ):

                self.emit_reasoning(
                    self.buffer
                )

            else:

                self.emit_answer(
                    self.buffer
                )

            self.buffer = ""

        # --------------------------------------------------------------------
        # result
        # --------------------------------------------------------------------

        def result(
            self,
        ) -> Tuple[str, str]:

            return (
                "".join(
                    self.reasoning_parts
                ),
                "".join(
                    self.answer_parts
                ),
            )

    # ========================================================================
    # Primary solver
    # ========================================================================

    def generate_primary(
        self,
        problem: str,
    ) -> PrimaryResult:

        system_prompt = """
You are a rigorous reasoning assistant.

Your objective is correctness, not merely persuasive explanations.

For mathematical, algorithmic, and programming problems:

1. Derive the core solution from first principles.
2. Identify the key invariants or claims.
3. Test the core algorithm on the smallest non-trivial example.
4. Check important edge cases.
5. Make sure the final code exactly matches the explanation.
6. Check API names, variable scope, imports, types, and control flow.
7. Before producing the final answer, perform a consistency check.
8. Do not repeatedly reconsider an approach that has already been established.
9. Do not claim that code is compilable unless the code is internally consistent.

Think deeply, but avoid unnecessary exploration of unrelated alternatives.
""".strip()

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": problem,
            },
        ]

        print()
        print("=" * 80)
        print("PRIMARY GENERATION")
        print("=" * 80)

        parser = self.StreamParser(
            self,
            print_reasoning=True,
            print_answer=True,
        )

        raw_parts = []

        start = time.perf_counter()

        first_token_time = None

        finish_reason = ""

        result = (
            self.llm.create_chat_completion(
                messages=messages,

                max_tokens=(
                    self.max_new_tokens
                ),

                temperature=(
                    self.temperature
                ),

                top_p=self.top_p,

                top_k=self.top_k,

                repeat_penalty=(
                    self.repeat_penalty
                ),

                seed=self.seed,

                stream=True,

                # --------------------------------------------------------
                # 只能在 assistant message 真正结束时 stop
                #
                # 绝对不能加入 </think>
                # --------------------------------------------------------

                stop=[
                    self.IM_END,
                    self.EOS,
                ],
            )
        )

        for chunk in result:

            choices = chunk.get(
                "choices"
            )

            if not choices:
                continue

            choice = choices[0]

            delta = choice.get(
                "delta",
                {},
            )

            content = delta.get(
                "content"
            )

            if content:

                if (
                    first_token_time
                    is None
                ):

                    first_token_time = (
                        time.perf_counter()
                    )

                    ttft = (
                        first_token_time
                        - start
                    )

                    print(
                        f"\n[TTFT: {ttft:.2f}s]\n"
                    )

                raw_parts.append(
                    content
                )

                parser.feed(
                    content
                )

            reason = choice.get(
                "finish_reason"
            )

            if reason:
                finish_reason = (
                    reason
                )

        parser.finish()

        elapsed = (
            time.perf_counter()
            - start
        )

        reasoning, answer = (
            parser.result()
        )

        raw = "".join(
            raw_parts
        )

        print()
        print()
        print("=" * 80)
        print("PRIMARY GENERATION FINISHED")
        print("=" * 80)

        print(
            "Finish reason:",
            finish_reason,
        )

        print(
            "Elapsed:",
            f"{elapsed:.2f}s",
        )

        print(
            "Raw chars:",
            len(raw),
        )

        print(
            "Reasoning chars:",
            len(reasoning),
        )

        print(
            "Answer chars:",
            len(answer),
        )

        print("=" * 80)

        return PrimaryResult(
            reasoning=reasoning,
            answer=answer,
            raw=raw,
            finish_reason=finish_reason,
            elapsed=elapsed,
        )

    # ========================================================================
    # JSON helper
    # ========================================================================

    @staticmethod
    def parse_json(
        text: str,
    ) -> Optional[Dict[str, Any]]:

        if not text:
            return None

        text = text.strip()

        # ------------------------------------------------------------
        # 直接 JSON
        # ------------------------------------------------------------

        try:
            value = json.loads(text)

            if isinstance(
                value,
                dict,
            ):
                return value

        except json.JSONDecodeError:
            pass

        # ------------------------------------------------------------
        # ```json ... ```
        # ------------------------------------------------------------

        match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```",
            text,
            flags=re.DOTALL
            | re.IGNORECASE,
        )

        if match:

            try:
                value = json.loads(
                    match.group(1)
                )

                if isinstance(
                    value,
                    dict,
                ):
                    return value

            except json.JSONDecodeError:
                pass

        # ------------------------------------------------------------
        # 从第一个 { 到最后一个 }
        # ------------------------------------------------------------

        left = text.find("{")
        right = text.rfind("}")

        if (
            left >= 0
            and right > left
        ):

            try:

                value = json.loads(
                    text[left:right + 1]
                )

                if isinstance(
                    value,
                    dict,
                ):
                    return value

            except json.JSONDecodeError:
                pass

        return None

    # ========================================================================
    # Independent Solver
    # ========================================================================

    def independent_solver(
        self,
        problem: str,
    ) -> IndependentAnalysis:

        print()
        print("=" * 80)
        print("INDEPENDENT SOLVER")
        print("=" * 80)

        system_prompt = """
You are an independent expert solver.

Solve the problem independently.

You MUST NOT review or imitate another solution because you are not given one.

Your task is to establish the facts that another solution will later be checked against.

For algorithm/programming problems:

- derive the core algorithm independently;
- identify key correctness claims;
- test the smallest non-trivial instance;
- check edge cases;
- check implementation-level requirements;
- identify common API, scope, type, and logic mistakes.

Do NOT write a long final answer.

Return JSON only:

{
  "core_idea": "...",
  "key_claims": [
    "..."
  ],
  "expected_result": "...",
  "edge_cases": [
    "..."
  ],
  "risks": [
    "..."
  ]
}
""".strip()

        user_prompt = (
            "Problem:\n\n"
            + problem
        )

        raw = self._json_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=(
                self.independent_max_tokens
            ),
            temperature=0.3,
            top_p=0.9,
            top_k=20,
            seed=1001,
        )

        data = (
            self.parse_json(raw)
        )

        if data is None:

            print(
                "Independent solver returned invalid JSON."
            )

            return IndependentAnalysis(
                raw=raw,
                risks=[
                    "Invalid JSON from independent solver."
                ],
            )

        return IndependentAnalysis(
            core_idea=str(
                data.get(
                    "core_idea",
                    "",
                )
            ),

            key_claims=[
                str(x)
                for x in data.get(
                    "key_claims",
                    [],
                )
            ],

            expected_result=str(
                data.get(
                    "expected_result",
                    "",
                )
            ),

            edge_cases=[
                str(x)
                for x in data.get(
                    "edge_cases",
                    [],
                )
            ],

            risks=[
                str(x)
                for x in data.get(
                    "risks",
                    [],
                )
            ],

            raw=raw,
        )

    # ========================================================================
    # Generic JSON Completion
    # ========================================================================

    def _json_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
    ) -> str:

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        try:

            result = (
                self.llm.create_chat_completion(

                    messages=messages,

                    max_tokens=max_tokens,

                    temperature=temperature,

                    top_p=top_p,

                    top_k=top_k,

                    repeat_penalty=1.0,

                    seed=seed,

                    stream=False,

                    # ----------------------------------------------------
                    # llama-cpp-python 当前支持 JSON mode
                    # ----------------------------------------------------

                    response_format={
                        "type": "json_object",
                    },

                    stop=[
                        self.IM_END,
                        self.EOS,
                    ],
                )
            )

            content = (
                result["choices"][0]
                .get(
                    "message",
                    {},
                )
                .get(
                    "content",
                    "",
                )
            )

            return content

        except TypeError:

            # ------------------------------------------------------------
            # 兼容较旧的 llama-cpp-python
            #
            # 如果版本不支持 response_format，
            # 退回普通生成。
            # ------------------------------------------------------------

            fallback_system = (
                system_prompt
                + "\n\n"
                + "Return valid JSON only."
            )

            result = (
                self.llm.create_chat_completion(

                    messages=[
                        {
                            "role": "system",
                            "content": fallback_system,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],

                    max_tokens=max_tokens,

                    temperature=temperature,

                    top_p=top_p,

                    top_k=top_k,

                    repeat_penalty=1.0,

                    seed=seed,

                    stream=False,

                    stop=[
                        self.IM_END,
                        self.EOS,
                    ],
                )
            )

            return (
                result["choices"][0]
                .get(
                    "message",
                    {},
                )
                .get(
                    "content",
                    "",
                )
            )

    # ========================================================================
    # Adversarial Critic
    # ========================================================================

    def adversarial_critic(
        self,
        problem: str,
        candidate_answer: str,
        independent: IndependentAnalysis,
    ) -> CriticResult:

        print()
        print("=" * 80)
        print("ADVERSARIAL CRITIC")
        print("=" * 80)

        independent_summary = {
            "core_idea": (
                independent.core_idea
            ),
            "key_claims": (
                independent.key_claims
            ),
            "expected_result": (
                independent.expected_result
            ),
            "edge_cases": (
                independent.edge_cases
            ),
            "risks": independent.risks,
        }

        system_prompt = """
You are an adversarial correctness reviewer.

IMPORTANT:
You are NOT allowed to read the candidate's hidden reasoning.

Only the problem, a short independent solution, and the candidate's final answer are provided.

Do NOT assume the candidate is correct.

Your task is to actively try to DISPROVE the candidate.

For mathematical, algorithmic, and programming problems:

1. Compare the candidate with the independent solution.
2. Check the core algorithm independently.
3. Try the smallest non-trivial example.
4. Search for a counterexample.
5. Check invariants.
6. Check edge cases.
7. Check whether "legal" operations actually achieve the requested goal.
8. Check whether the code matches the explanation.
9. Check API names.
10. Check variable scope.
11. Check imports.
12. Check type compatibility.
13. Check obvious Java/Python/C++ syntax-level issues.
14. Check complexity claims.
15. Look for plausible-sounding but unsupported claims.

Do NOT give credit because the answer is long or has a formal-looking proof.

PASS only when you fail to find a material correctness problem.

Use:
PASS      = no material issue found
FAIL      = a concrete correctness issue exists
UNCERTAIN = insufficient evidence

Return JSON only:

{
  "verdict": "PASS | FAIL | UNCERTAIN",
  "confidence": 0.0,
  "critical_error": true,
  "agreement": true,
  "issues": [
    {
      "severity": "critical | major | minor",
      "claim": "...",
      "reason": "...",
      "counterexample": "..."
    }
  ]
}
""".strip()

        user_prompt = f"""
PROBLEM
=======

{problem}

INDEPENDENT SOLUTION
====================

{json.dumps(
    independent_summary,
    ensure_ascii=False,
    indent=2,
)}

CANDIDATE FINAL ANSWER
======================

{candidate_answer}

Perform an adversarial review.

Do not rewrite the candidate answer.
Do not merely summarize it.
Try to find a concrete reason it could be wrong.
""".strip()

        raw = self._json_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=(
                self.critic_max_tokens
            ),
            temperature=0.1,
            top_p=0.9,
            top_k=10,
            seed=2001,
        )

        data = self.parse_json(
            raw
        )

        if data is None:

            print(
                "Critic returned invalid JSON."
            )

            return CriticResult(
                verdict="UNCERTAIN",
                confidence=0.0,
                critical_error=True,
                agreement=False,
                issues=[
                    CriticIssue(
                        severity="critical",
                        claim="verifier output",
                        reason=(
                            "Critic returned invalid JSON."
                        ),
                    )
                ],
                raw=raw,
            )

        verdict = str(
            data.get(
                "verdict",
                "UNCERTAIN",
            )
        ).upper()

        if verdict not in {
            "PASS",
            "FAIL",
            "UNCERTAIN",
        }:
            verdict = "UNCERTAIN"

        try:
            confidence = float(
                data.get(
                    "confidence",
                    0.0,
                )
            )
        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        raw_issues = data.get(
            "issues",
            [],
        )

        issues = []

        if isinstance(
            raw_issues,
            list,
        ):

            for item in raw_issues:

                if not isinstance(
                    item,
                    dict,
                ):
                    continue

                issues.append(
                    CriticIssue(
                        severity=str(
                            item.get(
                                "severity",
                                "major",
                            )
                        ),
                        claim=str(
                            item.get(
                                "claim",
                                "",
                            )
                        ),
                        reason=str(
                            item.get(
                                "reason",
                                "",
                            )
                        ),
                        counterexample=str(
                            item.get(
                                "counterexample",
                                "",
                            )
                        ),
                    )
                )

        critical_error = bool(
            data.get(
                "critical_error",
                verdict == "FAIL",
            )
        )

        agreement = bool(
            data.get(
                "agreement",
                False,
            )
        )

        print(
            "Verdict     :",
            verdict,
        )

        print(
            "Confidence  :",
            confidence,
        )

        print(
            "Issues      :",
            len(issues),
        )

        return CriticResult(
            verdict=verdict,
            confidence=confidence,
            critical_error=critical_error,
            agreement=agreement,
            issues=issues,
            raw=raw,
        )

    # ========================================================================
    # Static Checker
    # ========================================================================

    @staticmethod
    def extract_code_blocks(
        answer: str,
    ) -> List[Tuple[str, str]]:

        result = []

        pattern = re.compile(
            r"```([A-Za-z0-9_+\-#]*)\s*\n(.*?)```",
            flags=re.DOTALL,
        )

        for match in pattern.finditer(
            answer
        ):

            language = (
                match.group(1)
                or ""
            ).lower()

            code = match.group(2)

            result.append(
                (
                    language,
                    code,
                )
            )

        return result

    # ========================================================================
    # Static Java checker
    # ========================================================================

    @staticmethod
    def static_java_check(
        problem: str,
        answer: str,
    ) -> List[StaticIssue]:

        issues = []

        blocks = (
            VibeThinkerGGUF.extract_code_blocks(
                answer
            )
        )

        java_blocks = []

        for language, code in blocks:

            if language in {
                "java",
                "java17",
                "",
            }:

                if (
                    "class " in code
                    or "public static void main"
                    in code
                ):

                    java_blocks.append(
                        code
                    )

        if not java_blocks:

            return issues

        code = "\n\n".join(
            java_blocks
        )

        # --------------------------------------------------------------------
        # 1. Integer.bitLength
        # --------------------------------------------------------------------

        if re.search(
            r"\bInteger\.bitLength\s*\(",
            code,
        ):

            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-api",
                    message=(
                        "Integer.bitLength() "
                        "is not a Java API. "
                        "For this use case, "
                        "Integer.numberOfTrailingZeros() "
                        "or a leading-zero-based calculation "
                        "would be appropriate."
                    ),
                )
            )

        # --------------------------------------------------------------------
        # 2. Stack import
        # --------------------------------------------------------------------

        uses_stack = bool(
            re.search(
                r"\bStack\s*<",
                code,
            )
        )

        imports_stack = (
            "import java.util.Stack;"
            in code
        )

        if (
            uses_stack
            and not imports_stack
        ):

            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-import",
                    message=(
                        "Stack is used but "
                        "java.util.Stack is not imported."
                    ),
                )
            )

        # --------------------------------------------------------------------
        # 3. Deque import
        # --------------------------------------------------------------------

        uses_deque = bool(
            re.search(
                r"\bDeque\s*<",
                code,
            )
        )

        imports_deque = (
            "import java.util.Deque;"
            in code
        )

        if (
            uses_deque
            and not imports_deque
        ):

            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-import",
                    message=(
                        "Deque is used but "
                        "java.util.Deque is not imported."
                    ),
                )
            )

        # --------------------------------------------------------------------
        # 4. ArrayDeque
        # --------------------------------------------------------------------

        uses_array_deque = (
            "ArrayDeque"
            in code
        )

        imports_array_deque = (
            "import java.util.ArrayDeque;"
            in code
        )

        if (
            uses_array_deque
            and not imports_array_deque
        ):

            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-import",
                    message=(
                        "ArrayDeque is used but "
                        "java.util.ArrayDeque is not imported."
                    ),
                )
            )

        # --------------------------------------------------------------------
        # 5. Obvious try-scope issue
        #
        # 只做高置信度提示，不假装这是完整 Java parser。
        # --------------------------------------------------------------------

        if re.search(
            r"try\s*\{[\s\S]{0,500}"
            r"\bint\s+([A-Za-z_]\w*)\s*="
            r"[\s\S]{0,500}"
            r"\}\s*catch",
            code,
        ):

            local_match = re.search(
                r"try\s*\{[\s\S]{0,500}"
                r"\bint\s+([A-Za-z_]\w*)\s*="
                r"[\s\S]{0,500}"
                r"\}\s*catch",
                code,
            )

            if local_match:

                variable = (
                    local_match.group(1)
                )

                after_try = code[
                    local_match.end():
                ]

                if re.search(
                    rf"\b{re.escape(variable)}\b",
                    after_try,
                ):

                    issues.append(
                        StaticIssue(
                            severity="critical",
                            category="java-scope",
                            message=(
                                f"Variable '{variable}' "
                                f"appears to be declared inside "
                                f"a try block but used afterwards; "
                                f"this is likely a scope error."
                            ),
                        )
                    )

        # --------------------------------------------------------------------
        # 6. Tower of Hanoi move-count overflow
        # --------------------------------------------------------------------

        if (
            "1 << n"
            in code
            and
            re.search(
                r"Tower\s+of\s+Hanoi"
                r"|Hanoi",
                problem,
                flags=re.IGNORECASE,
            )
        ):

            if not re.search(
                r"n\s*(?:<|<=)\s*3[01]"
                r"|n\s*>=\s*31"
                r"|long\s+totalMoves"
                r"|1L\s*<<\s*n",
                code,
            ):

                issues.append(
                    StaticIssue(
                        severity="minor",
                        category="integer-overflow",
                        message=(
                            "The code uses int-based 1 << n "
                            "for Tower of Hanoi move count "
                            "without an obvious guard against "
                            "large n. This can overflow for n >= 31."
                        ),
                    )
                )

        # --------------------------------------------------------------------
        # 7. Basic brace balance
        # --------------------------------------------------------------------

        if (
            code.count("{")
            != code.count("}")
        ):

            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-syntax",
                    message=(
                        "Unbalanced '{' and '}' "
                        "in the extracted Java code."
                    ),
                )
            )

        # --------------------------------------------------------------------
        # 8. Basic class presence
        # --------------------------------------------------------------------

        if not re.search(
            r"\bclass\s+[A-Za-z_]\w*",
            code,
        ):

            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-structure",
                    message=(
                        "No Java class declaration "
                        "was detected."
                    ),
                )
            )

        return issues

    # ========================================================================
    # General static check
    # ========================================================================

    def static_check(
        self,
        problem: str,
        answer: str,
    ) -> List[StaticIssue]:

        issues = []

        if not answer.strip():

            issues.append(
                StaticIssue(
                    severity="critical",
                    category="answer",
                    message=(
                        "Final answer is empty."
                    ),
                )
            )

            return issues

        # --------------------------------------------------------------------
        # Java
        # --------------------------------------------------------------------

        if re.search(
            r"\bJava\b",
            problem,
            flags=re.IGNORECASE,
        ):

            issues.extend(
                self.static_java_check(
                    problem=problem,
                    answer=answer,
                )
            )

        # --------------------------------------------------------------------
        # Generic obvious contradiction:
        #
        # "No recursion" + explicit recursive-looking self call.
        # --------------------------------------------------------------------

        if re.search(
            r"without\s+recursion"
            r"|do\s+not\s+use\s+recursion"
            r"|non[- ]recursive",
            problem,
            flags=re.IGNORECASE,
        ):

            code_blocks = (
                self.extract_code_blocks(
                    answer
                )
            )

            for _, code in code_blocks:

                method_names = re.findall(
                    r"(?:void|int|long|boolean|"
                    r"String|double|float|"
                    r"static\s+[\w<>,\[\]]+)"
                    r"\s+([A-Za-z_]\w*)\s*\(",
                    code,
                )

                for method_name in set(
                    method_names
                ):

                    body_calls = re.findall(
                        rf"\b{re.escape(method_name)}\s*\(",
                        code,
                    )

                    if len(body_calls) > 1:

                        issues.append(
                            StaticIssue(
                                severity="major",
                                category="recursion",
                                message=(
                                    f"Method '{method_name}' "
                                    f"appears to call itself or "
                                    f"there may be a recursive call. "
                                    f"Static inspection should verify it."
                                ),
                            )
                        )

                        break

        return issues

    # ========================================================================
    # Decision
    # ========================================================================

    @staticmethod
    def decide(
        critic: CriticResult,
        static_issues: List[StaticIssue],
    ) -> bool:

        # --------------------------------------------------------------------
        # Any critical static issue -> FAIL
        # --------------------------------------------------------------------

        for issue in static_issues:

            if issue.severity == "critical":

                return False

        # --------------------------------------------------------------------
        # Critical critic error -> FAIL
        # --------------------------------------------------------------------

        if critic.critical_error:

            return False

        # --------------------------------------------------------------------
        # UNCERTAIN never counts as PASS
        # --------------------------------------------------------------------

        if critic.verdict != "PASS":

            return False

        # --------------------------------------------------------------------
        # Low confidence -> FAIL
        # --------------------------------------------------------------------

        if critic.confidence < 0.85:

            return False

        # --------------------------------------------------------------------
        # If critic strongly disagrees with independent solution
        # --------------------------------------------------------------------

        if not critic.agreement:

            # 不直接 PASS
            return False

        return True

    # ========================================================================
    # Correction
    # ========================================================================

    def generate_correction(
        self,
        problem: str,
        candidate_answer: str,
        independent: IndependentAnalysis,
        critic: CriticResult,
        static_issues: List[StaticIssue],
    ) -> PrimaryResult:

        print()
        print("=" * 80)
        print("CORRECTION GENERATION")
        print("=" * 80)

        independent_summary = {
            "core_idea": (
                independent.core_idea
            ),
            "key_claims": (
                independent.key_claims
            ),
            "expected_result": (
                independent.expected_result
            ),
            "edge_cases": (
                independent.edge_cases
            ),
            "risks": independent.risks,
        }

        critic_issues = []

        for item in critic.issues:

            critic_issues.append(
                {
                    "severity": (
                        item.severity
                    ),
                    "claim": item.claim,
                    "reason": item.reason,
                    "counterexample": (
                        item.counterexample
                    ),
                }
            )

        static_issue_data = []

        for item in static_issues:

            static_issue_data.append(
                {
                    "severity": (
                        item.severity
                    ),
                    "category": (
                        item.category
                    ),
                    "message": (
                        item.message
                    ),
                }
            )

        system_prompt = """
You are a meticulous correction solver.

The previous candidate answer failed an adversarial review.

You must NOT defend the previous answer.

Re-derive the solution from first principles.

Requirements:

1. Solve the original problem independently.
2. Explicitly address every identified issue.
3. Test the key algorithm on a small non-trivial example.
4. Check edge cases.
5. Check API names.
6. Check variable scope.
7. Check imports.
8. Check type compatibility.
9. Ensure the final code matches the explanation.
10. Do not simply patch the old answer if its core approach is wrong.
11. Produce one complete final answer.

Use <think>...</think> for your reasoning.
After </think>, output the final answer.
""".strip()

        user_prompt = f"""
ORIGINAL PROBLEM
================

{problem}

PREVIOUS CANDIDATE
==================

{candidate_answer}

INDEPENDENT SOLUTION SUMMARY
============================

{json.dumps(
    independent_summary,
    ensure_ascii=False,
    indent=2,
)}

ADVERSARIAL ISSUES
==================

{json.dumps(
    critic_issues,
    ensure_ascii=False,
    indent=2,
)}

STATIC ISSUES
=============

{json.dumps(
    static_issue_data,
    ensure_ascii=False,
    indent=2,
)}

Now solve the problem again and produce a corrected complete answer.
""".strip()

        parser = self.StreamParser(
            self,
            print_reasoning=True,
            print_answer=True,
        )

        raw_parts = []

        start = time.perf_counter()

        first_token_time = None

        finish_reason = ""

        result = (
            self.llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],

                max_tokens=(
                    self.correction_max_tokens
                ),

                # correction 比 Primary 更保守
                temperature=0.6,

                top_p=0.95,

                top_k=0,

                repeat_penalty=1.0,

                seed=-1,

                stream=True,

                stop=[
                    self.IM_END,
                    self.EOS,
                ],
            )
        )

        for chunk in result:

            choices = chunk.get(
                "choices"
            )

            if not choices:
                continue

            choice = choices[0]

            content = (
                choice
                .get("delta", {})
                .get("content")
            )

            if content:

                if (
                    first_token_time
                    is None
                ):

                    first_token_time = (
                        time.perf_counter()
                    )

                raw_parts.append(
                    content
                )

                parser.feed(
                    content
                )

            reason = choice.get(
                "finish_reason"
            )

            if reason:

                finish_reason = (
                    reason
                )

        parser.finish()

        elapsed = (
            time.perf_counter()
            - start
        )

        reasoning, answer = (
            parser.result()
        )

        raw = "".join(
            raw_parts
        )

        print()
        print("=" * 80)
        print("CORRECTION FINISHED")
        print("=" * 80)

        print(
            "Finish reason:",
            finish_reason,
        )

        print(
            "Elapsed:",
            f"{elapsed:.2f}s",
        )

        return PrimaryResult(
            reasoning=reasoning,
            answer=answer,
            raw=raw,
            finish_reason=finish_reason,
            elapsed=elapsed,
        )

    # ========================================================================
    # Verification Pipeline
    # ========================================================================

    def verify_candidate(
        self,
        problem: str,
        candidate_answer: str,
    ) -> VerificationResult:

        # ====================================================================
        # 1. Independent solver
        #
        # 注意：
        # 不把 Primary reasoning 给它。
        # ====================================================================

        independent = (
            self.independent_solver(
                problem
            )
        )

        # ====================================================================
        # 2. Static checker
        #
        # 不运行代码。
        # ====================================================================

        static_issues = (
            self.static_check(
                problem=problem,
                answer=candidate_answer,
            )
        )

        # ====================================================================
        # 3. Adversarial critic
        #
        # 只看 candidate answer，
        # 不看 Primary reasoning。
        # ====================================================================

        critic = (
            self.adversarial_critic(
                problem=problem,
                candidate_answer=candidate_answer,
                independent=independent,
            )
        )

        passed = self.decide(
            critic=critic,
            static_issues=static_issues,
        )

        print()
        print("=" * 80)
        print("VERIFICATION RESULT")
        print("=" * 80)

        print(
            "PASS:",
            passed,
        )

        print(
            "Critic:",
            critic.verdict,
        )

        print(
            "Confidence:",
            critic.confidence,
        )

        print(
            "Static issues:",
            len(static_issues),
        )

        for item in static_issues:

            print(
                f"[{item.severity}] "
                f"{item.category}: "
                f"{item.message}"
            )

        for item in critic.issues:

            print(
                f"[{item.severity}] "
                f"{item.reason}"
            )

        print("=" * 80)

        return VerificationResult(
            passed=passed,
            independent=independent,
            critic=critic,
            static_issues=static_issues,
        )

    # ========================================================================
    # Main inference
    # ========================================================================

    def infer(
        self,
        problem: str,
    ) -> Dict[str, Any]:

        # ====================================================================
        # PRIMARY
        # ====================================================================

        primary = (
            self.generate_primary(
                problem
            )
        )

        # --------------------------------------------------------------------
        # Primary has no final answer
        # --------------------------------------------------------------------

        if not primary.answer.strip():

            print()
            print("=" * 80)
            print(
                "PRIMARY DID NOT PRODUCE A FINAL ANSWER"
            )
            print("=" * 80)

            # 不人工补 </think>
            #
            # 直接进入 correction。
            #
            # correction 从 problem 重新生成，
            # 而不是把 incomplete reasoning 当成答案。
            #
            correction = (
                self.generate_correction(
                    problem=problem,
                    candidate_answer=primary.raw,
                    independent=IndependentAnalysis(),
                    critic=CriticResult(
                        verdict="FAIL",
                        confidence=0.0,
                        critical_error=True,
                        agreement=False,
                        issues=[
                            CriticIssue(
                                severity="critical",
                                claim="final answer",
                                reason=(
                                    "Primary generation "
                                    "did not produce a final answer."
                                ),
                            )
                        ],
                        raw="",
                    ),
                    static_issues=[
                        StaticIssue(
                            severity="critical",
                            category="generation",
                            message=(
                                "Primary generation "
                                "did not reach a final answer."
                            ),
                        )
                    ],
                )
            )

            primary = correction

        # ====================================================================
        # Verification disabled
        # ====================================================================

        if not self.enable_verification:

            return {
                "reasoning": primary.reasoning,
                "answer": primary.answer,
                "raw": primary.raw,
                "verified": False,
                "verification": None,
            }

        # ====================================================================
        # First verification
        # ====================================================================

        verification = (
            self.verify_candidate(
                problem=problem,
                candidate_answer=primary.answer,
            )
        )

        # ====================================================================
        # PASS
        # ====================================================================

        if verification.passed:

            print()
            print("=" * 80)
            print(
                "FINAL ANSWER VERIFIED"
            )
            print("=" * 80)

            return {
                "reasoning": primary.reasoning,
                "answer": primary.answer,
                "raw": primary.raw,
                "verified": True,
                "verification": verification,
            }

        # ====================================================================
        # Correction loop
        # ====================================================================

        current = primary

        current_verification = (
            verification
        )

        for round_index in range(
            self.max_corrections
        ):

            print()
            print("=" * 80)
            print(
                f"CORRECTION "
                f"{round_index + 1}/"
                f"{self.max_corrections}"
            )
            print("=" * 80)

            current = (
                self.generate_correction(
                    problem=problem,

                    candidate_answer=(
                        current.answer
                    ),

                    independent=(
                        current_verification
                        .independent
                    ),

                    critic=(
                        current_verification
                        .critic
                    ),

                    static_issues=(
                        current_verification
                        .static_issues
                    ),
                )
            )

            # ---------------------------------------------------------------
            # Re-check
            # ---------------------------------------------------------------

            current_verification = (
                self.verify_candidate(
                    problem=problem,
                    candidate_answer=current.answer,
                )
            )

            if (
                current_verification.passed
            ):

                print()
                print("=" * 80)
                print(
                    "CORRECTED ANSWER VERIFIED"
                )
                print("=" * 80)

                return {
                    "reasoning": (
                        current.reasoning
                    ),
                    "answer": (
                        current.answer
                    ),
                    "raw": current.raw,
                    "verified": True,
                    "verification": (
                        current_verification
                    ),
                }

        # ====================================================================
        # Still failed
        #
        # 不把未通过的答案伪装成 verified。
        # ====================================================================

        print()
        print("=" * 80)
        print(
            "WARNING: FINAL ANSWER NOT VERIFIED"
        )
        print("=" * 80)

        return {
            "reasoning": current.reasoning,
            "answer": current.answer,
            "raw": current.raw,
            "verified": False,
            "verification": (
                current_verification
            ),
        }

    # ========================================================================
    # infer_text
    # ========================================================================

    def infer_text(
        self,
        prompt: str,
    ) -> str:

        result = self.infer(
            prompt
        )

        return result["answer"]


# ============================================================================
# main
# ============================================================================

if __name__ == "__main__":

    model_path = (
        r"F:\modelRepository"
        r"\VibeThinker-3B.Q5_K_M.gguf"
    )

    # ------------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------------

    model = VibeThinkerGGUF(

        model_path=model_path,

        # --------------------------------------------------------------------
        # 你的模型支持 131072 context，
        # 但本地环境先使用 32768。
        # --------------------------------------------------------------------

        n_ctx=32768,

        # --------------------------------------------------------------------
        # Primary 总生成预算
        #
        # reasoning + answer
        # --------------------------------------------------------------------

        max_new_tokens=24576,

        # --------------------------------------------------------------------
        # CPU
        #
        # 你当前日志中 n_gpu_layers=0，
        # 所以这里保持 CPU。
        #
        # 如果以后 CUDA 版环境确认没问题：
        #
        # n_gpu_layers=-1
        # --------------------------------------------------------------------

        n_gpu_layers=0,

        # --------------------------------------------------------------------
        # batch
        # --------------------------------------------------------------------

        n_batch=512,

        # --------------------------------------------------------------------
        # Primary sampling
        # --------------------------------------------------------------------

        temperature=1.0,

        top_p=0.95,

        top_k=0,

        repeat_penalty=1.0,

        seed=-1,

        # --------------------------------------------------------------------
        # Verification
        # --------------------------------------------------------------------

        enable_verification=True,

        # Independent solver
        independent_max_tokens=2048,

        # Adversarial critic
        critic_max_tokens=2048,

        # Correction
        correction_max_tokens=16384,

        # 最多一次 correction
        max_corrections=1,

        verbose=True,
    )

    # ------------------------------------------------------------------------
    # 测试问题
    # ------------------------------------------------------------------------

    prompt = """
Write a non-recursive Java implementation
of the Tower of Hanoi.

Requirements:
1. Do not use recursion.
2. Provide complete Java code.
3. Explain why the implementation works.
4. The code must be directly compilable.
5. Verify the algorithm manually for n = 3
   before giving the final answer.
"""

    # ------------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------------

    result = model.infer(
        prompt
    )

    # ------------------------------------------------------------------------
    # Final
    # ------------------------------------------------------------------------

    print()
    print()
    print("=" * 80)
    print("FINAL RESULT")
    print("=" * 80)

    print()
    print(
        "Verified:",
        result["verified"],
    )

    print()
    print("----- FINAL ANSWER -----")
    print()

    print(
        result["answer"]
    )

    print()

    if result["verification"]:

        print(
            "----- VERIFICATION SUMMARY -----"
        )

        verification = (
            result["verification"]
        )

        print(
            "Critic verdict:",
            verification.critic.verdict,
        )

        print(
            "Critic confidence:",
            verification.critic.confidence,
        )

        print(
            "Static issues:",
            len(
                verification.static_issues
            ),
        )

        for issue in (
            verification.static_issues
        ):

            print(
                f"[{issue.severity}] "
                f"{issue.message}"
            )

        for issue in (
            verification.critic.issues
        ):

            print(
                f"[{issue.severity}] "
                f"{issue.reason}"
            )

    print()
    print("=" * 80)