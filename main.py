
# -*- coding: utf-8 -*-

"""
VibeThinker-3B FULL Transformers inference + verification pipeline.

本版本针对：
1. F:\\modelRepository\\VibeThinker-3B 完整 Transformers 模型
2. GTX 1050 Ti 4GB + device_map="auto" 的 CPU/GPU offload 环境
3. 防止 Primary 未完成 reasoning 被再次塞入 Correction，造成超长 attention OOM
4. 限制 verifier / correction 输入长度
5. 保留 <think>...</think> 流式输出
6. 保留 Independent Solver / Adversarial Critic / Static Checker / Correction
7. 不执行用户或模型生成的代码，不进行 runtime validation
"""

import gc
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
)


# =============================================================================
# 数据结构
# =============================================================================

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
                f"[{item.severity}] {item.reason}"
            )

        for item in self.static_issues:
            result.append(
                f"[{item.severity}] {item.message}"
            )

        return result


# =============================================================================
# VibeThinker-3B Transformers
# =============================================================================

class VibeThinkerTransformers:
    THINK_START = "<think>"
    THINK_END = "</think>"
    IM_END = "<|im_end|>"

    def __init__(
        self,
        model_path: str = r"F:\modelRepository\VibeThinker-3B",

        # ---------------------------------------------------------------------
        # 显存安全
        # ---------------------------------------------------------------------
        # 你的 GTX 1050 Ti 只有 4GB。
        # 这里不再默认 32768，避免 verifier / correction 产生巨大 attention。
        context_length: int = 8192,

        # Primary reasoning + answer 总预算。
        # 不是越大越准确；过大容易出现 reasoning loop。
        max_new_tokens: int = 6144,

        # ---------------------------------------------------------------------
        # dtype / device
        # ---------------------------------------------------------------------
        dtype: str = "float16",
        device_map: str = "auto",
        low_cpu_mem_usage: bool = True,

        # ---------------------------------------------------------------------
        # generation
        # ---------------------------------------------------------------------
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        use_cache: bool = True,

        # ---------------------------------------------------------------------
        # verification
        # ---------------------------------------------------------------------
        enable_verification: bool = True,

        independent_max_tokens: int = 768,
        critic_max_tokens: int = 1024,
        correction_max_tokens: int = 4096,
        recovery_max_tokens: int = 6144,
        max_corrections: int = 1,

        # verifier 看不到 Primary reasoning，只看精简后的 candidate answer。
        verifier_candidate_tokens: int = 3072,

        # 防止异常情况下 prompt 无限膨胀。
        max_problem_tokens: int = 1536,

        # ---------------------------------------------------------------------
        # attention backend
        # ---------------------------------------------------------------------
        # 对 GTX 1050 Ti 不强制 Flash Attention。
        # SDPA + 短 prompt 对当前环境更稳。
        attn_implementation: str = "sdpa",

        verbose: bool = True,
    ):
        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"完整模型目录不存在：\n{model_path}"
            )

        config_path = os.path.join(model_path, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"模型目录中没有 config.json：\n{config_path}"
            )

        if context_length <= 0:
            raise ValueError("context_length 必须 > 0")

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须 > 0")

        self.model_path = model_path
        self.context_length = context_length
        self.max_new_tokens = max_new_tokens

        self.requested_dtype = dtype
        self.device_map = device_map
        self.low_cpu_mem_usage = low_cpu_mem_usage

        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self.use_cache = use_cache

        self.enable_verification = enable_verification

        self.independent_max_tokens = independent_max_tokens
        self.critic_max_tokens = critic_max_tokens
        self.correction_max_tokens = correction_max_tokens
        self.recovery_max_tokens = recovery_max_tokens
        self.max_corrections = max_corrections

        self.verifier_candidate_tokens = verifier_candidate_tokens
        self.max_problem_tokens = max_problem_tokens
        self.attn_implementation = attn_implementation
        self.verbose = verbose

        # ---------------------------------------------------------------------
        # dtype
        # ---------------------------------------------------------------------
        self.load_dtype = self._resolve_dtype(dtype)

        # ---------------------------------------------------------------------
        # CUDA memory safety
        # ---------------------------------------------------------------------
        # Windows/PyTorch 当前环境下 expandable_segments 可能不受支持，
        # 因此这里不强制设置 PYTORCH_CUDA_ALLOC_CONF。
        self._set_seed(self.seed)

        self._load_model()

    # =========================================================================
    # 基础工具
    # =========================================================================

    @staticmethod
    def _resolve_dtype(dtype: str) -> torch.dtype:
        value = str(dtype).lower().strip()

        if value in {"float16", "fp16", "half"}:
            return torch.float16

        if value in {"bfloat16", "bf16"}:
            return torch.bfloat16

        if value in {"float32", "fp32"}:
            return torch.float32

        raise ValueError(
            f"不支持的 dtype: {dtype}，可用 float16 / bfloat16 / float32"
        )

    @staticmethod
    def _set_seed(seed: Optional[int]):
        if seed is None:
            return

        import random

        random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _cleanup_cuda():
        gc.collect()

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def _model_input_device(self) -> torch.device:
        """
        device_map=auto 时：
        - embedding 通常位于第一个 GPU；
        - CPU offload 的 layer 会由 accelerate hooks 自动接管。

        因此 input_ids 送到 cuda:0 即可。
        """
        if torch.cuda.is_available():
            return torch.device("cuda:0")

        return torch.device("cpu")

    def _device_map_summary(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}

        hf_map = getattr(self.model, "hf_device_map", None)

        if isinstance(hf_map, dict):
            for key, value in hf_map.items():
                result[str(key)] = value

        return result

    # =========================================================================
    # 模型加载
    # =========================================================================

    def _load_model(self):
        print("=" * 80)
        print("Loading VibeThinker-3B FULL Transformers model")
        print("=" * 80)

        print("Model path       :", self.model_path)
        print("Context length   :", self.context_length)
        print("Max new tokens   :", self.max_new_tokens)
        print("Requested dtype  :", self.requested_dtype)
        print("Device map       :", self.device_map)
        print("Use cache        :", self.use_cache)
        print("Verification     :", self.enable_verification)
        print("Attention        :", self.attn_implementation)
        print("=" * 80)

        # ---------------------------------------------------------------------
        # Tokenizer
        # ---------------------------------------------------------------------
        print()
        print("Loading tokenizer ...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
            use_fast=True,
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ---------------------------------------------------------------------
        # Model
        # ---------------------------------------------------------------------
        print("Loading full model ...")

        start = time.perf_counter()

        model_kwargs: Dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": True,
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "device_map": self.device_map,
            "dtype": self.load_dtype,
        }

        # 某些旧 Transformers 版本可能不认识 attn_implementation。
        try:
            model_kwargs["attn_implementation"] = self.attn_implementation
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                **model_kwargs,
            )
        except TypeError:
            model_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                **model_kwargs,
            )

        self.model.eval()

        load_elapsed = time.perf_counter() - start

        # ---------------------------------------------------------------------
        # Context config
        # ---------------------------------------------------------------------
        config_max_position = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        self.model_max_position = (
            int(config_max_position)
            if config_max_position is not None
            else None
        )

        if (
            self.model_max_position is not None
            and self.context_length > self.model_max_position
        ):
            self.context_length = self.model_max_position

        self.input_device = self._model_input_device()

        print()
        print("=" * 80)
        print("Model loaded")
        print("=" * 80)
        print(f"Load time              : {load_elapsed:.2f}s")
        print(
            "Model max position    :",
            self.model_max_position,
        )
        print(
            "Effective context     :",
            self.context_length,
        )
        print(
            "Tokenizer vocab size  :",
            len(self.tokenizer),
        )
        print(
            "Model dtype           :",
            self.load_dtype,
        )
        print(
            "Input device          :",
            self.input_device,
        )
        print(
            "HF device map         :",
            self._device_map_summary(),
        )
        print("=" * 80)
        print()

    # =========================================================================
    # Prompt
    # =========================================================================

    def _normalize_messages(
        self,
        messages: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        if not messages:
            raise ValueError("messages 不能为空")

        result = []

        for item in messages:
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", ""))

            if role not in {"system", "user", "assistant"}:
                raise ValueError(
                    f"非法 role: {role}"
                )

            result.append(
                {
                    "role": role,
                    "content": content,
                }
            )

        return result

    def _build_tokenized_chat(
        self,
        messages: List[Dict[str, str]],
        max_input_tokens: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:

        messages = self._normalize_messages(messages)

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        if isinstance(input_ids, dict):
            model_inputs = input_ids
        else:
            model_inputs = {
                "input_ids": input_ids
            }

        if "attention_mask" not in model_inputs:
            model_inputs["attention_mask"] = torch.ones_like(
                model_inputs["input_ids"]
            )

        input_len = int(
            model_inputs["input_ids"].shape[-1]
        )

        # ---------------------------------------------------------------------
        # 输入过长时，保留“尾部”。
        #
        # 对 verifier / correction，尾部包含 candidate answer 的最终部分；
        # 对正常 problem，通常不会触发这里。
        # ---------------------------------------------------------------------
        if max_input_tokens is not None and input_len > max_input_tokens:
            input_ids_tensor = model_inputs["input_ids"]
            mask_tensor = model_inputs["attention_mask"]

            input_ids_tensor = input_ids_tensor[
                :,
                -max_input_tokens:
            ]

            mask_tensor = mask_tensor[
                :,
                -max_input_tokens:
            ]

            model_inputs["input_ids"] = input_ids_tensor
            model_inputs["attention_mask"] = mask_tensor

        # 再保证不能超出本地 context。
        current_len = int(
            model_inputs["input_ids"].shape[-1]
        )

        if current_len >= self.context_length:
            keep = max(1, self.context_length - 1)

            model_inputs["input_ids"] = model_inputs["input_ids"][
                :,
                -keep:
            ]

            model_inputs["attention_mask"] = (
                model_inputs["attention_mask"][:, -keep:]
            )

        for key in list(model_inputs.keys()):
            if isinstance(model_inputs[key], torch.Tensor):
                model_inputs[key] = model_inputs[key].to(
                    self.input_device
                )

        return model_inputs

    def _effective_max_new_tokens(
        self,
        input_len: int,
        requested: int,
    ) -> int:
        # 预留 1 个位置，避免边界错误。
        available = self.context_length - input_len - 1

        if available <= 0:
            return 1

        return max(
            1,
            min(
                int(requested),
                int(available),
            ),
        )

    # =========================================================================
    # Stream Parser
    # =========================================================================

    class StreamParser:
        def __init__(
            self,
            outer: "VibeThinkerTransformers",
            print_reasoning: bool = True,
            print_answer: bool = True,
        ):
            self.outer = outer

            self.state = "before_think"
            self.buffer = ""

            self.reasoning_parts: List[str] = []
            self.answer_parts: List[str] = []

            self.print_reasoning = print_reasoning
            self.print_answer = print_answer

            self.started_reasoning = False
            self.started_answer = False

        def emit_reasoning(self, text: str):
            if not text:
                return

            if self.print_reasoning and not self.started_reasoning:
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

            self.reasoning_parts.append(text)

        def emit_answer(self, text: str):
            if not text:
                return

            if self.print_answer and not self.started_answer:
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

            self.answer_parts.append(text)

        def feed(self, text: str):
            if not text:
                return

            # The streamer decodes with skip_special_tokens=False so the
            # <think> boundaries are preserved. Strip only ChatML boundary
            # tokens, which must never leak into the final answer.
            for special in (
                self.outer.IM_END,
                "<|endoftext|>",
                "<|im_start|>",
            ):
                text = text.replace(special, "")

            if not text:
                return

            self.buffer += text

            while True:

                # -------------------------------------------------------------
                # before_think
                # -------------------------------------------------------------
                if self.state == "before_think":
                    pos = self.buffer.find(
                        self.outer.THINK_START
                    )

                    if pos >= 0:
                        before = self.buffer[:pos]

                        if before:
                            # 没有 think 标签前的普通文本，作为 answer。
                            self.emit_answer(before)

                        self.buffer = self.buffer[
                            pos + len(self.outer.THINK_START):
                        ]

                        self.state = "thinking"
                        continue

                    keep = len(
                        self.outer.THINK_START
                    ) - 1

                    if len(self.buffer) > keep:
                        safe_len = len(self.buffer) - keep

                        safe = self.buffer[:safe_len]
                        self.buffer = self.buffer[safe_len:]

                        self.emit_answer(safe)

                    break

                # -------------------------------------------------------------
                # thinking
                # -------------------------------------------------------------
                if self.state == "thinking":
                    pos = self.buffer.find(
                        self.outer.THINK_END
                    )

                    if pos >= 0:
                        reasoning = self.buffer[:pos]

                        self.emit_reasoning(reasoning)

                        self.buffer = self.buffer[
                            pos + len(self.outer.THINK_END):
                        ]

                        self.state = "answer"
                        continue

                    keep = len(
                        self.outer.THINK_END
                    ) - 1

                    if len(self.buffer) > keep:
                        safe_len = len(self.buffer) - keep

                        safe = self.buffer[:safe_len]
                        self.buffer = self.buffer[safe_len:]

                        self.emit_reasoning(safe)

                    break

                # -------------------------------------------------------------
                # answer
                # -------------------------------------------------------------
                self.emit_answer(self.buffer)
                self.buffer = ""
                break

        def finish(self):
            if not self.buffer:
                return

            if self.state == "thinking":
                self.emit_reasoning(self.buffer)
            else:
                self.emit_answer(self.buffer)

            self.buffer = ""

        def result(self) -> Tuple[str, str]:
            return (
                "".join(self.reasoning_parts),
                "".join(self.answer_parts),
            )

    # =========================================================================
    # Generic generation
    # =========================================================================

    def _make_eos_ids(self) -> List[int]:
        ids = []

        if self.tokenizer.eos_token_id is not None:
            if isinstance(
                self.tokenizer.eos_token_id,
                (list, tuple),
            ):
                ids.extend(
                    int(x)
                    for x in self.tokenizer.eos_token_id
                )
            else:
                ids.append(
                    int(self.tokenizer.eos_token_id)
                )

        try:
            im_end_id = self.tokenizer.convert_tokens_to_ids(
                self.IM_END
            )

            if (
                im_end_id is not None
                and im_end_id >= 0
            ):
                ids.append(int(im_end_id))
        except Exception:
            pass

        # 去重
        return list(dict.fromkeys(ids))

    def _generation_kwargs(
        self,
        model_inputs: Dict[str, torch.Tensor],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        do_sample: bool,
        streamer: Optional[TextIteratorStreamer] = None,
    ) -> Dict[str, Any]:

        input_len = int(
            model_inputs["input_ids"].shape[-1]
        )

        actual_max_new_tokens = self._effective_max_new_tokens(
            input_len=input_len,
            requested=max_new_tokens,
        )

        kwargs: Dict[str, Any] = {
            **model_inputs,
            "max_new_tokens": actual_max_new_tokens,
            "do_sample": do_sample,
            "use_cache": self.use_cache,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        if self.tokenizer.eos_token_id is not None:
            kwargs["eos_token_id"] = self._make_eos_ids()

        if do_sample:
            kwargs["temperature"] = max(
                float(temperature),
                1e-5,
            )
            kwargs["top_p"] = float(top_p)

            # 0 = 关闭 top-k。
            if top_k > 0:
                kwargs["top_k"] = int(top_k)

        if streamer is not None:
            kwargs["streamer"] = streamer

        return kwargs

    def _generate_streaming(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        print_reasoning: bool = True,
        print_answer: bool = True,
        max_input_tokens: Optional[int] = None,
    ) -> PrimaryResult:

        model_inputs = self._build_tokenized_chat(
            messages,
            max_input_tokens=max_input_tokens,
        )

        input_len = int(
            model_inputs["input_ids"].shape[-1]
        )

        effective_max_new_tokens = self._effective_max_new_tokens(
            input_len=input_len,
            requested=max_new_tokens,
        )

        print()
        print("=" * 80)
        print("TRANSFORMERS STREAMING GENERATION")
        print("=" * 80)
        print("Prompt tokens       :", input_len)
        print("Generation budget   :", effective_max_new_tokens)
        print(
            "Context             :",
            self.context_length,
        )
        print(
            "Input device        :",
            self.input_device,
        )
        print("=" * 80)

        # 不设置短 timeout。
        #
        # 你的模型采用 device_map="auto"：
        # GPU 运行 15 层，CPU 运行 21 层。
        # 在这种 CPU/GPU offload 环境下，两个 token 之间超过 0.5 秒非常正常。
        #
        # 如果使用 timeout=0.5：
        #   queue.get(timeout=0.5)
        #       ↓
        #   _queue.Empty
        #       ↓
        #   原代码误把它当成 generate() 线程异常
        #
        # 这里使用阻塞式 streamer。
        # 真正的 generate() 异常由 worker_error 捕获，并通过 streamer.end()
        # 唤醒主线程。
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=False,
        )

        generation_kwargs = self._generation_kwargs(
            model_inputs=model_inputs,
            max_new_tokens=effective_max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=(temperature > 0.0),
            streamer=streamer,
        )

        parser = self.StreamParser(
            self,
            print_reasoning=print_reasoning,
            print_answer=print_answer,
        )

        raw_parts: List[str] = []

        worker_error: List[BaseException] = []

        start = time.perf_counter()
        first_token_time: Optional[float] = None

        def worker():
            try:
                with torch.inference_mode():
                    self.model.generate(
                        **generation_kwargs
                    )
            except BaseException as exc:
                # 这里只记录真正来自 generate() 的异常。
                # _queue.Empty 不会再从主线程误混进来。
                worker_error.append(exc)

                # 唤醒正在阻塞等待 streamer 的主线程。
                try:
                    streamer.end()
                except Exception:
                    pass

        thread = threading.Thread(
            target=worker,
            daemon=True,
        )

        thread.start()

        try:
            for new_text in streamer:
                if not new_text:
                    continue

                if first_token_time is None:
                    first_token_time = time.perf_counter()

                    ttft = (
                        first_token_time - start
                    )

                    print(
                        f"\n[TTFT: {ttft:.2f}s]\n"
                    )

                raw_parts.append(new_text)
                parser.feed(new_text)

        finally:
            # 正常结束 / worker 异常时都等待 worker 完整收尾。
            thread.join()

        parser.finish()

        if worker_error:
            self._cleanup_cuda()

            error = worker_error[0]

            raise RuntimeError(
                "Transformers generate() 线程失败："
                f" {error}"
            ) from error

        elapsed = time.perf_counter() - start

        reasoning, answer = parser.result()

        # ---------------------------------------------------------------------
        # 如果模型没有输出 </think>，这里不要人为补标签。
        # ---------------------------------------------------------------------
        if answer.strip():
            finish_reason = "stream_end"
        else:
            finish_reason = "no_final_answer"

        print()
        print()
        print("=" * 80)
        print("GENERATION FINISHED")
        print("=" * 80)
        print(
            "Finish reason   :",
            finish_reason,
        )
        print(
            "Elapsed         :",
            f"{elapsed:.2f}s",
        )
        print(
            "Raw chars       :",
            len("".join(raw_parts)),
        )
        print(
            "Reasoning chars :",
            len(reasoning),
        )
        print(
            "Answer chars    :",
            len(answer),
        )
        print("=" * 80)

        return PrimaryResult(
            reasoning=reasoning,
            answer=answer,
            raw="".join(raw_parts),
            finish_reason=finish_reason,
            elapsed=elapsed,
        )

    # =========================================================================
    # Primary
    # =========================================================================

    def generate_primary(
        self,
        problem: str,
    ) -> PrimaryResult:

        system_prompt = """
You are a rigorous reasoning assistant.

Your objective is correctness, not persuasive verbosity.

For mathematical, algorithmic, and programming problems:

1. Derive the core solution from first principles.
2. Identify the decisive invariant or correctness argument.
3. Test the core algorithm on the smallest non-trivial example.
4. Check important edge cases.
5. Ensure the final code exactly matches the explanation.
6. Check API names, imports, variable scope, types, and control flow.
7. Before the final answer, perform ONE concise consistency check.
8. Once the approach is established, STOP exploring alternatives.
9. Do not repeatedly restart the derivation.
10. Do not write "let me search memory" or repeatedly speculate about alternatives.
11. Do not claim code is compilable unless it is internally consistent.
12. The reasoning budget is limited; converge to the answer.

Output:
<think>reasoning</think>
final answer
""".strip()

        # problem 太长时只保留最后一部分可能破坏语义。
        # 正常问题通常远小于这个限制。
        problem = self._limit_problem(problem)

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

        return self._generate_streaming(
            messages=messages,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            print_reasoning=True,
            print_answer=True,
            max_input_tokens=self.max_problem_tokens,
        )

    # =========================================================================
    # Recovery
    # =========================================================================

    def generate_recovery(
        self,
        problem: str,
    ) -> PrimaryResult:

        """
        Primary 没产生 final answer 时的“干净恢复”。

        关键修复：
        不再把 primary.raw / primary.reasoning 放进 prompt。
        """

        system_prompt = """
You are a recovery solver.

The previous solver did not reach a final answer.
Ignore that incomplete attempt completely.

Solve the ORIGINAL problem from scratch.

Requirements:
1. Re-derive the core solution.
2. Test a small example.
3. Check edge cases.
4. Check code/API/scope/import/type consistency.
5. Do not discuss the previous failed reasoning.
6. Do not repeatedly explore alternative approaches.
7. Converge and produce one complete final answer.

Output:
<think>reasoning</think>
final answer
""".strip()

        problem = self._limit_problem(problem)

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
        print("CLEAN RECOVERY GENERATION")
        print("=" * 80)
        print(
            "IMPORTANT: previous Primary reasoning is NOT included."
        )

        return self._generate_streaming(
            messages=messages,
            max_new_tokens=self.recovery_max_tokens,
            temperature=0.7,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            print_reasoning=True,
            print_answer=True,
            max_input_tokens=self.max_problem_tokens,
        )

    # =========================================================================
    # JSON
    # =========================================================================

    @staticmethod
    def parse_json(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None

        text = text.strip()

        # 去掉 think
        match = re.search(
            r"<think>.*?</think>",
            text,
            flags=re.DOTALL,
        )

        if match:
            text = (
                text[:match.start()]
                + text[match.end():]
            ).strip()

        # 直接 JSON
        try:
            value = json.loads(text)

            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

        # Markdown JSON
        match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if match:
            try:
                value = json.loads(
                    match.group(1)
                )

                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass

        # 从第一个 { 到最后一个 }
        left = text.find("{")
        right = text.rfind("}")

        if left >= 0 and right > left:
            try:
                value = json.loads(
                    text[left:right + 1]
                )

                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass

        return None

    def _json_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: Optional[int],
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

        model_inputs = self._build_tokenized_chat(
            messages,
            max_input_tokens=min(
                self.context_length - 512,
                4096,
            ),
        )

        input_len = int(
            model_inputs["input_ids"].shape[-1]
        )

        actual_max = self._effective_max_new_tokens(
            input_len=input_len,
            requested=max_tokens,
        )

        do_sample = temperature > 0.0

        if seed is not None:
            self._set_seed(seed)

        try:
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=actual_max,
                    do_sample=do_sample,
                    temperature=max(
                        temperature,
                        1e-5,
                    ) if do_sample else 1.0,
                    top_p=top_p if do_sample else 1.0,
                    top_k=top_k if do_sample and top_k > 0 else 0,
                    repetition_penalty=1.0,
                    use_cache=self.use_cache,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self._make_eos_ids(),
                )

            generated_ids = output_ids[
                0,
                input_len:
            ]

            return self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=False,
            )

        except RuntimeError as exc:
            self._cleanup_cuda()
            raise RuntimeError(
                f"Verifier generation failed: {exc}"
            ) from exc

        finally:
            self._cleanup_cuda()

    # =========================================================================
    # Independent solver
    # =========================================================================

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

You are NOT given another solver's reasoning or answer.
Establish only the facts needed to check a later candidate.

For algorithm/programming problems:
- derive the core algorithm;
- identify key correctness claims;
- test the smallest non-trivial example;
- check important edge cases;
- identify likely implementation mistakes.

Do not write a long solution.

Return JSON only:

{
  "core_idea": "...",
  "key_claims": ["..."],
  "expected_result": "...",
  "edge_cases": ["..."],
  "risks": ["..."]
}
""".strip()

        raw = self._json_completion(
            system_prompt=system_prompt,
            user_prompt=(
                "PROBLEM\n\n"
                + self._limit_problem(problem)
            ),
            max_tokens=self.independent_max_tokens,
            temperature=0.2,
            top_p=0.9,
            top_k=20,
            seed=1001,
        )

        data = self.parse_json(raw)

        if data is None:
            print("Independent solver returned invalid JSON.")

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

    # =========================================================================
    # Candidate compression
    # =========================================================================

    def compact_candidate(
        self,
        answer: str,
    ) -> str:
        """
        Verification 不需要完整 reasoning。
        这里只接收 final answer。

        如果 candidate answer 很长：
        - 保留开头
        - 保留结尾
        - 不携带 Primary reasoning
        """

        if not answer.strip():
            return ""

        encoded = self.tokenizer.encode(
            answer,
            add_special_tokens=False,
        )

        limit = max(
            256,
            self.verifier_candidate_tokens,
        )

        if len(encoded) <= limit:
            return answer

        head = limit // 2
        tail = limit - head

        head_text = self.tokenizer.decode(
            encoded[:head],
            skip_special_tokens=False,
        )

        tail_text = self.tokenizer.decode(
            encoded[-tail:],
            skip_special_tokens=False,
        )

        return (
            head_text
            + "\n\n"
            "[... candidate answer truncated for verification ...]"
            "\n\n"
            + tail_text
        )

    # =========================================================================
    # Adversarial critic
    # =========================================================================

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
            "core_idea": independent.core_idea,
            "key_claims": independent.key_claims,
            "expected_result": independent.expected_result,
            "edge_cases": independent.edge_cases,
            "risks": independent.risks,
        }

        compact_answer = self.compact_candidate(
            candidate_answer
        )

        system_prompt = """
You are an adversarial correctness reviewer.

You are NOT allowed to read the candidate's hidden reasoning.

You only see:
1. the original problem,
2. a short independent solution,
3. the candidate final answer.

Do NOT assume the candidate is correct.

Actively try to disprove it.

Check:
1. core algorithm;
2. smallest non-trivial example;
3. edge cases;
4. invariants;
5. whether legal operations actually achieve the requested goal;
6. code vs explanation consistency;
7. API names;
8. imports;
9. variable scope;
10. type compatibility;
11. obvious syntax errors;
12. complexity claims;
13. unsupported claims.

PASS only when you fail to find a material problem.

Return JSON only:

{
  "verdict": "PASS | FAIL | UNCERTAIN",
  "confidence": 0.0,
  "critical_error": false,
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

{self._limit_problem(problem)}

INDEPENDENT SOLUTION
====================

{json.dumps(
    independent_summary,
    ensure_ascii=False,
    indent=2,
)}

CANDIDATE FINAL ANSWER
======================

{compact_answer}

Perform an adversarial review.
Do not rewrite the candidate answer.
Do not summarize it.
Try to identify concrete correctness issues.
""".strip()

        raw = self._json_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=self.critic_max_tokens,
            temperature=0.1,
            top_p=0.9,
            top_k=10,
            seed=2001,
        )

        data = self.parse_json(raw)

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

        issues: List[CriticIssue] = []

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
                        ).lower(),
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

    # =========================================================================
    # Static checker
    # =========================================================================

    @staticmethod
    def extract_code_blocks(
        answer: str,
    ) -> List[Tuple[str, str]]:

        result: List[Tuple[str, str]] = []

        pattern = re.compile(
            r"```([A-Za-z0-9_+#\-]*)\s*\n(.*?)```",
            flags=re.DOTALL,
        )

        for match in pattern.finditer(answer):
            language = (
                match.group(1) or ""
            ).lower()

            code = match.group(2)

            result.append(
                (
                    language,
                    code,
                )
            )

        return result

    @staticmethod
    def static_java_check(
        problem: str,
        answer: str,
    ) -> List[StaticIssue]:

        issues: List[StaticIssue] = []

        blocks = (
            VibeThinkerTransformers.extract_code_blocks(
                answer
            )
        )

        java_blocks = []

        for language, code in blocks:
            if language in {
                "java",
                "java17",
                "java21",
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

        # ---------------------------------------------------------------------
        # 1. 非法 API
        # ---------------------------------------------------------------------
        if re.search(
            r"\bInteger\.bitLength\s*\(",
            code,
        ):
            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-api",
                    message=(
                        "Integer.bitLength() 不是 Java Integer API。"
                        "该场景通常应使用 "
                        "Integer.numberOfTrailingZeros() "
                        "或合法的 bit-length 计算。"
                    ),
                )
            )

        # ---------------------------------------------------------------------
        # 2. Stack import
        # ---------------------------------------------------------------------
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

        if uses_stack and not imports_stack:
            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-import",
                    message=(
                        "代码使用 Stack，但没有导入 "
                        "java.util.Stack。"
                    ),
                )
            )

        # ---------------------------------------------------------------------
        # 3. Deque import
        # ---------------------------------------------------------------------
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

        if uses_deque and not imports_deque:
            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-import",
                    message=(
                        "代码使用 Deque，但没有导入 "
                        "java.util.Deque。"
                    ),
                )
            )

        # ---------------------------------------------------------------------
        # 4. ArrayDeque import
        # ---------------------------------------------------------------------
        if "ArrayDeque" in code and (
            "import java.util.ArrayDeque;"
            not in code
        ):
            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-import",
                    message=(
                        "代码使用 ArrayDeque，但没有导入 "
                        "java.util.ArrayDeque。"
                    ),
                )
            )

        # ---------------------------------------------------------------------
        # 5. 明显的 try scope 问题
        # ---------------------------------------------------------------------
        local_match = re.search(
            r"try\s*\{[\s\S]{0,800}"
            r"\bint\s+([A-Za-z_]\w*)\s*="
            r"[\s\S]{0,800}"
            r"\}\s*catch",
            code,
        )

        if local_match:
            variable = local_match.group(1)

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
                            f"变量 '{variable}' 看起来定义在 try "
                            f"内部，却在后续代码使用，可能发生 "
                            f"Java 作用域错误。"
                        ),
                    )
                )

        # ---------------------------------------------------------------------
        # 6. Hanoi int shift 溢出
        # ---------------------------------------------------------------------
        if (
            re.search(
                r"Tower\s+of\s+Hanoi|Hanoi",
                problem,
                flags=re.IGNORECASE,
            )
            and "1 << n" in code
        ):
            if not re.search(
                r"1L\s*<<\s*n"
                r"|long\s+totalMoves"
                r"|n\s*(?:<|<=)\s*30",
                code,
            ):
                issues.append(
                    StaticIssue(
                        severity="minor",
                        category="integer-overflow",
                        message=(
                            "Hanoi 代码使用 1 << n；"
                            "当 n 较大时 int 可能溢出。"
                        ),
                    )
                )

        # ---------------------------------------------------------------------
        # 7. 花括号
        # ---------------------------------------------------------------------
        if (
            code.count("{")
            != code.count("}")
        ):
            issues.append(
                StaticIssue(
                    severity="critical",
                    category="java-syntax",
                    message=(
                        "Java 代码花括号数量不匹配。"
                    ),
                )
            )

        # ---------------------------------------------------------------------
        # 8. class
        # ---------------------------------------------------------------------
        if not re.search(
            r"\bclass\s+[A-Za-z_]\w*",
            code,
        ):
            issues.append(
                StaticIssue(
                    severity="major",
                    category="java-structure",
                    message=(
                        "没有检测到 Java class 声明。"
                    ),
                )
            )

        return issues

    def static_check(
        self,
        problem: str,
        answer: str,
    ) -> List[StaticIssue]:

        issues: List[StaticIssue] = []

        if not answer.strip():
            issues.append(
                StaticIssue(
                    severity="critical",
                    category="answer",
                    message="Final answer is empty.",
                )
            )

            return issues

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

        return issues

    # =========================================================================
    # Decision
    # =========================================================================

    @staticmethod
    def decide(
        critic: CriticResult,
        static_issues: List[StaticIssue],
    ) -> bool:

        # static critical / major -> fail
        for issue in static_issues:
            if issue.severity in {
                "critical",
                "major",
            }:
                return False

        if critic.critical_error:
            return False

        if critic.verdict != "PASS":
            return False

        if critic.confidence < 0.80:
            return False

        for issue in critic.issues:
            if issue.severity in {
                "critical",
                "major",
            }:
                return False

        # 注意：
        # 不再要求 agreement=True 才通过。
        # agreement 只是辅助信息，不应该单独成为硬门槛。
        return True

    # =========================================================================
    # Correction
    # =========================================================================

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
            "core_idea": independent.core_idea,
            "key_claims": independent.key_claims,
            "expected_result": independent.expected_result,
            "edge_cases": independent.edge_cases,
            "risks": independent.risks,
        }

        critic_issues = [
            {
                "severity": item.severity,
                "claim": item.claim,
                "reason": item.reason,
                "counterexample": item.counterexample,
            }
            for item in critic.issues
        ]

        static_issue_data = [
            {
                "severity": item.severity,
                "category": item.category,
                "message": item.message,
            }
            for item in static_issues
        ]

        # ---------------------------------------------------------------------
        # 只传 final answer，不传 previous reasoning。
        # ---------------------------------------------------------------------
        compact_answer = self.compact_candidate(
            candidate_answer
        )

        system_prompt = """
You are a meticulous correction solver.

The candidate answer failed an adversarial review.

Do NOT defend the previous answer.

Re-derive the original problem.

Requirements:
1. Solve the original problem.
2. Explicitly address the identified issues.
3. Test a small non-trivial example.
4. Check edge cases.
5. Check API names.
6. Check variable scope.
7. Check imports.
8. Check types.
9. Ensure code matches explanation.
10. If the original approach is wrong, replace it.
11. Do not repeatedly explore alternatives.
12. Produce one complete final answer.

The previous hidden reasoning is not available and should not be reconstructed.

Output:
<think>reasoning</think>
final answer
""".strip()

        user_prompt = f"""
ORIGINAL PROBLEM
================

{self._limit_problem(problem)}

PREVIOUS FINAL ANSWER
=====================

{compact_answer}

INDEPENDENT SOLUTION
====================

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

Now solve the original problem again and produce a corrected complete answer.
""".strip()

        return self._generate_streaming(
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
            max_new_tokens=self.correction_max_tokens,
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            print_reasoning=True,
            print_answer=True,
            # 防止 correction prompt 过长。
            max_input_tokens=min(
                self.context_length - 1024,
                6144,
            ),
        )

    # =========================================================================
    # Verification
    # =========================================================================

    def verify_candidate(
        self,
        problem: str,
        candidate_answer: str,
    ) -> VerificationResult:

        print()
        print("=" * 80)
        print("VERIFICATION PIPELINE")
        print("=" * 80)

        independent = self.independent_solver(
            problem
        )

        static_issues = self.static_check(
            problem=problem,
            answer=candidate_answer,
        )

        critic = self.adversarial_critic(
            problem=problem,
            candidate_answer=candidate_answer,
            independent=independent,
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
            "PASS          :",
            passed,
        )
        print(
            "Critic        :",
            critic.verdict,
        )
        print(
            "Confidence    :",
            critic.confidence,
        )
        print(
            "Static issues :",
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

    # =========================================================================
    # Main inference
    # =========================================================================

    def infer(
        self,
        problem: str,
    ) -> Dict[str, Any]:

        # ---------------------------------------------------------------------
        # 1. Primary
        # ---------------------------------------------------------------------
        primary = self.generate_primary(
            problem
        )

        # ---------------------------------------------------------------------
        # 2. Primary 没有 final answer
        #
        # 修复：
        # 不把 primary.raw 传进 correction。
        # ---------------------------------------------------------------------
        if not primary.answer.strip():
            print()
            print("=" * 80)
            print(
                "PRIMARY DID NOT PRODUCE A FINAL ANSWER"
            )
            print("=" * 80)

            # 彻底清理 Primary 的 GPU cache。
            self._cleanup_cuda()

            # Clean recovery
            primary = self.generate_recovery(
                problem
            )

        # ---------------------------------------------------------------------
        # 3. 仍然没有答案
        # ---------------------------------------------------------------------
        if not primary.answer.strip():
            return {
                "reasoning": primary.reasoning,
                "answer": primary.answer,
                "raw": primary.raw,
                "verified": False,
                "verification": None,
                "status": "no_final_answer",
            }

        # ---------------------------------------------------------------------
        # 4. Verification disabled
        # ---------------------------------------------------------------------
        if not self.enable_verification:
            return {
                "reasoning": primary.reasoning,
                "answer": primary.answer,
                "raw": primary.raw,
                "verified": False,
                "verification": None,
                "status": "generated_only",
            }

        # ---------------------------------------------------------------------
        # 5. First verification
        # ---------------------------------------------------------------------
        verification = self.verify_candidate(
            problem=problem,
            candidate_answer=primary.answer,
        )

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
                "status": "verified",
            }

        # ---------------------------------------------------------------------
        # 6. Correction
        # ---------------------------------------------------------------------
        current = primary
        current_verification = verification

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

            self._cleanup_cuda()

            current = self.generate_correction(
                problem=problem,
                candidate_answer=current.answer,
                independent=current_verification.independent,
                critic=current_verification.critic,
                static_issues=current_verification.static_issues,
            )

            if not current.answer.strip():
                # Correction 也没产生答案。
                break

            self._cleanup_cuda()

            current_verification = self.verify_candidate(
                problem=problem,
                candidate_answer=current.answer,
            )

            if current_verification.passed:
                print()
                print("=" * 80)
                print(
                    "CORRECTED ANSWER VERIFIED"
                )
                print("=" * 80)

                return {
                    "reasoning": current.reasoning,
                    "answer": current.answer,
                    "raw": current.raw,
                    "verified": True,
                    "verification": current_verification,
                    "status": "corrected_verified",
                }

        # ---------------------------------------------------------------------
        # 7. 仍未通过
        # ---------------------------------------------------------------------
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
            "verification": current_verification,
            "status": "not_verified",
        }

    # =========================================================================
    # Problem length
    # =========================================================================

    def _limit_problem(
        self,
        problem: str,
    ) -> str:

        problem = str(problem).strip()

        if not problem:
            raise ValueError("problem 不能为空")

        ids = self.tokenizer.encode(
            problem,
            add_special_tokens=False,
        )

        if len(ids) <= self.max_problem_tokens:
            return problem

        # 问题过长时保留头尾。
        half = self.max_problem_tokens // 2

        head = self.tokenizer.decode(
            ids[:half],
            skip_special_tokens=False,
        )

        tail = self.tokenizer.decode(
            ids[-half:],
            skip_special_tokens=False,
        )

        return (
            head
            + "\n\n"
            "[... problem truncated ...]"
            "\n\n"
            + tail
        )

    # =========================================================================
    # 信息
    # =========================================================================

    def show_info(self):
        print()
        print("=" * 80)
        print("MODEL INFO")
        print("=" * 80)
        print(
            "Model path         :",
            self.model_path,
        )
        print(
            "Requested dtype    :",
            self.requested_dtype,
        )
        print(
            "Effective context  :",
            self.context_length,
        )
        print(
            "Max new tokens     :",
            self.max_new_tokens,
        )
        print(
            "Temperature        :",
            self.temperature,
        )
        print(
            "Top P              :",
            self.top_p,
        )
        print(
            "Top K              :",
            self.top_k,
        )
        print(
            "Repetition penalty :",
            self.repetition_penalty,
        )
        print(
            "Use cache          :",
            self.use_cache,
        )
        print(
            "Input device       :",
            self.input_device,
        )
        print(
            "Attention          :",
            self.attn_implementation,
        )
        print(
            "Streamer timeout   :",
            "blocking",
        )
        print(
            "Verifier candidate :",
            self.verifier_candidate_tokens,
            "tokens max",
        )
        print(
            "Verification       :",
            self.enable_verification,
        )
        print("=" * 80)
        print()


# =============================================================================
# main
# =============================================================================

if __name__ == "__main__":

    # -------------------------------------------------------------------------
    # 你的本地完整 VibeThinker-3B
    # -------------------------------------------------------------------------
    model_path = (
        r"F:\modelRepository\VibeThinker-3B"
    )

    # -------------------------------------------------------------------------
    # 重要：
    #
    # GTX 1050 Ti 4GB 不适合：
    #   context=32768
    #   max_new_tokens=24576
    #
    # 本版本先使用：
    #   context=8192
    #   max_new_tokens=6144
    #
    # 如果发现自己的复杂问题确实需要更多 token，
    # 再逐步调整，而不是一次性拉满。
    # -------------------------------------------------------------------------
    model = VibeThinkerTransformers(
        model_path=model_path,

        context_length=8192,
        max_new_tokens=6144,

        dtype="float16",
        device_map="auto",

        temperature=1.0,
        top_p=0.95,
        top_k=0,
        repetition_penalty=1.0,

        # None = 随机
        # 使用固定整数可以方便复现。
        seed=None,

        use_cache=True,

        enable_verification=True,

        independent_max_tokens=768,
        critic_max_tokens=1024,
        recovery_max_tokens=6144,
        correction_max_tokens=4096,
        max_corrections=1,

        # verifier 只看 final answer，
        # 不再看 Primary 24k reasoning。
        verifier_candidate_tokens=3072,

        max_problem_tokens=1536,

        attn_implementation="sdpa",

        verbose=True,
    )

    model.show_info()

    # -------------------------------------------------------------------------
    # 测试题
    # -------------------------------------------------------------------------
    prompt = """
Write a non-recursive Java implementation
of the Tower of Hanoi.

Requirements:
1. Do not use recursion.
2. Provide complete Java code.
3. Explain why the implementation works.
4. The code should be directly compilable.
5. Verify the algorithm manually for n = 3 before giving the final answer.
""".strip()

    # -------------------------------------------------------------------------
    # 推理
    # -------------------------------------------------------------------------
    result = model.infer(prompt)

    # -------------------------------------------------------------------------
    # 最终结果
    # -------------------------------------------------------------------------
    print()
    print()
    print("=" * 80)
    print("FINAL RESULT")
    print("=" * 80)

    print()
    print("----- Status -----")
    print()
    print(
        result.get(
            "status",
            "",
        )
    )

    print()
    print("----- Verified -----")
    print()
    print(
        result.get(
            "verified",
            False,
        )
    )

    print()
    print("----- Reasoning -----")
    print()

    print(
        result.get(
            "reasoning",
            "",
        )
    )

    print()
    print("----- Answer -----")
    print()

    print(
        result.get(
            "answer",
            "",
        )
    )
