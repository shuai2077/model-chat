# modelChat × Agent Harness：本地 VibeThinker 对接说明

本目录原有 [main.py](main.py) 是 **VibeThinker-3B 全精度 Transformers + 验证流水线**。现在新增了
[local_agent_server.py](local_agent_server.py)：一个可直接给 `E:\deepseekWorkDir\harness`
中的 Agent Harness 使用的 **OpenAI 兼容本地模型服务**。

它让 Agent 可以真正调用本机 VibeThinker-3B 完成推理、回答和工具调用，同时保持原 `main.py` 的
Verification Pipeline 用法不变。

## 快速开始

在 PyCharm 中可以直接运行 `local_agent_server.py`，或在终端执行（本任务使用的 PyCharm 解释器）：

```powershell
Set-Location 'D:\JetBrains\Pycharm Projects\modelChat'
& 'E:\Anaconda\Anaconda3\envs\pytorch\python.exe' -X utf8 local_agent_server.py `
  --host 127.0.0.1 --port 8000 --ctx 8192 --max-tokens 1024
```

启动后约 3–5 秒会看到：

```text
[local-agent] model ready in ...s (ctx=8192, gpu_layers=-1, threads=11, tool_mode=router)
[local-agent] listening on http://127.0.0.1:8000/v1  (model=vibethinker-3b-q5_k_m)
```

检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/models
```

随后在 Agent Harness 目录：

```powershell
Set-Location 'E:\deepseekWorkDir\harness'
Copy-Item local-model.env.example .env
npm run build

# 本地工具调用：get_current_time
node dist\cli.js --yes --no-mcp --no-subagent "现在几点？请调用 get_current_time 工具，然后告诉我。"

# 本地模型 + MCP echo 工具（默认加载 mcp.json）
node dist\cli.js --yes "请调用 mcp__demo__echo 工具，把 text 参数填 hello，然后只回复工具返回的内容"
```

`local-model.env.example` 的配置已经指向 `http://127.0.0.1:8000/v1`，并把压缩阈值降到了适合
8192 上下文的 `5000 / 1000`。本地服务不校验 `LLM_API_KEY`，填 `local` 占位即可。

### 方式二：主 Agent 用更强调度模型，把本机模型作为 `local_model` 工具

如果 Harness 的主模型仍是外部 API（擅长规划、多步工具调用），只想把独立的数学、算法、代码或
疑难推理任务交给本机 VibeThinker，Harness 已内置 `local_model` 工具，直接复用本服务同一
`/v1/chat/completions` 端点：

```dotenv
# 在 Agent Harness 的 .env 中（与上面的 LLM_* 主模型配置并存）
HARNESS_LOCAL_MODEL_URL=http://127.0.0.1:8000/v1
HARNESS_LOCAL_MODEL_NAME=vibethinker-3b-q5_k_m
HARNESS_LOCAL_MODEL_MAX_TOKENS=1024
HARNESS_LOCAL_MODEL_TIMEOUT_MS=300000
```

主 Agent 调用 `local_model({"prompt":"自包含的完整任务","max_tokens":...})` 时，Harness 向本服务
发一个 `stream:false` 的完整对话请求；本服务走同样的思考/最终回答生成，返回
`choices[0].message.content` 与 `finish_reason`。工具只返回 `finish_reason=stop` 的最终正文；
`length` 或空正文变为主模型可见的工具错误，避免把截断内容当答案。该工具不携带主对话历史，
所以 `prompt` 必须自包含。主模型若已经是本地服务本身，不需要再启用它，直接按上面的方式一
运行即可；纯对话可用 Harness 的 `--no-tools` 关闭全部工具。

真实模型双路径验证（服务先按上面启动，Harness 根目录执行）：

```powershell
$env:HARNESS_LOCAL_MODEL_URL='http://127.0.0.1:8000/v1'
npm run verify:local
```

脚本先让 mock 主模型通过 `local_model` 工具调用真实本地 GGUF 完成 `1+1`，再让 Harness
`--no-tools` 直连本地模型输出 `2`，两条路径都经过本机 VibeThinker。

也可以在 Python 里直接做一次对话：

```powershell
$body = @{
  model = 'vibethinker-3b-q5_k_m'
  messages = @(
    @{ role = 'user'; content = '只回复两个字：收到' }
  )
  stream = $false
  max_tokens = 512
} | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/chat/completions' `
  -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 12
```

## 做了什么优化

原 `main.py` 每次使用完整 `float16` Transformers 权重，`device_map="auto"` 会把约一半层放在
CPU（GTX 1050 Ti 只有 4GB）。实测：

| 项目 | 原 main.py：Transformers fp16 | 新服务：GGUF Q5_K_M + llama.cpp CUDA |
| --- | --- | --- |
| 模型加载 | 15.4 秒 | 3.3–4.6 秒 |
| 64 token 生成 | 47.8 秒 | 3.18 秒（首 token 约 0.48 秒） |
| 约 360 token 的最终回答 | 约 51 秒（此前单次 pong 测试） | 约 29 秒 |
| 输出 `<think>` | 手动解析；旧版会把 `<|endoftext|>` 留在答案 | 正确解析 `reasoning_content` / `content`，特殊 token 已过滤 |
| Agent 多轮/工具 | 不支持直接接入 | 支持 OpenAI `messages`、`tools`、流式 `tool_calls` |

关键改动：

1. **换用已有的 GGUF 模型** `F:\modelRepository\VibeThinker-3B.Q5_K_M.gguf` 与已安装的
   `llama-cpp-python 0.3.4`（CUDA 可用），设置 `n_gpu_layers=-1`，全部层在 GPU 上运行；
   原始 HuggingFace 目录只用来加载同样的 Qwen tokenizer/chat template。
2. **常驻服务**：模型只加载一次，`ThreadingHTTPServer` 接收请求，内部一把推理锁串行调用
   llama.cpp；不会每次请求都重建模型。
3. **流式 OpenAI 协议**：`reasoning_content` 与 `content` 分开流式发送；`tools` 返回标准
   `delta.tool_calls`；结束发送 usage chunk 和 `[DONE]`。客户端断开时通过
   `StoppingCriteria` 在下个 token 停止。
4. **受限工具路由**：实测直接把 Qwen 工具模板交给 VibeThinker-3B 时，模型容易在 `<think>`
   里复述工具定义而不输出调用。新增 `ToolRouter`：把可用工具与对话交给模型，用
   `LlamaGrammar.from_json_schema` 把输出强制为 JSON Schema 的 `{"action":"tool",...}`
   或 `{"action":"answer"}`。模型只做选择；生成 tool_calls 的 JSON 一定合法，之后由
   Harness 做真正的参数校验与执行。
5. **工具结果后直接作答**：拿到 tool 结果后不再让 3B 模型做一次工具决策，避免重复调用同一
   工具；`allow_answer` 为 `auto` 时直接进入最终回答阶段。当前每个用户 turn 最多自动发起
   一次工具调用，适合时间、单次 MCP 调用、委派给 subagent 等任务。
6. **上下文保护**：默认 `n_ctx=8192`。`render_with_budget` 会从最旧的非 system 完整轮次开始
   丢弃，始终保留 system 与最新用户轮，防止 llama.cpp 直接上下文溢出；Harness 侧建议使用
   `HARNESS_COMPACT_THRESHOLD=5000` / `KEEP=1000`。
7. **原 `main.py` 小修复**：`StreamParser.feed` 会剥离 ChatML 边界特殊 token
   （`<|im_end|>`、`<|endoftext|>`、`<|im_start|>`），不再把 `<|endoftext|>` 混进最终答案。

## HTTP 接口

### `GET /health`

返回 `status`、`backend`、`model`、`context_length`、`gpu_layers`、`tool_mode`。

### `GET /v1/models`

返回 OpenAI 风格 `{"object":"list","data":[...]}`，模型 ID 默认 `vibethinker-3b-q5_k_m`。

### `POST /v1/chat/completions`

请求字段（OpenAI 兼容子集）：

| 字段 | 说明 |
| --- | --- |
| `messages` | 必填；支持 `system` / `user` / `assistant` / `tool`，以及 assistant `tool_calls` |
| `tools` | 可选；OpenAI `{"type":"function","function":{name,description,parameters}}` 或扁平函数对象 |
| `tool_choice` | 可选；`auto`（默认）/ `none` / `required` / `{"type":"function","function":{"name":"..."}}` |
| `stream` | `true` 时返回 SSE `text/event-stream`；`false` 返回完整 JSON |
| `max_tokens` / `max_completion_tokens` | 单次最终回答上限；默认 1024，会自动限制在上下文内 |
| `temperature` / `top_p` / `top_k` / `repeat_penalty` | 可选采样覆盖 |

流式 chunk 与 Agent Harness 的 `src/llm.ts` 完全匹配：

```text
data: {"choices":[{"index":0,"delta":{"reasoning_content":"..."},"finish_reason":null}],...}
data: {"choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}],...}
data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_...","type":"function","function":{"name":"...","arguments":"{...}"}}]},"finish_reason":null}],...}
data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],...}
data: {"choices":[],"usage":{"prompt_tokens":...,"completion_tokens":...,"total_tokens":...},...}
data: [DONE]
```

`finish_reason`：普通回答为 `stop`；工具调用为 `tool_calls`；如果最终阶段用光 `max_tokens`
仍没有 `</think>` 之后的最终正文，会返回 `length`——Agent Harness 会识别为
`LlmFinishError` 并回滚本轮，而不是把半截思考当回答保存。

## 参数与环境变量

所有 CLI 参数同时可用环境变量设置（不自动读 `.env` 文件，需在终端或 PyCharm Run
Configuration 的 Environment variables 中设置）：

| CLI | 环境变量 | 默认 |
| --- | --- | --- |
| `--model-path` | `VIBETHINKER_GGUF` | `F:\modelRepository\VibeThinker-3B.Q5_K_M.gguf` |
| `--tokenizer-path` | `VIBETHINKER_TOKENIZER` | `F:\modelRepository\VibeThinker-3B` |
| `--model-name` | `LOCAL_MODEL_NAME` | `vibethinker-3b-q5_k_m` |
| `--host` / `--port` | `LOCAL_MODEL_HOST` / `LOCAL_MODEL_PORT` | `127.0.0.1` / `8000` |
| `--ctx` | `LOCAL_MODEL_CTX` | `8192` |
| `--batch` | `LOCAL_MODEL_BATCH` | `512` |
| `--gpu-layers` | `LOCAL_MODEL_GPU_LAYERS` | `-1`（全部 offload） |
| `--threads` | `LOCAL_MODEL_THREADS` | `0` 自动（CPU 核数−1） |
| `--max-tokens` | `LOCAL_MODEL_MAX_TOKENS` | `1024` |
| `--temperature` / `--top-p` / `--top-k` | `LOCAL_MODEL_TEMPERATURE` / `_TOP_P` / `_TOP_K` | `0.7` / `0.95` / `40` |
| `--tool-mode router\|off` | `LOCAL_MODEL_TOOL_MODE` | `router` |
| `--router-max-tokens` | `LOCAL_MODEL_ROUTER_MAX_TOKENS` | `320` |

`--tool-mode off` 会忽略 `tools`，只做普通对话；排查问题是很有用。`--gpu-layers 0` 可退回 CPU
（慢很多）。可用 `agent_server.env.example` 作为环境变量清单。

## 环境与依赖

本任务之前，PyCharm 配置的解释器 `E:\Anaconda\Anaconda3\envs\pytorch\python.exe` 已包含：

- `torch 2.7.1+cu118`（用户 site-packages，CUDA 可用，GTX 1050 Ti）
- `transformers 4.57.6`、`accelerate 1.10.1`、`tokenizers 0.22.2`
- `llama-cpp-python 0.3.4`（CUDA offload 可用）

唯一缺少的是 Transformers 的纯 Python 依赖 `packaging`；已安装 `packaging 26.3` 到该
PyCharm 解释器。其他环境可用 `requirements-agent.txt` 参考安装，但 `llama-cpp-python`
必须选择与本机 CUDA 匹配的 wheel，不能直接假定 pip 默认源提供的 CPU wheel 可直接 GPU offload。

## 验证记录（本机 GTX 1050 Ti 4GB，2026-12-26）

### 离线单元测试

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\Anaconda\Anaconda3\envs\pytorch\python.exe' -X utf8 -m unittest -v test_local_agent_server.py
```

结果：**14/14 通过**，覆盖流式 `<think>` 分片/残留结束标签过滤、工具消息 arguments 解析、
tool_choice、工具路由 schema、后端事件流（工具决策 -> tool_call；工具结果 -> 跳过路由直接回答），
以及 `main.py` 特殊 token 泄漏修复。测试不需要加载模型。

### 真实模型 + Agent Harness 端到端

1. 本地服务 + Harness：`现在几点？请调用 get_current_time 工具，然后告诉我。`
   - 2 个 round，工具 `get_current_time` 真实执行，最终回答了 ISO 时间；
   - 多次实测总耗时约 **16–34 秒**（采样长度不同，最近一次最终复验 34.0 秒）。
2. 本地服务 + Harness：`只回复两个字：收到`
   - 没有工具调用，最终输出 `收到`；
   - 最终复验总耗时约 **17.6 秒**。
3. 本地服务 + Harness（默认加载 `mcp.json`，共 6 个工具）：
   `请调用 mcp__demo__echo 工具，把 text 参数填 hello，然后只回复工具返回的内容`
   - 路由器从真实 6 个工具中选到 `mcp__demo__echo`；
   - 仅调用一次 MCP 工具，返回 `echo:hello`；
   - 最终输出 `echo:hello`，没有重复 JSON 或 `<think>` 标签残留；
   - 2 个 round，最终复验总耗时约 **30.6 秒**。
4. Harness 自带的 `npm run verify:local`（主模型 mock → `local_model` 工具 → 真实本地服务 →
   `1+1` 返回 `2`；随后 `--no-tools` 直连本地服务，`1+1` 流式返回 `2`）：两条路径均通过。

> 3B 量化模型的最终措辞/正确性仍取决于模型本身；上述验证证明的是协议、工具路由、工具执行与
> 上下文往返成立。耗时是此机器的实测，CPU/GPU 负载不同会有波动。

## 限制与注意

- 默认只监听 `127.0.0.1`，没有认证；不要直接绑定 `0.0.0.0` 暴露到公网。
- 同一时刻只处理一个生成请求（一把锁），后续请求等待；本地单用户场景足够。
- 本地 3B 模型的路由准确率有限，适配器用 few-shot + GBNF 语法提高稳定性，并限制每个用户
  turn 自动调用一次工具后直接最终作答。需要多步工具链的复杂任务，建议使用更强的主模型 +
  `subagent`/MCP 调度，或把任务拆成多轮。
- `--ctx 8192` 是为 4GB 显存设置的保守值；更大的上下文需自行测试显存与速度。
- 主模型是外部 API 时，推荐使用 Harness 的 `local_model` 工具（上面方式二）：它把“要不要/
  怎么用工具”留给更强的主模型，本机 3B 只负责自包含推理；本地模型自己当主模型时，适配器用
  受约束工具路由补齐，但准确率仍受 3B 能力限制。
- **`错误：LLM stopped with finish_reason "length"`**：本地 3B 在服务端 `--max-tokens` 预算
  内没有结束 `<think>` 并产生最终答案（不是工具/网络故障），Harness 会回滚本轮而不是保存
  半截内容。需要更长推理时可重启服务并提高 `--max-tokens`（例如 1536/2048，仍需小于
  `--ctx` 的预算），或把问题拆小。`--no-tools` 的本地模型不擅长宽泛的书评/百科知识，
  这类问题应换用有知识/搜索能力的主模型；即使提高预算能生成完，也可能出现编造内容。
- PowerShell 中 `--yes` 会跳过审批；不带 `--yes` 时，等程序输出 `允许吗？[y/N]` 后只输入
  `y` 回车。不要把 `[approve] …`、`参数：…` 等日志文本整段复制到 PowerShell——它们不是
  PowerShell 命令，会被当成命令解析并报 `UnexpectedToken` / `CommandNotFoundException`。
- `tmp.md` 是旧 GGUF 草稿代码（扩展名为 md，不能直接 import），本次没有作为运行入口；实际
  入口是新 `local_agent_server.py`。

## 可选：主模型使用外部 API 时，把本地模型作为 `local_model` 工具

Harness 还支持另一种集成方式：主 Agent 继续用较强的大模型（外部 OpenAI 兼容 API），在
`.env` 增加 `HARNESS_LOCAL_MODEL_URL=http://127.0.0.1:8000/v1`。Harness 会注册无状态的
`local_model(prompt, max_tokens?)` 工具，主模型需要时把完整、自包含的推理/代码/数学任务
交给本服务。工具返回最终答案作为 `tool_result`；`finish_reason=length`、空正文或 HTTP 错误
会变成 `error: ...`，不会污染主对话。完整配置与验证（`npm run verify:local`）见 Harness
项目的 `README.md` 与 `scripts/verify-local-model.ts`。

这条路径与上面的“本地模型作为主模型”互不冲突：主模型是本地模型时不需要设置
`HARNESS_LOCAL_MODEL_URL`；只有在外部主模型需要把局部任务卸载到本地时才启用。若只想做
纯文本本地推理、不需要工具，Harness 命令行可加 `--no-tools`（不加载任何工具）。
