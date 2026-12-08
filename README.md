# agentkit

Go 编码 agent 底层库：一个 agent 循环内核 + 内置工具 + 会话存储，供宿主（如
[doge](https://github.com/Cheivin/doge-agent)）组装自己的编码 agent。

**Go 1.26+** · **macOS / Linux** · **仅一个直接依赖（jsonschema）** · **MIT License**

## 包地图

```text
loop/agent      循环内核：流式 turn、双队列、工具编排、并发控制、hook
loop/ai         内置模型请求层：OpenAI Responses / Chat Completions / Anthropic Messages
tools/          内置工具（read / write / edit / bash / grep / code PTC）
permissions/    权限层（策略、风险分级、通配匹配）
skills/         SKILL.md 加载、提示词块、skill 工具
prompts/        系统提示词组装、全局/项目上下文、模板
session/        append-only JSONL 会话存储、分支、管理器
compaction/     压缩阈值/切点/摘要提示词（纯函数）
models/         凭据存储、自定义模型、模型运行时
logging/        日志默认值（nil → 丢弃）
examples/       最小组合示例（loop-only / loop-builtin / loop-skills）
```

依赖向下：`loop/` 只依赖标准库 + `loop/` + `logging` + jsonschema（`make guard`
强制），其余包围绕它组装。

## 循环钩子

`AgentOptions` 上的四个钩子，宿主按需注入，全部可留空：

| 钩子 | 时机 | 用途 |
|---|---|---|
| `BeforeToolCall` | 工具执行前 | 拦截调用（返回 `Block` + 原因） |
| `AfterToolCall` | 工具执行后 | 改写结果（`Content` / `Details` / `IsError` / `Terminate`） |
| `PrepareNextTurn` | 一轮结束后 | 换模型、调思考档位、追加或裁剪上下文（`TurnUpdate`） |
| `BeforeRequest` | 每次采样请求前 | 只为本次请求追加消息（system-reminder 类提醒） |

`BeforeRequest func(ctx *AgentContext, turn int) []*ai.Message` 的三条约束：

- 返回的消息**追加在请求末尾**，不插进历史中间——保住 prompt 前缀缓存。
- **不写回对话记录**、**不 emit 事件**、**不持久化**，宿主落盘与压缩预算都不受它影响。
- `turn` 是本次运行内的请求序号（从 0 起，跨工具轮与 follow-up 累计），由内核计数，
  宿主保持无状态；返回 `nil` 表示本次不注入。

## 用法

宿主注入日志（stdlib `slog`，默认丢弃）、凭据与 HTTP 配置即可启动一个循环，
见 `examples/`：

- `loop-only` — 最小循环：一个模型 + 一个工具
- `loop-builtin` — 挂载全部内置工具与权限层
- `loop-skills` — 加载 SKILL.md 技能

```bash
go run ./examples/loop-only
```

## 开发

```bash
make test        # 测试
make test-race   # 合并前完整回归（-race）
make vet         # go vet（先跑 guard）
make guard       # loop 依赖白名单不变量
make tidy
```
