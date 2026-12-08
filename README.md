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
