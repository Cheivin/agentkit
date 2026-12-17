# agentkit

Go 编码 agent 底层库：一个流式 agent 循环内核 + 多供应商模型请求层 + 一组可选电池，
供宿主（如 [doge](https://github.com/Cheivin/doge-agent)）组装自己的编码 agent。

**Go 1.26+** · **macOS / Linux** · **仅一个直接依赖（jsonschema）** · **MIT License**

## 特点

- **内核极小，组装自由**：`loop/agent` + `loop/ai` 是仅有的必需单元；工具、权限、技能、
  提示词、会话、压缩、模型运行时全部是独立包，可选、可替换、可整包不用。
- **注入而非全局**：日志（`*slog.Logger`）、凭据、HTTP 客户端、模型网关（`StreamFn`）
  都由宿主注入；库不读写进程级全局状态，多个 agent 可并行运行。
- **前缀缓存友好**：会话历史 append-only；`BeforeRequest` 只在请求末尾追加提醒；
  会话 id 透传给支持亲和性的网关；顾问材料按“稳定历史 + 增长尾部”多条消息渲染。
- **长会话可回放**：append-only JSONL 会话树、分支/叶子、压缩感知的上下文视图；
  压缩只做阈值判定与切点计算（纯函数），何时摘要、怎么摘由宿主决定。
- **可观测、可拦截**：10 个生命周期事件 + 4 个钩子 + `TurnStopping` 收尾终检；
  工具调用可拦截、可改写、可提前终止。
- **可选协作能力**：`advisor` 顾问模式（按需 / 定期 / 可查证三形态）与 `subagent`
  委托契约（进程内实现 + 可接远端），下游不 import 即零成本。
- **依赖白名单**：`loop/` 只允许标准库 + `loop/` + `logging` + jsonschema，
  由 `make guard` 强制，防止内核被组装件反向拖重。

## 架构

```mermaid
flowchart TB
    host["宿主（doge / 你的 agent）<br/>TUI · Web · CLI · 业务装配"]

    subgraph kit["agentkit"]
        direction TB
        subgraph assembly["组装件 · 全部可选，可整包替换"]
            tools["tools<br/>内置工具 / IO 抽象"]
            perms["permissions<br/>策略 / 风险分级"]
            skills["skills<br/>SKILL.md"]
            prompts["prompts<br/>系统提示词"]
            session["session<br/>JSONL 会话树"]
            misc["compaction · models<br/>logging"]
            adv["advisor<br/>顾问模式"]
            sub["subagent<br/>委托契约"]
        end
        subgraph core["内核 · 依赖白名单由 make guard 强制"]
            loop["loop/agent<br/>循环 · 钩子 · 事件 · guardrails"]
            ai["loop/ai<br/>模型请求层 · 适配器"]
        end
        assembly --> core
    end

    host -->|import / 注入| assembly
```

两层结构：

- **内核**（`loop/agent`、`loop/ai`）：不依赖任何组装件，可以单独使用；
  请求层可被宿主的 `StreamFn` 整体接管。
- **组装件**：围绕内核提供工具、权限、技能、提示词、会话、压缩、模型运行时与协作能力；
  每个包都是独立 import 路径，引用才付费。

## 包地图与能力

| 包 | 能力 |
|---|---|
| `loop/agent` | 流式 turn、steering/follow-up 双队列（all / one-at-a-time）、工具编排（parallel / sequential，单工具可覆盖）、批次中断（steering 轮询打断在飞工具）、4 个钩子 + `TurnStopping`、10 种生命周期事件、listener 串行回调契约、孤儿 tool_call 剥离、截断参数保护、Terminate 提前收尾、guardrails 五轴 + `MaxTurns`、钩子动态注册（返回幂等移除函数） |
| `loop/ai` | 3 家适配器（OpenAI Responses / Chat Completions / Anthropic Messages）、`Models` 注册表（Provider / Model / 自定义 API 适配器）、凭据三级解析（请求级 → 凭据存储 → 环境变量）、HTTP 重试 + 停滞看门狗、jsonschema 参数校验、token 估算（流式并发安全）、cost 计算（含峰谷电价）、session affinity 请求头 |
| `tools` | read / write / edit / bash / grep / find / ls + code（PTC：脚本经 fd3 JSON-RPC 回调宿主工具）；`Operations` 把 IO 抽象成函数表，可换远程/沙箱后端；`CwdCell` 让多个 agent 各守各自的目录；read 与 write/edit 持同一把同路径锁；`AllTools` / `ReadOnlyTools` |
| `permissions` | 分层策略（全局/项目，项目层只能收紧）、工具名 + 路径规则按解析后目标判定、bash 通配规则（层内最长模式、跨层取最严）、内置硬拒与软拒、语义化 rm 检测、命令分段（含换行拼接）+ shell wrapper 解包、风险分级（重定向 / `-exec` 升级）、无人值守 `AutoDecide` / `humanOnly` / LLM 审批、allow-always 按具体命令/路径缓存 |
| `skills` | SKILL.md 目录发现、frontmatter 解析、`<available_skills>` 提示词块、`skill` 工具、`/skill:name` 展开、`<skill name location/>` 块回填、禁用过滤、详情视图（含 bundle 文件树） |
| `prompts` | 系统提示词组装（默认模板 / CustomPrompt 整体替换 / Append / Product / CodeDiscipline 开关 / 工具清单 + 工具自带 PromptSnippet / 全局 + 项目上下文 / 技能块）、提示词模板加载与占位符展开 |
| `session` | append-only JSONL 会话树、10 种 entry 类型、branch / leaf（分支选择落盘，重载不回退）、压缩感知的 entry→message 视图、`SessionManager`（创建 / 加载 / 列表 / 按 id 反查 / 删除） |
| `compaction` | 纯函数：阈值判定、保留切点（不切在工具结果上）、token 估算、摘要提示词、对话序列化 |
| `models` | `auth.json` 凭据存储、`models.json` 自定义模型增删改、`ModelRuntime`（默认 / 内置 / 自定义 / reload / resolve + fallback 链） |
| `advisor` | 顾问模式：按需（`advisor()` 工具）/ 定期（loop 计数 + 运行中沉默评审 + 终审双熔断）/ 可查证（只读 ReAct，步数与 token 双闸）；材料裁剪、前缀缓存友好的多消息渲染、独立用量统计 |
| `subagent` | 委托契约 `Delegate`：只回结论不回过程；进程内实现 `Local`（fresh / summary / fork 上下文、深度上限、步数 + token 双闸、可打断）、`DelegateTool`；远端实现只要满足同一接口 |
| `logging` | slog 默认值：未注入 logger 时丢弃日志，宿主统一注入自己的日志出口 |

**安全边界**：`tools` 执行被调用的工具，`permissions` 只做决策不做沙箱。宿主必须把
`permissions.Decider` 接进 `BeforeToolCall`（或等价的自有策略），否则所有工具都可直接执行。
详见下文[安全边界与能力边界](#安全边界与能力边界)。

## 快速开始

### 最小循环

```go
package main

import (
	"log"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
	"github.com/Cheivin/agentkit/tools"
)

func main() {
	model := &ai.Model{
		ID:       "deepseek-chat",
		API:      ai.APIOpenAICompletions,
		Provider: "deepseek",
		BaseURL:  "https://api.deepseek.com/v1",
	}
	ops := tools.WithCwd(tools.LocalOperations(), tools.NewCwdCell("."))
	a := agent.NewAgent(agent.AgentOptions{
		Model: model,
		Tools: tools.ReadOnlyTools(ops), // 写工具需自行接入权限层
	})
	unsub := a.Subscribe(func(ev agent.AgentEvent) error {
		if ev.Type == agent.EventToolExecutionStart {
			log.Printf("tool: %s", ev.ToolName)
		}
		return nil
	})
	defer unsub()

	if err := a.Prompt("列出当前目录下的 Go 文件，并总结项目结构"); err != nil {
		log.Fatal(err)
	}
	a.WaitForIdle()
}
```

凭据按 provider 从环境变量读取（如 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`），
也可以经 `ai.NewModels(store, opts)` 注入凭据存储、HTTP 客户端与重试/停滞预算。

可运行示例：

```bash
go run ./examples/loop-only     # 最小循环：一个模型 + 一个工具，离线假流
go run ./examples/loop-builtin  # 内置请求层：本地 mock HTTP 服务
go run ./examples/loop-skills   # 加载 SKILL.md 并组装带技能块的系统提示词
```

### 顾问模式

沿用上文的 `a`，顾问模型可以复用主模型，也可以换成更便宜的模型：

```go
advisorModel := &ai.Model{ID: "deepseek-chat", API: ai.APIOpenAICompletions, Provider: "deepseek"}
sessionID := "your-session-id"

adv, err := advisor.New(advisor.Options{
	Agent:     a,
	Model:     advisorModel,
	SessionID: sessionID, // 与主会话一致，才能命中网关前缀缓存
})
if err != nil {
	log.Fatal(err)
}
```

接法二选一。按需模式挂 `advisor()` 工具，由主模型自决何时咨询：

```go
a.SetTools(append(a.State().Tools, adv.Tool()))
```

定期模式不挂工具，用 `PrepareNextTurn` 做运行中评审、`TurnStopping` 做回复前终审：

```go
p := advisor.NewPeriodic(adv, advisor.PeriodicOptions{})
detach := p.Install()
defer detach()
```

顾问请求独立于主循环，不污染主转录、不递归。`Options.Tools` 非空时升级为可查证形态：
由只读 subagent 多轮自查工作区后再给结论，步数与累计 token 双闸封顶单次成本。
开启即会把完整对话（含工具结果与图片）发给顾问模型供应商并按其计费。

`Options.Form` 与 `Options.Lifecycle`（`OnStart` / `OnFinish`）供宿主订阅审阅生命周期并落记录，
`Review` 带 `ID` / `Verdict` / `Concerns` / `RejectIndex` / `MaxRejects` / `BackoffLevel`；
超时与取消分别以 `advisor.ErrTimeout`、`advisor.ErrCanceled` 返回，周期模式通过
`PeriodicState.BackoffLevel` 暴露退避档位。

### 子任务委托

沿用上文的 `a`、`model` 与 `ops`：

```go
local := subagent.NewLocal(subagent.Options{
	Model:          model,
	BuildTools:     func(int) []*agent.AgentTool { return tools.ReadOnlyTools(ops) },
	MaxTurns:       8,
	MaxTotalTokens: 60_000,
})
a.SetTools(append(a.State().Tools, subagent.DelegateTool(local, subagent.ToolOptions{
	PromptSnippet: "Use subagent for independent exploration; only its final answer comes back.",
})))
```

子 agent 默认全新上下文（`fresh`），也可以要求父会话摘要或最近转录；每次委托都有
深度上限、步数闸与 token 闸，父 `ctx` 取消会传播，等待中的委托可被新消息打断。
实现远端委托时只需满足 `subagent.Delegate` 接口。

### 典型组装（编码 agent）

`examples/` 只演示最小组合；一个完整编码宿主（如 doge 的 `harness`）通常按以下顺序装配：

1. `models.ModelRuntime` 解析默认/自定义模型与凭据，交给 `ai.NewModels`；
2. `session.SessionManager` 创建或恢复会话，`ContextEntriesToMessages` 得到初始转录；
3. `tools.LocalOperations`（或自定义 `Operations`）绑定 `CwdCell`，生成内置工具；
4. `permissions.Decider` 接进 `BeforeToolCall`，拒绝或询问高风险调用；
5. `prompts.BuildSystemPrompt` 组装系统提示词（工具清单、项目上下文、技能块）；
6. `agent.NewAgent` 启动循环，`Subscribe` 把消息事件写入会话（`SessionEntry`）；
7. 长会话用 `compaction.ShouldCompact` / `FindCutPoint` 判断何时压缩；
8. 需要把关或拆分任务时，再挂 `advisor` / `subagent`。

## 安全边界与能力边界

permissions 是**轻量策略拦截层，不是安全沙箱**：它决定"能不能执行"，强隔离交给宿主的
Sandbox / 容器。以下能力边界是公开契约的一部分，宿主评估安全模型时必须知晓：

- **Shell 规则匹配是尽力而为的拦截，不是执行语义分析**。分段、通配与风险分级覆盖常见
  形态（`;` / `&&` / `||` / `|` / `$()` / 反引号、换行拼接、重定向、`find -exec` /
  `sh -c` / `eval` / `env` / `nohup` 包装、语义化 `rm`），但变量展开、heredoc、引号嵌套
  等完整 Shell 语义不在解析范围内；强安全场景请使用 Sandbox。
- **路径判定不对 symlink 做 EvalSymlinks**，检查与执行之间存在 TOCTOU 窗口，不承诺防住。
- **code 工具豁免路径拦截的完整约束**：脚本本体的直接 IO 不经过权限层（fd3 回调的宿主
  工具仍逐次过权限，旁路在脚本本体）。无人值守强隔离需宿主禁用 code（`code: deny`）
  或引入 Sandbox；`UnattendedPolicy` 不改这一默认。
- **子进程默认全量继承环境变量**（`ExecOptions.Env` 可覆盖）；timeout 上限属宿主策略。
- **子进程 setsid 独立进程组**，正常退出不追杀后台残留进程；进程治理交宿主。
- **权限审计只有 slog 日志，没有持久平面**；宿主可经 `Subscribe` / `AfterToolCall` 自记。
- **session JSONL 无 fsync**：进程崩溃可容忍（残行截断续写），断电可能丢尾部多条；
  fsync 开关属可选增强，默认不做。

## 关键契约

- **事件监听器**：内核保证串行回调——并行工具批的事件也经串行化包装，宿主无需自锁；
  返回错误中止本次运行，持久化失败不能当干净成功收尾。并行批的持久化错误在批收尾时
  统一上抛（顺序模式即时上抛）。
- **消息所有权**：`ai.Message.Clone` 真深拷（`Arguments` / `Data` / `Details` 脱离原
  消息）；`Session.AppendMessage` 入库即 Clone，消息归会话所有；`subagent` fork 上下文
  逐条 Clone，父子消息隔离。
- **State() 活引用**：`Agent.State()` 的切片容器是拷贝，但元素与内核共享；读消息内容走
  `Text()` / `Blocks()` / `Clone()`，直改元素内部字段会绕过消息锁污染运行状态。
- **工具 ctx 义务**：工具必须响应 `ctx` 取消——批次中断（steering / Abort）依赖工具在
  检查点退出；完全不读 ctx 的工具会让整批无限期等待（内核不强制杀进程）。
- **branch 持久化**：`Session.Branch` 落盘 branch entry，重载后 leaf 仍在分支点；branch
  条目是控制类条目，不参与上下文回放。
- **并行批的落盘窗口**：并行批结果在整批收尾后才逐条发射——批中途崩溃会丢掉全部已完成
  但未发射的结果，放大孤儿窗口；顺序模式逐条发射，窗口较小。

## 循环钩子

`AgentOptions` 上的钩子，宿主按需注入，全部可留空：

| 钩子 | 时机 | 用途 |
|---|---|---|
| `BeforeToolCall` | 工具执行前 | 拦截调用（返回 `Block` + 原因） |
| `AfterToolCall` | 工具执行后 | 改写结果（`Content` / `Details` / `IsError` / `Terminate`） |
| `PrepareNextTurn` | 一轮结束后 | 换模型、调思考档位、追加或裁剪上下文（`TurnUpdate`） |
| `BeforeRequest` | 每次采样请求前 | 只为本次请求追加消息（system-reminder 类提醒） |
| `TurnStopping` | 即将回复用户前 | 终检并可否决停止（`Continue` + 注入消息） |

`AddPrepareNextTurn` / `AddTurnStopping` / `AddGuardrailSignal` 支持运行期追加处理器，
返回的函数幂等移除（方便会话重建时卸载）。`TurnStopping` 按切片顺序执行，第一个返回
`Continue` 的处理器生效（bail）；`Continue` 且不注入消息会直接重新采样，宿主需自带熔断。

`BeforeRequest func(ctx *AgentContext, turn int) []*ai.Message` 的三条约束：

- 返回的消息**追加在请求末尾**，不插进历史中间——保住 prompt 前缀缓存。
- **不写回对话记录**、**不 emit 事件**、**不持久化**，宿主落盘与压缩预算都不受它影响。
- `turn` 是本次运行内的请求序号（从 0 起，跨工具轮与 follow-up 累计），由内核计数，
  宿主保持无状态；返回 `nil` 表示本次不注入。

## 设计约束

- **双平面**：`AgentEvent` 是瞬态平面（协调/UI），不保证可回放；`session.SessionEntry`
  是持久平面（事实/审计），必须可回放。会影响后续请求内容的事实走持久平面。
- **请求级注入不落盘**：`BeforeRequest` 的返回值只影响本次请求；replay/审计看不到它们，
  宿主做审计时要能从持久平面重建。
- **稳定性**：`loop/agent` 只做加法——新增选项字段、新增事件类型、新增可选接口；
  零值等于 nil / no-op，不改现有字段语义。
- **可选即零成本**：新增可选子包必须是独立 import 路径，不改变 `loop/` 依赖白名单；
  不 import 就没有新依赖、没有行为变化、没有 `init` 副作用。

## 版本

当前 `v0.3.0`。0.x 阶段允许少量破坏性调整，升级前请看对应 tag 的说明。`v0.3.0`
的破坏性变更是 `PrepareNextTurn` 增加 `context.Context` 参数，并新增 `TurnStopping` /
guardrails / `advisor` / `subagent`。

## 开发

```bash
make test        # 测试
make test-race   # 合并前完整回归（-race）
make vet         # go vet（先跑 guard）
make guard       # loop 依赖白名单不变量
make tidy
```

## License

MIT
