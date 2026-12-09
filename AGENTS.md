# AGENTS.md

agentkit：Go 编码 agent 底层库（自 doge 仓库的 `lib/` 抽离集独立而来）。宿主注入
日志、凭据与 HTTP 配置；`loop/` 是最小内核，其余包围绕它组装，依赖只允许向下。

## 常用命令

```bash
make test            # 测试
make test-race       # 合并前完整回归（-race）
make vet             # go vet（先跑 guard）
make guard           # loop 依赖白名单不变量
make tidy
```

## 包地图

见 README.md 的包地图；`internal/` 为包内私有件（pattern glob 匹配，permissions 专用）。

## 硬性约定

- **依赖向下**：`loop/` 只允许 import 标准库、`loop/` 自身、`logging` 与
  `github.com/santhosh-tekuri/jsonschema/v6`（`make guard` 强制）；任何包不得
  import `examples/`。
- **注入而非全局**：组件日志走 stdlib `slog`（默认丢弃，宿主注入
  `*slog.Logger`）；凭据 / HTTP / User-Agent 经 `Options` 注入，库无进程级全局状态。
- **面向宿主的文案中性**：错误消息英文小写；不绑定具体宿主 CLI 的命令或品牌。
- **注释中文、一行式**（`// 标识符 中文短语`），步骤注释四到八字动宾短语；不写
  @param 式文档。
- 错误消息英文小写；日常错误直接 `return err` 不层层包装；影响正确性的向上返回。
- 测试只用标准库 testing，断言 `t.Fatalf`；合并前跑 `-race`。
- struct 用 `type (...)` 分组，字段行尾中文注释，receiver 单字母。

## 扩展面约定

新增钩子、事件或子包前先按下列规则定位，避免各处自行发明口径。

### 双平面

- **瞬态平面**（`AgentEvent` / `Subscribe`）：协调与 UI 用，不保证可回放。
- **持久平面**（`session.SessionEntry`）：事实与审计用，必须可回放。
- 判定：**会影响后续请求内容的事实走持久平面**（工具结果、注入的
  follow-up、模型/思考档变更、压缩记录）；**只影响本次请求的临时调整走瞬态平面**。

### 三分法

| 级别 | 含义 | 例子 | 落盘 | emit |
|---|---|---|---|---|
| 请求级 | 只影响这一次采样请求 | `BeforeRequest` 提醒、路由覆盖 | 否 | 否 |
| 轮级 | 影响后续轮次的状态 | 换模型、裁上下文、注入 follow-up | 是 | 是 |
| 持久级 | 会话事实 | 消息、工具结果、压缩、标签 | 是 | 是 |

### 请求级注入不落盘

请求级注入必须同时满足三条：**追加在请求末尾**（不破前缀缓存）、**不写回
`current.Messages`**、**不 emit 持久化事件**。取舍是"前缀缓存优先"而非
"可回放优先"：写回历史会污染 session JSONL、被计入压缩预算，并可能触发
"注入 → 超限 → 再压缩"循环。代价是 replay / 审计看不到这些注入——这是已知
且接受的口径，宿主做审计时从持久平面重建，不要假设请求内容可从日志完全复原。

### 稳定性

- `loop/agent` 只做加法：新增 `AgentOptions` 字段、新增事件类型、新增可选接口；
  零值必须等于 nil / no-op。
- 不改 `AgentEvent` / `AgentTool` / `AgentToolResult` 现有字段的语义与形状。
- 新增可选子包必须是**独立 import 路径**，不改 `loop/` 的依赖白名单；不 import
  即零成本（无新依赖、无行为变化、无 `init` 副作用）。
