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
