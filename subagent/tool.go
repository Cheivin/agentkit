package subagent

import (
	"context"
	"strings"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

type (
	// ToolOptions 委托工具的配置
	ToolOptions struct {
		Label         string // 工具展示名；空取默认
		Description   string // 模型可见描述；空取默认
		PromptSnippet string // 追加到主系统提示词的协作说明；空不追加
		// Depth 本次委托的嵌套深度（父已是子任务时传父深度 + 1）；达到 Delegate 上限即拒绝
		Depth int
		// DefaultContext 未显式传 context 参数时使用的上下文模式；空取 fresh
		DefaultContext ContextMode
	}
)

// DelegateTool 把 Delegate 包装成父 agent 可调用的委托工具：同步执行、只回
// 结论、子用量汇总进工具结果 Usage。每次调用一个子任务；工具集不含本工具时
// 子 agent 无法再委托（进程内实现还会兜底排除 DelegateToolName 防递归）。
func DelegateTool(d Delegate, opts ToolOptions) *agent.AgentTool {
	label := opts.Label
	if label == "" {
		label = "Delegate a subtask"
	}
	desc := opts.Description
	if desc == "" {
		desc = "Delegate a self-contained subtask to another agent and get only its final answer back. The subagent starts from its own context; give it the full task description and everything it needs. Use for independent work (exploration, search, verification) whose process would flood this conversation."
	}
	defCtx := opts.DefaultContext
	if defCtx == "" {
		defCtx = ContextFresh
	}
	return &agent.AgentTool{
		Name:          DelegateToolName,
		Label:         label,
		Description:   desc,
		PromptSnippet: opts.PromptSnippet,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"task":    map[string]any{"type": "string", "description": "the complete task for the subagent, self-contained"},
				"context": map[string]any{"type": "string", "enum": []string{string(ContextFresh), string(ContextSummary), string(ContextFork)}, "description": "background to give the subagent: fresh (default) | summary of this conversation | recent transcript"},
			},
			"required":             []string{"task"},
			"additionalProperties": false,
		},
		Execute: func(_ string, params map[string]any, ctx context.Context, _ agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			task := strings.TrimSpace(strParam(params["task"]))
			if task == "" {
				return toolErr("subagent: task is required"), nil
			}
			mode := ContextMode(strParam(params["context"]))
			if mode == "" {
				mode = defCtx
			}
			res, err := d.Run(ctx, Request{
				Task:    task,
				Context: mode,
				Depth:   opts.Depth,
			})
			if err != nil {
				return toolErr("subagent: " + err.Error()), nil
			}
			out := res.Output
			if out == "" {
				out = "the subagent returned no output"
			}
			if res.Truncated {
				out += "\n[output truncated; the subagent hit a limit before finishing]"
			}
			var usage *ai.Usage
			if res.Usage != nil {
				u := *res.Usage
				usage = &u
			}
			return &agent.AgentToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(out)},
				Usage:   usage, // 子任务用量汇总进工具结果，成本可见
				Details: map[string]any{"session": res.SessionID, "truncated": res.Truncated},
			}, nil
		},
	}
}

// toolErr 构造错误工具结果（不返回 Go error，保证主模型继续）
func toolErr(msg string) *agent.AgentToolResult {
	return &agent.AgentToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(msg)},
		Details: map[string]any{"isError": true},
	}
}

// strParam 取字符串参数
func strParam(v any) string {
	s, _ := v.(string)
	return s
}

// compile time 断言 Local 满足契约
var _ Delegate = (*Local)(nil)
