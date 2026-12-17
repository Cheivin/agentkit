package subagent

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/Cheivin/agentkit/logging"
	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// DefaultTimeout 单次委托上限；超时子 run 被中止，已产出内容作为部分结果返回
const DefaultTimeout = 10 * time.Minute

type (
	// Options 进程内实现的配置
	Options struct {
		// SystemPrompt 子 agent 系统提示词（派生收紧、防提示注入的硬化由宿主负责）
		SystemPrompt string
		// Model 子 agent 默认模型；Request.Model 优先
		Model *ai.Model
		// APIKey 显式请求密钥（空 = 走存储/环境变量，语义与主循环一致）
		APIKey string
		// Models 请求网关实例（凭据 / HTTP / 日志）；nil 时新建默认实例
		Models *ai.Models
		// StreamFn 完全接管请求（优先于 Models）
		StreamFn agent.StreamFn
		// BuildTools 工具工厂：宿主在此派生收紧的工具集（绝不放宽父权限）。
		// 工厂产出还会经过 Request.Tools 子集过滤与递归排除；nil = 无工具
		BuildTools func(depth int) []*agent.AgentTool
		// SummaryContext 生成父会话摘要（Request.Context == summary 时调用）
		SummaryContext func(ctx context.Context) (string, error)
		// ForkContext 返回父会话最近转录（Request.Context == fork 时调用）
		ForkContext func() []*ai.Message
		// MaxDepth 嵌套深度硬上限；<= 0 取 DefaultMaxDepth
		MaxDepth int
		// MaxTurns 子 run 工具轮次上限（步数闸）；0 = 不限制
		MaxTurns int
		// MaxTotalTokens 子 run 累计用量上限（token 闸）；超限中止并返回部分结果。0 = 不限制
		MaxTotalTokens int
		// Timeout 单次委托上限；0 = DefaultTimeout
		Timeout time.Duration
		// OnEvent 子事件转发（source 形如 sub:<n>）；nil = 不转发
		OnEvent func(source string, ev agent.AgentEvent)
		// BeforeToolCall 子 agent 工具调用前的权限钩子（宿主注入独立 decider）；nil = 不检查
		BeforeToolCall func(ctx agent.BeforeToolCallContext) (*agent.BeforeToolCallResult, error)
		// Interrupt 新消息打断检查：非 nil 时在每次子事件处检查，返回 true 即
		// 中止子 run（等待中的委托可被新输入打断）；nil = 不打断
		Interrupt func() bool
		// Logger 注入日志
		Logger *slog.Logger
	}

	// Local 委托契约的进程内实现：每子任务一个独立 *agent.Agent、全新转录
	// 只回结论、步数 + token 双闸、父 ctx 取消传播
	Local struct {
		opts     Options
		logger   *slog.Logger
		stream   agent.StreamFn
		timeout  time.Duration
		maxDepth int
		ids      idSeq
	}
)

// NewLocal 创建进程内委托实现
func NewLocal(opts Options) *Local {
	l := &Local{opts: opts, logger: logging.OrDiscard(opts.Logger)}
	l.timeout = opts.Timeout
	if l.timeout <= 0 {
		l.timeout = DefaultTimeout
	}
	l.maxDepth = opts.MaxDepth
	if l.maxDepth <= 0 {
		l.maxDepth = DefaultMaxDepth
	}
	l.stream = opts.StreamFn
	if l.stream == nil {
		if opts.Models != nil {
			l.stream = opts.Models.Stream
		} else {
			l.stream = ai.NewModels(nil).Stream
		}
	}
	return l
}

// Run 实现契约：构建独立子 agent 同步执行，返回最终结论
func (l *Local) Run(ctx context.Context, req Request) (*Result, error) {
	if strings.TrimSpace(req.Task) == "" {
		return nil, errors.New("subagent: task is required")
	}
	if req.Depth >= l.maxDepth {
		return nil, fmt.Errorf("subagent: max delegation depth %d exceeded", l.maxDepth)
	}
	mode := req.Context
	if mode == "" {
		mode = ContextFresh
	}
	if mode != ContextFresh && mode != ContextSummary && mode != ContextFork {
		return nil, fmt.Errorf("subagent: context must be %s, %s or %s", ContextFresh, ContextSummary, ContextFork)
	}

	// 超时与父取消统一经运行 ctx 传播到子 run
	runCtx, cancel := context.WithTimeout(ctx, l.timeout)
	defer cancel()

	source := l.namespace()
	child := l.buildChild(runCtx, req, mode)
	if child == nil {
		return nil, errors.New("subagent: no model selected")
	}

	// 事件转发 + token 双闸：累计 assistant usage，超限中止子 run
	var (
		mu        sync.Mutex
		usage     ai.Usage
		overLimit bool
	)
	unsub := child.Subscribe(func(ev agent.AgentEvent) error {
		if l.opts.OnEvent != nil {
			l.opts.OnEvent(source, ev)
		}
		if l.opts.Interrupt != nil && l.opts.Interrupt() {
			l.logger.Info("subagent interrupted by new input")
			child.Abort()
			return nil
		}
		if ev.Type != agent.EventMessageEnd || ev.Message == nil || ev.Message.Role != ai.RoleAssistant || ev.Message.Usage == nil {
			return nil
		}
		u := ev.Message.Usage
		mu.Lock()
		usage.Input += u.Input
		usage.Output += u.Output
		usage.CacheRead += u.CacheRead
		usage.CacheWrite += u.CacheWrite
		usage.Reasoning += u.Reasoning
		usage.TotalTokens += u.TotalTokens
		over := l.opts.MaxTotalTokens > 0 && usage.TotalTokens >= l.opts.MaxTotalTokens
		if over {
			overLimit = true
		}
		mu.Unlock()
		if over {
			l.logger.Warn("subagent token budget reached, aborting", "limit", l.opts.MaxTotalTokens)
			child.Abort()
		}
		return nil
	})
	defer unsub()

	if err := child.PromptContext(runCtx, req.Task); err != nil {
		// 父取消 / 超时：返回已产出内容作为部分结果，不算错误
		if runCtx.Err() != nil {
			mu.Lock()
			defer mu.Unlock()
			return &Result{Output: l.finalText(child), Usage: usageOf(&usage), Truncated: true}, nil
		}
		return nil, err
	}

	mu.Lock()
	defer mu.Unlock()
	return &Result{
		Output:    l.finalText(child),
		Usage:     usageOf(&usage),
		Truncated: overLimit || l.stoppedEarly(child),
	}, nil
}

// buildChild 构建独立子 agent：全新转录、派生工具集（子集过滤 + 递归排除 +
// 可选提问通道）、步数闸交给 guardrails 的 MaxTurns
func (l *Local) buildChild(ctx context.Context, req Request, mode ContextMode) *agent.Agent {
	model := req.Model
	if model == nil {
		model = l.opts.Model
	}
	if model == nil {
		return nil
	}
	tools := l.buildTools(req)
	if req.Ask != nil {
		tools = append(tools, l.askTool(req))
	}
	var guardrails *agent.GuardrailsOptions
	if l.opts.MaxTurns > 0 {
		guardrails = &agent.GuardrailsOptions{MaxTurns: l.opts.MaxTurns}
	}
	// 显式密钥经 GetAPIKey 通道注入（请求级优先于存储/环境变量）
	var getAPIKey func(string) string
	if l.opts.APIKey != "" {
		getAPIKey = func(string) string { return l.opts.APIKey }
	}
	return agent.NewAgent(agent.AgentOptions{
		SystemPrompt:   l.opts.SystemPrompt,
		Model:          model,
		Tools:          tools,
		Messages:       l.parentContext(ctx, req, mode),
		StreamFn:       l.stream,
		Guardrails:     guardrails,
		BeforeToolCall: l.opts.BeforeToolCall,
		GetAPIKey:      getAPIKey,
		// 子 agent 不与主会话共享 session id：前缀缓存亲和是主会话与顾问之间的事
		Logger: l.logger,
	})
}

// buildTools 组装子 agent 工具：工厂产出 → 排除委托工具自身（防递归）→
// Request.Tools 名字子集过滤（空 = 继承全部）
func (l *Local) buildTools(req Request) []*agent.AgentTool {
	if l.opts.BuildTools == nil {
		return nil
	}
	want := map[string]bool{}
	for _, n := range req.Tools {
		if n != "" {
			want[n] = true
		}
	}
	var out []*agent.AgentTool
	for _, t := range l.opts.BuildTools(req.Depth) {
		if t == nil || t.Name == DelegateToolName {
			continue
		}
		if len(want) > 0 && !want[t.Name] {
			continue
		}
		out = append(out, t)
	}
	return out
}

// parentContext 组装父上下文：fresh 空；summary 一条摘要消息；fork 父转录 + 边界标注
func (l *Local) parentContext(ctx context.Context, req Request, mode ContextMode) []*ai.Message {
	switch mode {
	case ContextSummary:
		if l.opts.SummaryContext == nil {
			return nil
		}
		summary, err := l.opts.SummaryContext(ctx)
		if err != nil || strings.TrimSpace(summary) == "" {
			return nil
		}
		return []*ai.Message{ai.NewUserTextMessage(
			"<parent_context_summary>\n" + summary + "\n</parent_context_summary>\n\nThe task description follows separately; treat the summary as background only.",
		)}
	case ContextFork:
		if l.opts.ForkContext == nil {
			return nil
		}
		msgs := l.opts.ForkContext()
		if len(msgs) == 0 {
			return nil
		}
		// fork 上下文逐条 Clone（P1-10）：子 agent 拿到的是父转录的独立快照，
		// 改动不会穿透回父会话；父子消息所有权由此隔离
		out := make([]*ai.Message, 0, len(msgs)+1)
		for _, m := range msgs {
			out = append(out, m.Clone())
		}
		return append(out, ai.NewUserTextMessage(
			"The transcript above is the parent conversation for background only. Execute the task in the next message.",
		))
	}
	return nil
}

// askTool 构造提问工具：阻塞调用 Request.Ask，答案原样回给子 agent
func (l *Local) askTool(req Request) *agent.AgentTool {
	return &agent.AgentTool{
		Name:        AskToolName,
		Label:       "Ask the delegating agent",
		Description: "Ask the delegating agent one blocking question when a decision is required to proceed. Takes a single short question.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"question": map[string]any{"type": "string", "description": "the question to ask"},
			},
			"required":             []string{"question"},
			"additionalProperties": false,
		},
		Execute: func(_ string, params map[string]any, callCtx context.Context, _ agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			q, _ := params["question"].(string)
			if strings.TrimSpace(q) == "" {
				return &agent.AgentToolResult{
					Content: []ai.ContentBlock{ai.TextBlock("ask_supervisor: question is required")},
					Details: map[string]any{"isError": true},
				}, nil
			}
			ans, err := req.Ask(q)
			if err != nil {
				if callCtx.Err() != nil {
					return &agent.AgentToolResult{
						Content: []ai.ContentBlock{ai.TextBlock("the run was interrupted; decide on your own and finish")},
					}, nil
				}
				return &agent.AgentToolResult{
					Content: []ai.ContentBlock{ai.TextBlock("the delegating agent could not answer; decide on your own and finish")},
					Details: map[string]any{"error": err.Error()},
				}, nil
			}
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(ans)}}, nil
		},
	}
}

// finalText 取子转录最后一条助手消息文本作为结论
func (l *Local) finalText(child *agent.Agent) string {
	msgs := child.State().Messages
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			return strings.TrimSpace(msgs[i].Text())
		}
	}
	return ""
}

// stoppedEarly 报告子 run 是否提前收场（中止、输出触顶或步数闸截停——末轮
// 仍带工具调用说明最终短评没有产出），结果按部分结论对待
func (l *Local) stoppedEarly(child *agent.Agent) bool {
	msgs := child.State().Messages
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			sr := msgs[i].StopReason
			return sr == ai.StopReasonAborted || sr == ai.StopReasonLength || sr == ai.StopReasonToolUse
		}
	}
	return false
}

// usageOf 返回累计用量副本；全零返回 nil
func usageOf(u *ai.Usage) *ai.Usage {
	if u == nil || u.TotalTokens == 0 {
		return nil
	}
	c := *u
	return &c
}

// namespace 渲染子任务的事件命名空间
func (l *Local) namespace() string {
	return fmt.Sprintf("sub:%d", l.ids.next())
}

// idSeq 子任务序号发生器
type idSeq struct {
	mu sync.Mutex
	n  int
}

func (s *idSeq) next() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.n++
	return s.n
}
