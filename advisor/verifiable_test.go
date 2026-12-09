package advisor

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// verifiableStream 记录每次请求入参并按脚本回复（③ 形态：子 agent 多轮 ReAct）
type verifiableStream struct {
	mu    sync.Mutex
	calls []capture
}

func (s *verifiableStream) fn() agent.StreamFn {
	return func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		s.mu.Lock()
		idx := len(s.calls)
		s.calls = append(s.calls, capture{model: model, llmCtx: llmCtx, opts: opts})
		s.mu.Unlock()
		var msg *ai.Message
		switch idx {
		case 0:
			// 第一轮：调只读工具自查
			msg = &ai.Message{
				Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
				Content: []ai.ContentBlock{ai.TextBlock("checking the file"), ai.ToolCallBlock("v1", "read", map[string]any{"path": "main.go"})},
				Usage:   &ai.Usage{Input: 100, Output: 20, TotalTokens: 120},
			}
		default:
			msg = advisorReply("NO_CONCERNS")
		}
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			inner.Push(ai.DoneEvent(msg))
			inner.End(msg)
			return inner, nil
		})
	}
}

func (s *verifiableStream) snapshot() []capture {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]capture(nil), s.calls...)
}

// roTool 构造固定返回的只读工具
func roTool(name string) *agent.AgentTool {
	return &agent.AgentTool{
		Name: name, Description: "read-only test tool",
		Parameters: map[string]any{"type": "object"},
		Execute: func(string, map[string]any, context.Context, agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("file body")}}, nil
		},
	}
}

func TestVerifiableConsultRunsReadOnlyReAct(t *testing.T) {
	vs := &verifiableStream{}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         vs.fn(),
		DisableInterrupt: true,
		Tools:            func() []*agent.AgentTool { return []*agent.AgentTool{roTool("read"), roTool("grep")} },
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	rev, err := a.Consult(context.Background())
	if err != nil {
		t.Fatalf("consult: %v", err)
	}
	calls := vs.snapshot()
	if len(calls) != 2 {
		t.Fatalf("verifiable consult must run a multi-turn ReAct loop, got %d requests", len(calls))
	}
	if len(calls[0].llmCtx.Tools) != 2 {
		t.Fatalf("child request must carry the read-only tools, got %d", len(calls[0].llmCtx.Tools))
	}
	// 默认验收 prompt 在 ③ 下自动升级为硬化版
	if calls[0].llmCtx.SystemPrompt != PromptVerifiable {
		t.Fatalf("verifiable consult must use the hardened prompt, got %q", calls[0].llmCtx.SystemPrompt)
	}
	if rev.Text != "NO_CONCERNS" || !rev.Silent {
		t.Fatalf("unexpected review %+v", rev)
	}
	// 子 agent 用量汇总进顾问独立统计
	if s := a.Stats(); s.TotalTokens == 0 {
		t.Fatalf("subagent usage must feed the advisor stats")
	}
}

func TestVerifiableExcludesRecursiveTool(t *testing.T) {
	vs := &verifiableStream{}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         vs.fn(),
		DisableInterrupt: true,
		// 工厂故意带上委托工具：③ 的顾问绝不能再委托
		Tools: func() []*agent.AgentTool {
			return []*agent.AgentTool{roTool("read"), {Name: "subagent", Description: "delegate", Parameters: map[string]any{"type": "object"}}}
		},
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err != nil {
		t.Fatalf("consult: %v", err)
	}
	for _, c := range vs.snapshot() {
		for _, tool := range c.llmCtx.Tools {
			if tool.Name == "subagent" {
				t.Fatalf("the delegate tool must never reach the verifiable advisor (recursion guard)")
			}
		}
	}
}

func TestVerifiableStepGate(t *testing.T) {
	// 每轮都调只读工具：MaxSteps=2 必须在两轮后停住并返回部分短评
	vs := &verifiableStream{}
	loop := func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		vs.mu.Lock()
		vs.calls = append(vs.calls, capture{model: model, llmCtx: llmCtx, opts: opts})
		vs.mu.Unlock()
		msg := &ai.Message{
			Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
			Content: []ai.ContentBlock{ai.TextBlock("still checking"), ai.ToolCallBlock("v", "read", map[string]any{"path": "x.go"})},
			Usage:   &ai.Usage{Input: 100, Output: 20, TotalTokens: 120},
		}
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			inner.Push(ai.DoneEvent(msg))
			inner.End(msg)
			return inner, nil
		})
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         loop,
		DisableInterrupt: true,
		Tools:            func() []*agent.AgentTool { return []*agent.AgentTool{roTool("read")} },
		MaxSteps:         2,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	rev, err := a.Consult(context.Background())
	if err != nil {
		t.Fatalf("step gate must yield a partial review, not an error: %v", err)
	}
	if !rev.Truncated {
		t.Fatalf("step gate must mark the review truncated")
	}
	if len(vs.snapshot()) < 2 {
		t.Fatalf("step gate must allow at least the gated turns, got %d", len(vs.snapshot()))
	}
}

func TestVerifiableTokenGate(t *testing.T) {
	vs := &verifiableStream{}
	loop := func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		vs.mu.Lock()
		vs.calls = append(vs.calls, capture{model: model, llmCtx: llmCtx, opts: opts})
		vs.mu.Unlock()
		msg := &ai.Message{
			Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
			Content: []ai.ContentBlock{ai.TextBlock("burning"), ai.ToolCallBlock("v", "read", map[string]any{"path": "x.go"})},
			Usage:   &ai.Usage{Input: 900, Output: 100, TotalTokens: 1000},
		}
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			inner.Push(ai.DoneEvent(msg))
			inner.End(msg)
			return inner, nil
		})
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         loop,
		DisableInterrupt: true,
		Tools:            func() []*agent.AgentTool { return []*agent.AgentTool{roTool("read")} },
		MaxTotalTokens:   2500,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	rev, err := a.Consult(context.Background())
	if err != nil {
		t.Fatalf("token gate must yield a partial review, not an error: %v", err)
	}
	if !rev.Truncated {
		t.Fatalf("token gate must mark the review truncated")
	}
	if rev.Usage == nil || rev.Usage.TotalTokens < 2500 {
		t.Fatalf("usage must reflect what was consumed, got %+v", rev.Usage)
	}
}

func TestVerifiableExplicitPromptWins(t *testing.T) {
	vs := &verifiableStream{}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         vs.fn(),
		DisableInterrupt: true,
		SystemPrompt:     "custom hardened prompt",
		Tools:            func() []*agent.AgentTool { return []*agent.AgentTool{roTool("read")} },
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err != nil {
		t.Fatalf("consult: %v", err)
	}
	if got := vs.snapshot()[0].llmCtx.SystemPrompt; got != "custom hardened prompt" || strings.Contains(got, PromptOnDemand) {
		t.Fatalf("explicit system prompt must win over the verifiable default, got %q", got)
	}
}

func TestVerifiableInFlightPromptUpgrade(t *testing.T) {
	// ③ + periodic 的运行中评审传 PromptInFlight：verifiableConsult 必须把它
	// 升级为只读硬化版；宿主显式传入的其他 prompt 不受影响
	vs := &verifiableStream{}
	a := mustAdvisor(t, vs, func() []*agent.AgentTool { return []*agent.AgentTool{roTool("read")} })

	for _, tc := range []struct {
		in, want string
	}{
		{PromptInFlight, PromptInFlightVerifiable},
		{PromptOnDemand, PromptVerifiable},
		{"custom hardened prompt", "custom hardened prompt"},
	} {
		vs.mu.Lock()
		vs.calls = nil
		vs.mu.Unlock()
		if _, err := a.consultWith(context.Background(), nil, tc.in, nil, nil, nil); err != nil {
			t.Fatalf("consult(%q): %v", tc.in, err)
		}
		got := vs.snapshot()[0].llmCtx.SystemPrompt
		if got != tc.want {
			t.Fatalf("input %q must dispatch to %q, got %q", tc.in, tc.want, got)
		}
	}
}

// mustAdvisor 构造测试顾问（失败即 Fatal）
func mustAdvisor(t *testing.T, vs *verifiableStream, tools func() []*agent.AgentTool) *Advisor {
	t.Helper()
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         vs.fn(),
		DisableInterrupt: true,
		Tools:            tools,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	return a
}
