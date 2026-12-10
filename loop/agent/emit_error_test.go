package agent

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

// firstText 取事件结果的首个文本块（断言合成结果用）。
func firstText(ev AgentEvent) string {
	if ev.Result == nil || len(ev.Result.Content) == 0 {
		return ""
	}
	return ev.Result.Content[0].Text
}

// okParams 合法的空参数 schema：工具要真正进入执行路径（而非被参数校验
// 拦成 immediate），测试里的工具必须带它。
var okParams = map[string]any{
	"type": "object", "properties": map[string]any{}, "additionalProperties": false,
}

// TestHaltToolCallsPropagatesEmitError（P0-3 回归）：护栏 halt 路径的发射
// 失败必须中止运行——listener 在 halt 的 ToolExecutionEnd 上报错，Prompt
// 必须返回该错误。撤掉 haltToolCalls 的错误检查，本测试必失败。
func TestHaltToolCallsPropagatesEmitError(t *testing.T) {
	sentinel := errors.New("listener: persist failed")
	a := NewAgent(AgentOptions{
		Model: testModel(),
		Tools: []*AgentTool{nopTool("t1")},
		StreamFn: fakeStream(
			func(call int, ctx *ai.Context) *ai.Message { return toolCallStop("c1", "t1", nil) },
			func(call int, ctx *ai.Context) *ai.Message { return toolCallStop("c2", "t1", nil) },
		),
		Guardrails: &GuardrailsOptions{
			MaxTurns:        1, // 第二个工具轮触发 halt
			DisableWarnings: true,
		},
	})
	var types []string
	a.Subscribe(func(ev AgentEvent) error {
		types = append(types, ev.Type)
		if ev.Type == EventToolExecutionEnd && ev.IsError && strings.Contains(firstText(ev), "stopped by loop guardrails") {
			return sentinel
		}
		return nil
	})
	err := a.Prompt("go")
	if err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("halt-path emit error must abort the run, got %v; events=%v", err, types)
	}
}

// TestTruncatedToolCallsPropagateEmitError（P0-3 回归）：截断保护路径的发射
// 失败必须中止运行。撤掉 failTruncatedToolCalls 的错误检查，本测试必失败。
func TestTruncatedToolCallsPropagateEmitError(t *testing.T) {
	sentinel := errors.New("listener: persist failed")
	a := NewAgent(AgentOptions{
		Model: testModel(),
		Tools: []*AgentTool{nopTool("t1")},
		StreamFn: fakeStream(func(call int, ctx *ai.Context) *ai.Message {
			return &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonLength,
				Content: []ai.ContentBlock{ai.ToolCallBlock("c1", "t1", nil)}, Timestamp: time.Now().UnixMilli()}
		}),
	})
	a.Subscribe(func(ev AgentEvent) error {
		if ev.Type == EventToolExecutionEnd && ev.IsError {
			return sentinel
		}
		return nil
	})
	err := a.Prompt("go")
	if err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("truncated-path emit error must abort the run, got %v", err)
	}
}

// TestSequentialSkipPropagatesEmitError（P0-3 回归）：顺序模式 steering-skip
// 的发射失败必须中止运行。撤掉该分支的错误检查，本测试必失败。
func TestSequentialSkipPropagatesEmitError(t *testing.T) {
	sentinel := errors.New("listener: persist failed")
	var ag *Agent
	steer := &AgentTool{Name: "steer", Parameters: okParams, Execute: func(string, map[string]any, context.Context, AgentToolUpdateCallback) (*AgentToolResult, error) {
		if ag != nil {
			ag.Steer(ai.NewUserTextMessage("nudge"))
		}
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("steered")}}, nil
	}}
	ag = NewAgent(AgentOptions{
		Model: testModel(),
		Tools: []*AgentTool{steer, nopTool("t2")},
		StreamFn: fakeStream(func(call int, ctx *ai.Context) *ai.Message {
			// 一个消息带两个工具调用：t1 执行时排入 steering，t2 被 skip
			return &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
				Content: []ai.ContentBlock{
					ai.ToolCallBlock("c1", "steer", nil),
					ai.ToolCallBlock("c2", "t2", nil),
				}, Timestamp: time.Now().UnixMilli()}
		}),
		ToolExecution: ToolExecutionSequential,
	})
	a := ag
	a.Subscribe(func(ev AgentEvent) error {
		if ev.Type == EventToolExecutionEnd && ev.ToolCallID == "c2" {
			return sentinel
		}
		return nil
	})
	err := a.Prompt("go")
	if err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("steering-skip emit error must abort the run, got %v", err)
	}
}

// TestParallelBatchListenerErrorAborts（P0-5 回归）：并行批的 listener 错误
// 必须中止运行（不再被吞成普通工具错误），且 listener 始终被串行回调。
// 撤掉 safeEmit 串行化包装，本测试必失败（错误被吞 + 并发回调）。
func TestParallelBatchListenerErrorAborts(t *testing.T) {
	sentinel := errors.New("listener: persist failed")
	var active, maxActive atomic.Int64
	track := func() func() {
		active.Add(1)
		for {
			cur := maxActive.Load()
			now := active.Load()
			if now <= cur || maxActive.CompareAndSwap(cur, now) {
				break
			}
		}
		return func() { active.Add(-1) }
	}

	slow := func(name string) *AgentTool {
		return &AgentTool{Name: name, Parameters: okParams, Execute: func(string, map[string]any, context.Context, AgentToolUpdateCallback) (*AgentToolResult, error) {
			time.Sleep(30 * time.Millisecond) // 让两个工具真实重叠
			return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(name + " done")}}, nil
		}}
	}
	a := NewAgent(AgentOptions{
		Model: testModel(),
		Tools: []*AgentTool{slow("t1"), slow("t2")},
		StreamFn: fakeStream(func(call int, ctx *ai.Context) *ai.Message {
			return &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
				Content: []ai.ContentBlock{
					ai.ToolCallBlock("c1", "t1", nil),
					ai.ToolCallBlock("c2", "t2", nil),
				}, Timestamp: time.Now().UnixMilli()}
		}),
	})
	a.Subscribe(func(ev AgentEvent) error {
		defer track()()
		if ev.Type == EventToolExecutionEnd {
			return sentinel
		}
		return nil
	})
	err := a.Prompt("go")
	if err == nil || !errors.Is(err, sentinel) {
		t.Fatalf("parallel-batch listener error must abort the run, got %v", err)
	}
	if got := maxActive.Load(); got != 1 {
		t.Fatalf("listener must be invoked serially, max concurrent = %d", got)
	}
}

// nopTool 返回立即成功的空工具。
func nopTool(name string) *AgentTool {
	return &AgentTool{Name: name, Parameters: okParams, Execute: func(string, map[string]any, context.Context, AgentToolUpdateCallback) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(name + " ok")}}, nil
	}}
}
