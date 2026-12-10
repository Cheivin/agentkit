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

// guardTool 返回一个按脚本应答的测试工具（并发安全计数）
func guardTool(name string, fn func(call int) (*AgentToolResult, error)) *AgentTool {
	var n atomic.Int32
	return &AgentTool{
		Name: name, Description: "guardrail test tool",
		Parameters: map[string]any{"type": "object"},
		Execute: func(_ string, _ map[string]any, _ context.Context, _ AgentToolUpdateCallback) (*AgentToolResult, error) {
			return fn(int(n.Add(1)))
		},
	}
}

// substantiveText 超过 defaultNoOutputMinTokens 的占位文本，避免测试其他轴时被全局无产出抢先触发
var substantiveText = strings.Repeat("working through the problem step by step. ", 15)

// toolCallWithText 构造带少量文本的工具调用轮（全局无产出检测用）
func toolCallWithText(id, name string, args map[string]any, text string) *ai.Message {
	return &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
		Content: []ai.ContentBlock{ai.TextBlock(text), ai.ToolCallBlock(id, name, args)}, Timestamp: time.Now().UnixMilli()}
}

// endResults 收集实际交付给模型与持久化的工具结果文本
func endResults(rec *eventRecorder) []string {
	var out []string
	for _, ev := range rec.events {
		if ev.Type == EventMessageEnd && ev.Message != nil && ev.Message.Role == ai.RoleToolResult {
			out = append(out, ev.Message.Text())
		}
	}
	return out
}

func TestGuardrailsWarnOnRepeatedIdenticalFailure(t *testing.T) {
	flaky := guardTool("flaky", func(call int) (*AgentToolResult, error) {
		return nil, errors.New("boom")
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{flaky},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "flaky", map[string]any{"path": "x"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "flaky", map[string]any{"path": "x"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "flaky", map[string]any{"path": "x"}) },
			func(int, *ai.Context) *ai.Message { return textStop("gave up") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if len(results) != 3 {
		t.Fatalf("tool results = %d, want 3", len(results))
	}
	if strings.Contains(results[0], "[loop notice:") {
		t.Fatalf("first failure must not warn, got %q", results[0])
	}
	if !strings.Contains(results[1], "failed 2 times in a row") {
		t.Fatalf("second failure must warn, got %q", results[1])
	}
	if !strings.Contains(results[2], "failed 3 times in a row") {
		t.Fatalf("third failure must warn, got %q", results[2])
	}
}

func TestGuardrailsSuccessResetsFailureCount(t *testing.T) {
	flaky := guardTool("flaky", func(call int) (*AgentToolResult, error) {
		if call <= 2 {
			return nil, errors.New("boom")
		}
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{flaky},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c4", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if len(results) != 4 {
		t.Fatalf("tool results = %d, want 4", len(results))
	}
	if !strings.Contains(results[1], "[loop notice:") {
		t.Fatalf("second failure must warn, got %q", results[1])
	}
	if strings.Contains(results[3], "[loop notice:") {
		t.Fatalf("failure after a success must not warn (counter reset), got %q", results[3])
	}
}

func TestGuardrailsNoProgressOnIdempotentTool(t *testing.T) {
	read := guardTool("read", func(call int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("same content")}}, nil
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{read},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "read", map[string]any{"path": "a"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "read", map[string]any{"path": "a"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "read", map[string]any{"path": "a"}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if strings.Contains(results[0], "[loop notice:") {
		t.Fatalf("first identical result must not warn, got %q", results[0])
	}
	if !strings.Contains(results[1], "same result for the 2th identical call") {
		t.Fatalf("second identical result must warn, got %q", results[1])
	}
}

func TestGuardrailsIdenticalStreakOnMutatingTool(t *testing.T) {
	bash := guardTool("bash", func(call int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("output")}}, nil
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{bash},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "bash", map[string]any{"command": "ls"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "bash", map[string]any{"command": "ls"}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "bash", map[string]any{"command": "ls"}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if strings.Contains(results[1], "[loop notice:") {
		t.Fatalf("streak notice must fire at the 3rd call, got warn at 2nd: %q", results[1])
	}
	if !strings.Contains(results[2], "repeated the same tool") {
		t.Fatalf("third identical call must carry the streak notice, got %q", results[2])
	}
}

func TestGuardrailsExemptsPollingSuffix(t *testing.T) {
	poll := guardTool("job_get_result", func(call int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("still running")}}, nil
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{poll},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message {
				return toolCallStop("c1", "job_get_result", map[string]any{"id": "1"})
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallStop("c2", "job_get_result", map[string]any{"id": "1"})
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallStop("c3", "job_get_result", map[string]any{"id": "1"})
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallStop("c4", "job_get_result", map[string]any{"id": "1"})
			},
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	for i, r := range endResults(rec) {
		if strings.Contains(r, "[loop notice:") {
			t.Fatalf("polling tool must be exempt, got notice on call %d: %q", i+1, r)
		}
	}
}

func TestGuardrailsGlobalNoOutputNotice(t *testing.T) {
	noop := guardTool("noop", func(call int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
	})
	var sawNotice bool
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{noop},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(_ int, ctx *ai.Context) *ai.Message {
				if hasNotice(ctx.Messages) {
					t.Fatalf("notice must not appear before the streak completes")
				}
				return toolCallWithText("c1", "noop", map[string]any{}, "go")
			},
			func(_ int, ctx *ai.Context) *ai.Message {
				if hasNotice(ctx.Messages) {
					t.Fatalf("notice must not appear before the streak completes")
				}
				return toolCallWithText("c2", "noop", map[string]any{}, "go")
			},
			func(_ int, ctx *ai.Context) *ai.Message {
				if hasNotice(ctx.Messages) {
					t.Fatalf("notice must not appear before the streak completes")
				}
				return toolCallWithText("c3", "noop", map[string]any{}, "go")
			},
			func(_ int, ctx *ai.Context) *ai.Message {
				if !hasNotice(ctx.Messages) {
					t.Fatalf("third low-output turn must inject a global notice into the next request")
				}
				sawNotice = true
				return textStop("I was stuck; here is a much longer final answer summarizing everything properly.")
			},
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if !sawNotice {
		t.Fatalf("final script must have run")
	}
}

// hasNotice 报告请求消息里是否已带护栏全局提醒
func hasNotice(msgs []*ai.Message) bool {
	for _, m := range msgs {
		if strings.Contains(m.Text(), "[loop notice: the last 3 tool turns") {
			return true
		}
	}
	return false
}

func TestGuardrailsHardStopBlocksIdenticalFailures(t *testing.T) {
	flaky := guardTool("flaky", func(call int) (*AgentToolResult, error) {
		return nil, errors.New("boom")
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{flaky},
		Guardrails: &GuardrailsOptions{HardStopEnabled: true},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c1", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c2", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c3", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c4", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c5", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message {
				return toolCallWithText("c6", "flaky", map[string]any{"p": 1}, substantiveText)
			},
			func(int, *ai.Context) *ai.Message { return textStop("stopped") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if len(results) != 6 {
		t.Fatalf("tool results = %d, want 6 (5 executed + 1 blocked)", len(results))
	}
	for i := 0; i < 5; i++ {
		if strings.Contains(results[i], "blocked by loop guardrails") {
			t.Fatalf("call %d must execute normally, got %q", i+1, results[i])
		}
	}
	if !strings.Contains(results[5], "blocked by loop guardrails") {
		t.Fatalf("6th identical attempt must be blocked pre-execution, got %q", results[5])
	}
}

func TestGuardrailsHardStopHaltsNoOutput(t *testing.T) {
	var ran atomic.Int32
	noop := guardTool("noop", func(int) (*AgentToolResult, error) {
		ran.Add(1)
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{noop},
		Guardrails: &GuardrailsOptions{HardStopEnabled: true},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c1", "noop", map[string]any{}, "a") },
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c2", "noop", map[string]any{}, "b") },
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c3", "noop", map[string]any{}, "c") },
			func(int, *ai.Context) *ai.Message { return textStop("stopping after halt") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if ran.Load() != 2 {
		t.Fatalf("3rd low-output turn must not run the tool under hard stop, ran = %d", ran.Load())
	}
	results := endResults(rec)
	if len(results) != 3 || !strings.Contains(results[2], "stopped by loop guardrails") {
		t.Fatalf("3rd turn must carry halt reason, got %v", results)
	}
}

func TestGuardrailsMaxTurnsHalts(t *testing.T) {
	noop := guardTool("noop", func(call int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
	})
	rec := &eventRecorder{}
	var signals []Signal
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{noop},
		Guardrails: &GuardrailsOptions{MaxTurns: 2, OnSignal: func(s Signal) { signals = append(signals, s) }},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "noop", map[string]any{}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "noop", map[string]any{}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "noop", map[string]any{}) },
			func(int, *ai.Context) *ai.Message {
				t.Fatalf("no request may follow the max-turns halt")
				return textStop("")
			},
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	results := endResults(rec)
	if len(results) != 3 {
		t.Fatalf("tool results = %d, want 3", len(results))
	}
	if !strings.Contains(results[2], "reached the maximum of 2 tool turns") {
		t.Fatalf("third batch must be halted by max turns, got %q", results[2])
	}
	fired := false
	for _, s := range signals {
		if s.Kind == SignalMaxTurns {
			fired = true
		}
	}
	if !fired {
		t.Fatalf("max turns signal must be emitted, got %+v", signals)
	}
}

func TestGuardrailsSignalsEmitted(t *testing.T) {
	// 两次失败触发 exact_failure，两次相同成功触发 no_progress
	flaky := guardTool("flaky", func(call int) (*AgentToolResult, error) {
		if call <= 2 {
			return nil, errors.New("boom")
		}
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("same")}}, nil
	})
	var kinds []SignalKind
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{flaky},
		Guardrails: &GuardrailsOptions{OnSignal: func(s Signal) { kinds = append(kinds, s.Kind) }},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c4", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	foundExact := false
	for _, k := range kinds {
		if k == SignalExactFailure {
			foundExact = true
		}
	}
	if !foundExact {
		t.Fatalf("exact failure signal must be emitted, got %v", kinds)
	}
}

func TestGuardrailsOffByDefault(t *testing.T) {
	flaky := guardTool("flaky", func(call int) (*AgentToolResult, error) {
		return nil, errors.New("boom")
	})
	rec := &eventRecorder{}
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{flaky},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c2", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return toolCallStop("c3", "flaky", map[string]any{"p": 1}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	a.Subscribe(rec.record)
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	for i, r := range endResults(rec) {
		if strings.Contains(r, "[loop notice:") {
			t.Fatalf("guardrails must stay off without options, got notice on call %d: %q", i+1, r)
		}
	}
}

func TestClassifyToolDefaults(t *testing.T) {
	for _, name := range []string{"read", "grep", "find", "ls"} {
		if !ClassifyTool(name, nil, nil) {
			t.Fatalf("%s must classify as idempotent", name)
		}
	}
	for _, name := range []string{"write", "edit", "bash", "code", "unknown_tool"} {
		if ClassifyTool(name, nil, nil) {
			t.Fatalf("%s must classify as mutating", name)
		}
	}
	// mutating 显式优先于 idempotent（宿主把 bash 归入两个集合时按变更计）
	if ClassifyTool("bash", map[string]bool{"bash": true}, nil) {
		t.Fatalf("mutating set must win over idempotent set")
	}
}

func TestGuardrailsCrossToolNoOutputDoesNotPersist(t *testing.T) {
	toolA := guardTool("tool_a", func(int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("a")}}, nil
	})
	toolB := guardTool("tool_b", func(int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("b")}}, nil
	})
	toolC := guardTool("tool_c", func(int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("c")}}, nil
	})
	var signals []Signal
	var sawNotice bool
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{toolA, toolB, toolC},
		Guardrails: &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c1", "tool_a", map[string]any{}, "a") },
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c2", "tool_b", map[string]any{}, "b") },
			func(int, *ai.Context) *ai.Message { return toolCallWithText("c3", "tool_c", map[string]any{}, "c") },
			func(_ int, ctx *ai.Context) *ai.Message {
				sawNotice = hasNotice(ctx.Messages)
				return textStop("done")
			},
		),
	})
	a.AddGuardrailSignal(func(s Signal) { signals = append(signals, s) })
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if !sawNotice {
		t.Fatalf("A->B->C cross-tool low-output streak must inject global notice")
	}
	// 红线验证：全局提醒只进请求，不写回对话历史
	for _, m := range a.State().Messages {
		if strings.Contains(m.Text(), "[loop notice:") {
			t.Fatalf("global guardrail notice must not persist into transcript, found %q", m.Text())
		}
	}
	foundNoOutput := false
	for _, s := range signals {
		if s.Kind == SignalNoOutput {
			foundNoOutput = true
		}
	}
	if !foundNoOutput {
		t.Fatalf("AddGuardrailSignal must receive SignalNoOutput, got %+v", signals)
	}
}

func TestGuardrailsParallelBatchRaceSafe(t *testing.T) {
	read := guardTool("read", func(int) (*AgentToolResult, error) {
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("same")}}, nil
	})
	a := NewAgent(AgentOptions{
		Model:         testModel(),
		Tools:         []*AgentTool{read},
		ToolExecution: ToolExecutionParallel,
		Guardrails:    &GuardrailsOptions{},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message {
				return &ai.Message{
					Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
					Content: []ai.ContentBlock{
						ai.ToolCallBlock("c1", "read", map[string]any{"p": "x"}),
						ai.ToolCallBlock("c2", "read", map[string]any{"p": "x"}),
					},
					Timestamp: time.Now().UnixMilli(),
				}
			},
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	var results []string
	for _, m := range a.State().Messages {
		if m.Role == ai.RoleToolResult {
			results = append(results, m.Text())
		}
	}
	if len(results) != 2 {
		t.Fatalf("tool results = %d, want 2", len(results))
	}
	if !strings.Contains(results[1], "same result for the 2th identical call") {
		t.Fatalf("second parallel identical read must trigger no_progress notice, got %q", results[1])
	}
}

func TestAddPrepareNextTurnInjectsMessages(t *testing.T) {
	noop := &AgentTool{
		Name: "noop", Description: "noop",
		Parameters: map[string]any{"type": "object"},
		Execute: func(string, map[string]any, context.Context, AgentToolUpdateCallback) (*AgentToolResult, error) {
			return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
		},
	}
	var injectedSeen bool
	a := NewAgent(AgentOptions{
		Model: testModel(), Tools: []*AgentTool{noop},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "noop", map[string]any{}) },
			func(_ int, ctx *ai.Context) *ai.Message {
				injectedSeen = containsText(ctx.Messages, "mid-flight note")
				return textStop("done")
			},
		),
	})
	a.AddPrepareNextTurn(func(_ context.Context, tc *TurnContext) (*TurnUpdate, error) {
		if len(tc.ToolResults) > 0 {
			return &TurnUpdate{Messages: []*ai.Message{ai.NewUserTextMessage("mid-flight note")}}, nil
		}
		return nil, nil
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if !injectedSeen {
		t.Fatalf("TurnUpdate.Messages must reach the next model request")
	}
}
