package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

// containsText 报告消息列表里是否有指定文本
func containsText(msgs []*ai.Message, want string) bool {
	for _, m := range msgs {
		if m != nil && m.Text() == want {
			return true
		}
	}
	return false
}

func TestTurnStoppingVetoResumesSampling(t *testing.T) {
	var calls int
	a := NewAgent(AgentOptions{
		Model: testModel(),
		TurnStopping: []TurnStoppingHandler{
			func(ctx context.Context, c TurnStoppingContext) (*TurnStoppingDecision, error) {
				if ctx == nil {
					t.Fatalf("handler must receive a context")
				}
				calls++
				if c.Message == nil {
					t.Fatalf("handler must receive the last assistant message")
				}
				if calls == 1 {
					if c.Message.Text() != "first" {
						t.Fatalf("first review saw %q, want %q", c.Message.Text(), "first")
					}
					return &TurnStoppingDecision{
						Continue: true,
						Messages: []*ai.Message{ai.NewUserTextMessage("double check")},
					}, nil
				}
				return nil, nil
			},
		},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return textStop("first") },
			func(_ int, ctx *ai.Context) *ai.Message {
				if !containsText(ctx.Messages, "double check") {
					t.Fatalf("veto message must reach the next request")
				}
				return textStop("second")
			},
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if calls != 2 {
		t.Fatalf("handler calls = %d, want 2 (one per stop attempt)", calls)
	}
}

func TestTurnStoppingBailsOnFirstVeto(t *testing.T) {
	var first, second int
	a := NewAgent(AgentOptions{
		Model: testModel(),
		TurnStopping: []TurnStoppingHandler{
			func(context.Context, TurnStoppingContext) (*TurnStoppingDecision, error) {
				first++
				if first == 1 {
					return &TurnStoppingDecision{
						Continue: true,
						Messages: []*ai.Message{ai.NewUserTextMessage("again")},
					}, nil
				}
				return nil, nil
			},
			func(context.Context, TurnStoppingContext) (*TurnStoppingDecision, error) {
				second++
				return nil, nil
			},
		},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return textStop("first") },
			func(int, *ai.Context) *ai.Message { return textStop("second") },
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if first != 2 {
		t.Fatalf("first handler calls = %d, want 2", first)
	}
	if second != 1 {
		t.Fatalf("second handler calls = %d, want 1 (bailed on the first veto)", second)
	}
}

func TestTurnStoppingSkipsToolTurns(t *testing.T) {
	var seen []string
	noopTool := &AgentTool{
		Name: "noop", Description: "no-op",
		Parameters: map[string]any{"type": "object"},
		Execute: func(string, map[string]any, context.Context, AgentToolUpdateCallback) (*AgentToolResult, error) {
			return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
		},
	}
	a := NewAgent(AgentOptions{
		Model: testModel(),
		Tools: []*AgentTool{noopTool},
		TurnStopping: []TurnStoppingHandler{
			func(_ context.Context, c TurnStoppingContext) (*TurnStoppingDecision, error) {
				seen = append(seen, c.Message.Text())
				return nil, nil
			},
		},
		StreamFn: fakeStream(
			func(int, *ai.Context) *ai.Message { return toolCallStop("c1", "noop", map[string]any{}) },
			func(int, *ai.Context) *ai.Message { return textStop("done") },
		),
	})
	if err := a.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if len(seen) != 1 || seen[0] != "done" {
		t.Fatalf("review must run only when the agent is about to stop, saw %v", seen)
	}
}

func TestTurnStoppingErrorAbortsRun(t *testing.T) {
	sentinel := errors.New("review failed")
	a := NewAgent(AgentOptions{
		Model: testModel(),
		TurnStopping: []TurnStoppingHandler{
			func(context.Context, TurnStoppingContext) (*TurnStoppingDecision, error) {
				return nil, sentinel
			},
		},
		StreamFn: fakeStream(func(int, *ai.Context) *ai.Message { return textStop("done") }),
	})
	if err := a.Prompt("go"); !errors.Is(err, sentinel) {
		t.Fatalf("prompt err = %v, want %v", err, sentinel)
	}
}

func TestTurnStoppingContextCancelsOnAbort(t *testing.T) {
	var a *Agent
	a = NewAgent(AgentOptions{
		Model: testModel(),
		TurnStopping: []TurnStoppingHandler{
			func(ctx context.Context, _ TurnStoppingContext) (*TurnStoppingDecision, error) {
				go a.Abort()
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-time.After(2 * time.Second):
					return nil, errors.New("hook context was not canceled")
				}
			},
		},
		StreamFn: fakeStream(func(int, *ai.Context) *ai.Message { return textStop("done") }),
	})
	if err := a.Prompt("go"); !errors.Is(err, context.Canceled) {
		t.Fatalf("prompt err = %v, want context.Canceled", err)
	}
}

func TestPrepareNextTurnContextCancelsOnAbort(t *testing.T) {
	var a *Agent
	a = NewAgent(AgentOptions{
		Model: testModel(),
		PrepareNextTurn: func(ctx context.Context, _ *TurnContext) (*TurnUpdate, error) {
			go a.Abort()
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(2 * time.Second):
				return nil, errors.New("hook context was not canceled")
			}
		},
		StreamFn: fakeStream(func(int, *ai.Context) *ai.Message { return textStop("done") }),
	})
	if err := a.Prompt("go"); !errors.Is(err, context.Canceled) {
		t.Fatalf("prompt err = %v, want context.Canceled", err)
	}
}

func TestAddHooksReturnRemovableFunctions(t *testing.T) {
	a := NewAgent(AgentOptions{Model: testModel()})

	// 移除后切片真正缩短：反复重绑（切会话）不得累积死闭包
	rmP := a.AddPrepareNextTurn(func(context.Context, *TurnContext) (*TurnUpdate, error) { return nil, nil })
	rmS := a.AddTurnStopping(func(context.Context, TurnStoppingContext) (*TurnStoppingDecision, error) { return nil, nil })
	rmG := a.AddGuardrailSignal(func(Signal) {})
	if len(a.prepareNextTurns) != 1 || len(a.turnStopping) != 1 || len(a.guardrailSigs) != 1 {
		t.Fatalf("hooks must be registered, got %d/%d/%d", len(a.prepareNextTurns), len(a.turnStopping), len(a.guardrailSigs))
	}

	rmP()
	rmS()
	rmG()
	if len(a.prepareNextTurns) != 0 || len(a.turnStopping) != 0 || len(a.guardrailSigs) != 0 {
		t.Fatalf("hooks must be removed, got %d/%d/%d", len(a.prepareNextTurns), len(a.turnStopping), len(a.guardrailSigs))
	}

	// 重复调用幂等，不 panic
	rmP()
	rmS()
	rmG()

	// 按条目身份移除：只删自己注册的条目，不影响其他订阅者
	_ = a.AddPrepareNextTurn(func(context.Context, *TurnContext) (*TurnUpdate, error) { return nil, nil })
	rmKeepS := a.AddTurnStopping(func(context.Context, TurnStoppingContext) (*TurnStoppingDecision, error) { return nil, nil })
	if len(a.prepareNextTurns) != 1 || len(a.turnStopping) != 1 {
		t.Fatalf("re-registered hooks must coexist")
	}
	rmKeepS()
	if len(a.turnStopping) != 0 || len(a.prepareNextTurns) != 1 {
		t.Fatalf("only the registered entry must be removed")
	}

	// nil handler 返回空操作移除函数
	nilRM := a.AddPrepareNextTurn(nil)
	nilRM()
	if len(a.prepareNextTurns) != 1 {
		t.Fatalf("nil handler removal must be a no-op")
	}
}
