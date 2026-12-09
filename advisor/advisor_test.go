package advisor

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// capture 记录顾问请求的入参
type capture struct {
	model  *ai.Model
	llmCtx *ai.Context
	opts   *ai.StreamOptions
}

// replyStream 返回一次性给出 msg 的请求实现
func replyStream(msg *ai.Message, c *capture) agent.StreamFn {
	return func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		if c != nil {
			c.model, c.llmCtx, c.opts = model, llmCtx, opts
		}
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			inner.Push(ai.DoneEvent(msg))
			inner.End(msg)
			return inner, nil
		})
	}
}

// blockingStream 一直等到 ctx 取消才返回中止态
func blockingStream(c *capture) agent.StreamFn {
	return func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		if c != nil {
			c.model, c.llmCtx, c.opts = model, llmCtx, opts
		}
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			go func() {
				<-opts.Context.Done()
				aborted := &ai.Message{
					Role:         ai.RoleAssistant,
					StopReason:   ai.StopReasonAborted,
					ErrorMessage: "aborted",
				}
				inner.Push(ai.ErrorEvent(aborted))
				inner.End(aborted)
			}()
			return inner, nil
		})
	}
}

// testAgent 返回带转录的主循环实例
func testAgent() *agent.Agent {
	return agent.NewAgent(agent.AgentOptions{
		SystemPrompt: "main system prompt",
		Messages: []*ai.Message{
			ai.NewUserTextMessage("fix the bug"),
			{Role: ai.RoleAssistant, Content: []ai.ContentBlock{ai.TextBlock("on it")}},
		},
	})
}

func TestNewValidatesOptions(t *testing.T) {
	if _, err := New(Options{Model: advisorModel(0, nil)}); err == nil {
		t.Fatalf("agent is required")
	}
	if _, err := New(Options{Agent: testAgent()}); err == nil {
		t.Fatalf("model is required")
	}
}

func TestConsultSendsIndependentRequest(t *testing.T) {
	c := &capture{}
	reply := &ai.Message{
		Role:    ai.RoleAssistant,
		Content: []ai.ContentBlock{ai.TextBlock("  1. Verdict — NO_CONCERNS  ")},
		Usage:   &ai.Usage{Input: 1000, Output: 50, CacheRead: 800, TotalTokens: 1050},
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         replyStream(reply, c),
		SessionID:        "sess-1",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}

	review, err := a.Consult(context.Background())
	if err != nil {
		t.Fatalf("consult: %v", err)
	}
	if review.Text != "1. Verdict — NO_CONCERNS" {
		t.Fatalf("unexpected review text %q", review.Text)
	}
	if c.llmCtx.Tools != nil {
		t.Fatalf("advisor request must not carry tools")
	}
	if c.llmCtx.SystemPrompt != PromptOnDemand {
		t.Fatalf("on-demand consult must use the acceptance prompt")
	}
	if c.opts.SessionID != "sess-1" {
		t.Fatalf("session id must be forwarded for cache affinity, got %q", c.opts.SessionID)
	}
	if c.opts.Context == nil {
		t.Fatalf("request context must be wired for timeout and interrupt")
	}
	if !strings.Contains(c.llmCtx.Messages[len(c.llmCtx.Messages)-1].Text(), "<material_notes>") {
		t.Fatalf("material notes must be appended at the tail")
	}

	s := a.Stats()
	if s.Calls != 1 || s.Failures != 0 {
		t.Fatalf("unexpected call stats %+v", s)
	}
	if s.InputFresh != 200 || s.Output != 50 || s.CacheRead != 800 {
		t.Fatalf("usage must be accounted separately, got %+v", s)
	}
}

func TestConsultPassesAPIKey(t *testing.T) {
	c := &capture{}
	reply := &ai.Message{
		Role:       ai.RoleAssistant,
		StopReason: ai.StopReasonStop,
		Content:    []ai.ContentBlock{ai.TextBlock("NO_CONCERNS")},
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(0, nil),
		StreamFn:         replyStream(reply, c),
		APIKey:           "sk-explicit",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err != nil {
		t.Fatalf("consult: %v", err)
	}
	if c.opts.APIKey != "sk-explicit" {
		t.Fatalf("explicit api key must be forwarded to the advisor request, got %q", c.opts.APIKey)
	}
}

func TestConsultInterruptedByNewMessage(t *testing.T) {
	a, err := New(Options{
		Agent:     testAgent(),
		Model:     advisorModel(200000, nil),
		StreamFn:  blockingStream(nil),
		Interrupt: func() bool { return true },
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err == nil ||
		!strings.Contains(err.Error(), "interrupted by a new message") {
		t.Fatalf("expected interrupt error, got %v", err)
	}
	if s := a.Stats(); s.Calls != 1 || s.Failures != 1 {
		t.Fatalf("failure must be counted, got %+v", s)
	}
}

func TestConsultTimesOut(t *testing.T) {
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         blockingStream(nil),
		Timeout:          50 * time.Millisecond,
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("expected timeout error, got %v", err)
	}
}

func TestConsultRejectsEmptyReply(t *testing.T) {
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         replyStream(&ai.Message{Role: ai.RoleAssistant}, nil),
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err == nil || !strings.Contains(err.Error(), "no content") {
		t.Fatalf("expected empty-content error, got %v", err)
	}
}

func TestToolCarriesReviewAndKeepsUsageOut(t *testing.T) {
	reply := &ai.Message{
		Role:    ai.RoleAssistant,
		Content: []ai.ContentBlock{ai.TextBlock("1. Verdict — unmet requirement")},
		Usage:   &ai.Usage{Input: 10, Output: 5, TotalTokens: 15},
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         replyStream(reply, nil),
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}

	tool := a.Tool()
	if tool.Name != ToolName || tool.PromptSnippet == "" {
		t.Fatalf("tool must expose name and prompt snippet")
	}
	if props, ok := tool.Parameters["properties"].(map[string]any); !ok || len(props) != 0 {
		t.Fatalf("advisor tool must take no arguments")
	}

	result, err := tool.Execute("call-1", map[string]any{}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if result.Usage != nil {
		t.Fatalf("advisor usage must not leak into the main transcript accounting")
	}
	if _, ok := result.Details.(*Review); !ok {
		t.Fatalf("review must be carried in details for persistence, got %T", result.Details)
	}
	if !strings.Contains(result.Content[0].Text, "unmet requirement") {
		t.Fatalf("review text must reach the working model")
	}
}

func TestToolKeepsMainModelRunningOnFailure(t *testing.T) {
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         blockingStream(nil),
		Timeout:          50 * time.Millisecond,
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	result, err := a.Tool().Execute("call-1", map[string]any{}, context.Background(), nil)
	if err != nil {
		t.Fatalf("advisor failure must not fail the tool call: %v", err)
	}
	if !strings.Contains(result.Content[0].Text, "did not respond") {
		t.Fatalf("failure must be reported as a normal result, got %q", result.Content[0].Text)
	}
}

func TestPromptInFlightDefaultsToSilence(t *testing.T) {
	if !strings.Contains(PromptInFlight, "NO_CONCERNS") {
		t.Fatalf("in-flight prompt must define the silent verdict")
	}
	if !strings.Contains(PromptInFlight, "NOT finished") {
		t.Fatalf("in-flight prompt must state that unfinished work is normal")
	}
	if !strings.Contains(PromptOnDemand, "unverifiable") {
		t.Fatalf("acceptance prompt must allow an unverifiable verdict")
	}
}
