package advisor

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

func TestConsultLifecycleCallbacksAndStructuredReview(t *testing.T) {
	var starts []ReviewContext
	var finishes []ReviewContext
	var finishReviews []*Review
	var finishErrs []error
	reply := &ai.Message{
		Role:    ai.RoleAssistant,
		Content: []ai.ContentBlock{ai.TextBlock("1. Verdict — unverified\nConcern: missing proof\nEvidence: no test output")},
		Usage:   &ai.Usage{Input: 100, Output: 20, TotalTokens: 120},
	}
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         replyStream(reply, nil),
		SessionID:        "sess-life",
		DisableInterrupt: true,
		Form:             "evidence",
		Lifecycle: Lifecycle{
			OnStart: func(rc ReviewContext) { starts = append(starts, rc) },
			OnFinish: func(rc ReviewContext, rev *Review, err error) {
				finishes = append(finishes, rc)
				finishReviews = append(finishReviews, rev)
				finishErrs = append(finishErrs, err)
			},
		},
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	rev, err := a.ConsultWithReason(context.Background(), "manual")
	if err != nil {
		t.Fatalf("consult: %v", err)
	}
	if len(starts) != 1 || len(finishes) != 1 || finishErrs[0] != nil {
		t.Fatalf("lifecycle counts start=%d finish=%d err=%v", len(starts), len(finishes), finishErrs)
	}
	if starts[0].ID == "" || starts[0].ID != finishes[0].ID || starts[0].Reason != "manual" || starts[0].Form != "evidence" {
		t.Fatalf("review context = %+v / %+v", starts[0], finishes[0])
	}
	if finishes[0].Timeout <= 0 || starts[0].Model == "" {
		t.Fatalf("context missing timeout/model: %+v", starts[0])
	}
	if rev.ID != starts[0].ID || rev.Reason != "manual" || rev.Verdict != "concerns" || rev.Silent {
		t.Fatalf("review = %+v", rev)
	}
	if finishReviews[0] == nil || finishReviews[0].Verdict != "concerns" {
		t.Fatalf("finish review = %+v", finishReviews[0])
	}
	if len(rev.Concerns) == 0 {
		t.Fatalf("expected concerns parsed, got %+v", rev.Concerns)
	}
}

func TestConsultTimeoutAndPanicFireFinish(t *testing.T) {
	// 超时：ErrTimeout 类型错误 + OnFinish
	var finErr error
	var finCount int
	a, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		StreamFn:         blockingStream(nil),
		SessionID:        "sess-timeout",
		Timeout:          30 * time.Millisecond,
		DisableInterrupt: true,
		Lifecycle: Lifecycle{OnFinish: func(rc ReviewContext, rev *Review, err error) {
			finCount++
			finErr = err
		}},
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	if _, err := a.Consult(context.Background()); err == nil || !errors.Is(err, ErrTimeout) {
		t.Fatalf("consult err = %v, want ErrTimeout", err)
	}
	if finCount != 1 || !errors.Is(finErr, ErrTimeout) {
		t.Fatalf("finish count=%d err=%v", finCount, finErr)
	}

	// panic：stream 执行抛出 panic 也必须有 OnFinish(error)
	finCount = 0
	finErr = nil
	a2, err := New(Options{
		Agent:            testAgent(),
		Model:            advisorModel(200000, nil),
		SessionID:        "sess-panic",
		DisableInterrupt: true,
		StreamFn: func(model *ai.Model, ctx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
			panic("boom")
		},
		Lifecycle: Lifecycle{OnFinish: func(rc ReviewContext, rev *Review, err error) {
			finCount++
			finErr = err
		}},
	})
	if err != nil {
		t.Fatalf("new advisor2: %v", err)
	}
	if _, err := a2.Consult(context.Background()); err == nil || !strings.Contains(err.Error(), "panic") {
		t.Fatalf("panic consult err = %v", err)
	}
	if finCount != 1 || finErr == nil {
		t.Fatalf("panic finish count=%d err=%v", finCount, finErr)
	}
}

func TestPeriodicFinalReviewLifecycleFields(t *testing.T) {
	stream := &scriptedAdvisorStream{replies: []*ai.Message{
		advisorReply("1. Verdict — missing test"),
		advisorReply("NO_CONCERNS"),
	}}
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainText("done") },
			func(int, *ai.Context) *ai.Message { return mainText("fixed") },
		),
		SessionID: "sess-final",
	})
	var started, finished []ReviewContext
	var lastRev *Review
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         stream.fn(),
		SessionID:        "sess-final",
		DisableInterrupt: true,
		Lifecycle: Lifecycle{
			OnStart: func(rc ReviewContext) { started = append(started, rc) },
			OnFinish: func(rc ReviewContext, rev *Review, err error) {
				finished = append(finished, rc)
				if rev != nil {
					lastRev = rev
				}
			},
		},
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{Trigger: Trigger{EveryNLoops: 5, SegmentSize: 10}, MaxFinalRejects: 4})
	detach := p.Install()
	defer detach()
	if err := mainAgent.Prompt("do work"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if len(started) != 2 || len(finished) != 2 {
		t.Fatalf("lifecycle start=%d finish=%d, want 2/2", len(started), len(finished))
	}
	if finished[0].Reason != "final" || finished[1].Reason != "final" {
		t.Fatalf("reasons = %q,%q", finished[0].Reason, finished[1].Reason)
	}
	if lastRev == nil || lastRev.Verdict != "pass" || lastRev.MaxRejects != 4 {
		t.Fatalf("last review = %+v", lastRev)
	}
	if lastRev.ID == "" || lastRev.ID != finished[1].ID {
		t.Fatalf("review ID %q != context ID %q", lastRev.ID, finished[1].ID)
	}
}
