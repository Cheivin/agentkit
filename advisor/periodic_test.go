package advisor

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// scriptedAdvisorStream 按顺序返回顾问响应，同时记录每次请求的入参
type scriptedAdvisorStream struct {
	mu       sync.Mutex
	calls    []capture
	replies  []*ai.Message
	fallback *ai.Message
}

func (s *scriptedAdvisorStream) fn() agent.StreamFn {
	return func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		s.mu.Lock()
		idx := len(s.calls)
		s.calls = append(s.calls, capture{model: model, llmCtx: llmCtx, opts: opts})
		var msg *ai.Message
		if idx < len(s.replies) {
			msg = s.replies[idx]
		} else if s.fallback != nil {
			msg = s.fallback
		} else {
			msg = &ai.Message{Role: ai.RoleAssistant, Content: []ai.ContentBlock{ai.TextBlock("NO_CONCERNS")}}
		}
		s.mu.Unlock()
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			inner.Push(ai.DoneEvent(msg))
			inner.End(msg)
			return inner, nil
		})
	}
}

func (s *scriptedAdvisorStream) snapshotCalls() []capture {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]capture(nil), s.calls...)
}

func advisorReply(text string) *ai.Message {
	return &ai.Message{
		Role:    ai.RoleAssistant,
		Content: []ai.ContentBlock{ai.TextBlock(text)},
		Usage:   &ai.Usage{Input: 500, Output: 40, CacheRead: 400, TotalTokens: 540},
	}
}

// mainFakeStream 构造主循环脚本流
func mainFakeStream(scripts ...func(call int, ctx *ai.Context) *ai.Message) agent.StreamFn {
	var mu sync.Mutex
	n := 0
	return func(model *ai.Model, ctx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		mu.Lock()
		call := n
		n++
		mu.Unlock()
		if call >= len(scripts) {
			panic(fmt.Sprintf("mainFakeStream: unexpected call %d", call))
		}
		final := scripts[call](call, ctx)
		s := ai.NewEventStream(16)
		go func() {
			s.Push(ai.AssistantMessageEvent{Type: ai.EventStart, Partial: final})
			s.Push(ai.DoneEvent(final))
			s.End(final)
		}()
		return s
	}
}

func mainText(text string) *ai.Message {
	return &ai.Message{
		Role:       ai.RoleAssistant,
		StopReason: ai.StopReasonStop,
		Content:    []ai.ContentBlock{ai.TextBlock(text)},
		Timestamp:  time.Now().UnixMilli(),
	}
}

func mainToolCall(id, name string, args map[string]any) *ai.Message {
	// 附带足够长的说明文本，避免非护栏测试中误触全局无产出
	note := strings.Repeat("step progress summary ", 22)
	return &ai.Message{
		Role:       ai.RoleAssistant,
		StopReason: ai.StopReasonToolUse,
		Content:    []ai.ContentBlock{ai.TextBlock(note), ai.ToolCallBlock(id, name, args)},
		Timestamp:  time.Now().UnixMilli(),
	}
}

func stubTool(name string, fn func(call int) (*agent.AgentToolResult, error)) *agent.AgentTool {
	var mu sync.Mutex
	n := 0
	return &agent.AgentTool{
		Name: name, Description: "test tool",
		Parameters: map[string]any{"type": "object"},
		Execute: func(_ string, _ map[string]any, _ context.Context, _ agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			mu.Lock()
			n++
			c := n
			mu.Unlock()
			if fn != nil {
				return fn(c)
			}
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("%s#%d", name, c))}}, nil
		},
	}
}

func TestIsNoConcerns(t *testing.T) {
	yes := []string{
		"NO_CONCERNS",
		"  no_concerns. ",
		"`NO_CONCERNS`",
		"1. Verdict — NO_CONCERNS\n2. Findings — all met\n3. Next — none",
		"Verdict: NO_CONCERNS",
		"1. Verdict - NO_CONCERNS!",
	}
	for _, s := range yes {
		if !isNoConcerns(s) {
			t.Fatalf("expected NO_CONCERNS for %q", s)
		}
	}
	no := []string{
		"",
		"NOT NO_CONCERNS",
		"1. Verdict — missing tests",
		"1. Verdict — NO_CONCERNS is premature",
		"Concern: wrong approach",
	}
	for _, s := range no {
		if isNoConcerns(s) {
			t.Fatalf("must not treat %q as NO_CONCERNS", s)
		}
	}
}

// 验收判据 3 / 11：定期模式不挂载工具；55 轮全程无收尾的自主运行下，
// 分段兜底仍产生周期评审（EveryNLoops=5, SegmentSize=10 → 第 50 轮 1 次 + 终审 1 次）
func TestPeriodicDegenerateRun55TurnsTriggersBySegmentSize(t *testing.T) {
	editTool := stubTool("edit", nil)
	advStream := &scriptedAdvisorStream{fallback: advisorReply("NO_CONCERNS")}

	scripts := make([]func(int, *ai.Context) *ai.Message, 0, 56)
	for i := 0; i < 55; i++ {
		idx := i
		scripts = append(scripts, func(int, *ai.Context) *ai.Message {
			return mainToolCall(fmt.Sprintf("c%d", idx), "edit", map[string]any{"file": fmt.Sprintf("f%d.go", idx)})
		})
	}
	scripts = append(scripts, func(int, *ai.Context) *ai.Message { return mainText("all 55 edits done") })

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn:   mainFakeStream(scripts...),
		SessionID:  "sess-55",
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-55",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var reviews []*Review
	p := NewPeriodic(adv, PeriodicOptions{
		Trigger: Trigger{
			EveryNLoops: 5,
			SegmentSize: 10,
		},
		OnReview: func(r *Review) { reviews = append(reviews, r) },
	})
	detach := p.Install()
	defer detach()

	// 定期模式不挂载 advisor() 工具
	for _, tool := range mainAgent.State().Tools {
		if tool.Name == ToolName {
			t.Fatalf("periodic mode must not mount the advisor tool")
		}
	}

	if err := mainAgent.Prompt("refactor 55 files"); err != nil {
		t.Fatalf("prompt: %v", err)
	}

	calls := advStream.snapshotCalls()
	if len(calls) != 2 {
		t.Fatalf("advisor calls = %d, want 2 (1 periodic at 50th action + 1 final)", len(calls))
	}
	if calls[0].llmCtx.SystemPrompt != PromptInFlight {
		t.Fatalf("periodic review must use PromptInFlight")
	}
	if calls[1].llmCtx.SystemPrompt != PromptOnDemand {
		t.Fatalf("final review must use PromptOnDemand")
	}
	for i, c := range calls {
		if c.llmCtx.Tools != nil {
			t.Fatalf("call %d must not pass tools to advisor", i)
		}
		if c.opts.SessionID != "sess-55" {
			t.Fatalf("call %d session id = %q, want sess-55", i, c.opts.SessionID)
		}
	}
	if len(reviews) != 2 || reviews[0].Reason != "periodic" || reviews[1].Reason != "final" {
		t.Fatalf("unexpected review reasons: %+v", reviews)
	}
	// 定期沉默评审不注入主转录
	for _, m := range mainAgent.State().Messages {
		if IsReviewMessage(m) {
			t.Fatalf("silent NO_CONCERNS review must not be injected into main transcript")
		}
	}
}

// 验收判据 11 变体：SegmentSize=5 时 55 轮无收尾产生 2 次周期评审（第 25、50 轮）+ 终审
func TestPeriodicDegenerateRun55TurnsSegmentSize5(t *testing.T) {
	editTool := stubTool("edit", nil)
	advStream := &scriptedAdvisorStream{fallback: advisorReply("NO_CONCERNS")}

	scripts := make([]func(int, *ai.Context) *ai.Message, 0, 56)
	for i := 0; i < 55; i++ {
		idx := i
		scripts = append(scripts, func(int, *ai.Context) *ai.Message {
			return mainToolCall(fmt.Sprintf("c%d", idx), "edit", map[string]any{"file": fmt.Sprintf("f%d.go", idx)})
		})
	}
	scripts = append(scripts, func(int, *ai.Context) *ai.Message { return mainText("done") })

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn:   mainFakeStream(scripts...),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-seg5",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var periodicCount int
	p := NewPeriodic(adv, PeriodicOptions{
		Trigger: Trigger{
			EveryNLoops: 5,
			SegmentSize: 5,
			Backoff:     Backoff{Disabled: true},
		},
		OnReview: func(r *Review) {
			if r.Reason == "periodic" {
				periodicCount++
			}
		},
	})
	defer p.Install()()

	if err := mainAgent.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if periodicCount != 2 {
		t.Fatalf("periodic reviews = %d, want 2 (at 25th and 50th action)", periodicCount)
	}
}

// 验收判据 12：ReadWeight=0 时纯读 loop 不推进分段计数；guardrails 未就绪时退回 1 保守计
func TestPeriodicReadWeightZeroAndFallback(t *testing.T) {
	runReadOnly := func(withGuardrails bool) (periodicCalls int, state PeriodicState) {
		readTool := stubTool("read", func(call int) (*agent.AgentToolResult, error) {
			// 每次返回不同内容，避免触发 no_progress 护栏信号
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("file-%d", call))}}, nil
		})
		advStream := &scriptedAdvisorStream{fallback: advisorReply("NO_CONCERNS")}

		scripts := make([]func(int, *ai.Context) *ai.Message, 0, 11)
		for i := 0; i < 10; i++ {
			idx := i
			scripts = append(scripts, func(int, *ai.Context) *ai.Message {
				return mainToolCall(fmt.Sprintf("r%d", idx), "read", map[string]any{"path": fmt.Sprintf("f%d", idx)})
			})
		}
		scripts = append(scripts, func(int, *ai.Context) *ai.Message { return mainText("done reading") })

		opts := agent.AgentOptions{
			Model:    advisorModel(200000, nil),
			Tools:    []*agent.AgentTool{readTool},
			StreamFn: mainFakeStream(scripts...),
		}
		if withGuardrails {
			opts.Guardrails = &agent.GuardrailsOptions{}
		}
		mainAgent := agent.NewAgent(opts)
		adv, err := New(Options{
			Agent:            mainAgent,
			Model:            advisorModel(200000, nil),
			StreamFn:         advStream.fn(),
			SessionID:        "sess-ro",
			DisableInterrupt: true,
		})
		if err != nil {
			t.Fatalf("new advisor: %v", err)
		}
		p := NewPeriodic(adv, PeriodicOptions{
			Trigger: Trigger{
				EveryNLoops: 2,
				SegmentSize: 5,
			},
			OnReview: func(r *Review) {
				if r.Reason == "periodic" {
					periodicCalls++
				}
			},
		})
		defer p.Install()()

		if err := mainAgent.Prompt("inspect codebase"); err != nil {
			t.Fatalf("prompt: %v", err)
		}
		return periodicCalls, p.State()
	}

	// 护栏就绪 → ReadWeight 自动取 0 → 10 次纯读 0 次周期评审
	gotWithGuard, stWith := runReadOnly(true)
	if stWith.EffectiveReadWeight != 0 {
		t.Fatalf("with guardrails: EffectiveReadWeight = %v, want 0", stWith.EffectiveReadWeight)
	}
	if gotWithGuard != 0 {
		t.Fatalf("with guardrails (ReadWeight=0): periodic calls = %d, want 0", gotWithGuard)
	}

	// 护栏未就绪 → ReadWeight 自动退回 1 → 10 次读 = 2 个段 = 1 次周期评审
	gotWithoutGuard, stWithout := runReadOnly(false)
	if stWithout.EffectiveReadWeight != 1 {
		t.Fatalf("without guardrails: EffectiveReadWeight = %v, want 1", stWithout.EffectiveReadWeight)
	}
	if gotWithoutGuard != 1 {
		t.Fatalf("without guardrails (fallback ReadWeight=1): periodic calls = %d, want 1", gotWithoutGuard)
	}
}

// 动作权重核对：bash 按变更计（1）、code 权重更高（默认 2）、未知工具按变更计（1）
func TestPeriodicActionWeights(t *testing.T) {
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Guardrails: &agent.GuardrailsOptions{},
	})
	adv, err := New(Options{
		Agent:     mainAgent,
		Model:     advisorModel(200000, nil),
		StreamFn:  (&scriptedAdvisorStream{}).fn(),
		SessionID: "sess-w",
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{})
	if w := p.actionWeight("read"); w != 0 {
		t.Fatalf("read weight = %v, want 0", w)
	}
	if w := p.actionWeight("bash"); w != 1 {
		t.Fatalf("bash weight = %v, want 1 (mutating)", w)
	}
	if w := p.actionWeight("code"); w != DefaultCodeWeight {
		t.Fatalf("code weight = %v, want %v", w, DefaultCodeWeight)
	}
	if w := p.actionWeight("custom_mcp_tool"); w != 1 {
		t.Fatalf("unknown tool weight = %v, want 1 (conservative)", w)
	}
}

// 自适应 Backoff：连续 NO_CONCERNS 翻倍至上限，顾问一旦有意见立即回基础值
func TestPeriodicBackoffAndReset(t *testing.T) {
	editTool := stubTool("edit", nil)
	advStream := &scriptedAdvisorStream{
		replies: []*ai.Message{
			advisorReply("NO_CONCERNS"),             // #1 沉默：consecutive=1，间隔保持 1
			advisorReply("NO_CONCERNS"),             // #2 沉默：consecutive=2，间隔翻倍 1→2
			advisorReply("NO_CONCERNS"),             // #3 沉默：consecutive=3，间隔翻倍 2→3（封顶 MaxEveryNLoops=3）
			advisorReply("1. Concern — wrong path"), // #4 有意见：间隔立刻回基础值 1
			advisorReply("NO_CONCERNS"),             // #5 终审通过
		},
	}

	// 每次 edit 达 SegmentSize=1 即闭合 1 个 loop：
	// loop 1 → 评审#1(NO, eff=1)
	// loop 2 → 评审#2(NO, eff=2)
	// loop 3,4 → 评审#3(NO, eff=3)
	// loop 5,6,7 → 评审#4(Concern, eff=1，注入意见)
	// 文本收尾 → 评审#5(终审 NO)
	scripts := make([]func(int, *ai.Context) *ai.Message, 0, 8)
	for i := 0; i < 7; i++ {
		idx := i
		scripts = append(scripts, func(int, *ai.Context) *ai.Message {
			return mainToolCall(fmt.Sprintf("e%d", idx), "edit", map[string]any{"i": idx})
		})
	}
	scripts = append(scripts, func(_ int, ctx *ai.Context) *ai.Message {
		// 确认 #4 意见已注入下一次主模型请求
		found := false
		for _, m := range ctx.Messages {
			if IsReviewMessage(m) && strings.Contains(m.Text(), "wrong path") {
				found = true
			}
		}
		if !found {
			t.Fatalf("mid-flight concern must be injected into the next model request")
		}
		return mainText("fixed path")
	})

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn:   mainFakeStream(scripts...),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-bo",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var loopsAtReview []int
	var effAfterReview []int
	var p *Periodic
	p = NewPeriodic(adv, PeriodicOptions{
		Trigger: Trigger{
			EveryNLoops: 1,
			SegmentSize: 1,
			Backoff:     Backoff{MaxEveryNLoops: 3},
		},
		OnReview: func(r *Review) {
			loopsAtReview = append(loopsAtReview, r.Loop)
			effAfterReview = append(effAfterReview, p.State().EffectiveEveryN)
		},
	})
	defer p.Install()()

	if err := mainAgent.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	wantLoops := []int{1, 2, 4, 7, 8}
	if fmt.Sprint(loopsAtReview) != fmt.Sprint(wantLoops) {
		t.Fatalf("review loops = %v, want %v", loopsAtReview, wantLoops)
	}
	wantEff := []int{1, 2, 3, 1, 1}
	if fmt.Sprint(effAfterReview) != fmt.Sprint(wantEff) {
		t.Fatalf("effective EveryN after each review = %v, want %v", effAfterReview, wantEff)
	}
}

// 验收判据 4 / 9：终审否决停止 → 主模型同一轮补做 → 再审通过
func TestPeriodicFinalReviewVetoAndReworkPasses(t *testing.T) {
	editTool := stubTool("edit", nil)
	advStream := &scriptedAdvisorStream{
		replies: []*ai.Message{
			advisorReply("1. Verdict — missing unit test\n2. Findings — unmet\n3. Next — add test"),
			advisorReply("NO_CONCERNS"),
		},
	}

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainText("done without tests") },
			func(_ int, ctx *ai.Context) *ai.Message {
				found := false
				for _, m := range ctx.Messages {
					if IsReviewMessage(m) && strings.Contains(m.Text(), "missing unit test") {
						found = true
					}
				}
				if !found {
					t.Fatalf("final review feedback must reach the working model")
				}
				return mainToolCall("e1", "edit", map[string]any{"file": "foo_test.go"})
			},
			func(int, *ai.Context) *ai.Message { return mainText("added unit tests and verified") },
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-rework",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{})
	defer p.Install()()

	if err := mainAgent.Prompt("implement feature with tests"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	calls := advStream.snapshotCalls()
	if len(calls) != 2 {
		t.Fatalf("final review calls = %d, want 2", len(calls))
	}
	// 第二次送审时，前一次顾问意见应被 renderSegments 标成 ADVISOR REVIEW 而非 USER
	// （多消息材料：逐条检查，系统提示消息本身不含转录内容）
	lastMat := ""
	for _, m := range calls[1].llmCtx.Messages[1:] {
		lastMat += m.Text() + "\n"
	}
	if !strings.Contains(lastMat, "ADVISOR REVIEW:") {
		t.Fatalf("prior advisor review must render as ADVISOR REVIEW, got:\n%s", lastMat)
	}
}

// 验收判据 9：同一用户回合终审累计 4 次未通过即熔断停止并留存未解决意见
func TestPeriodicFinalReviewCircuitBreaksAfter4Rejects(t *testing.T) {
	advStream := &scriptedAdvisorStream{
		fallback: advisorReply("1. Verdict — still unmet"),
	}
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainText("attempt 1") },
			func(int, *ai.Context) *ai.Message { return mainText("attempt 2") },
			func(int, *ai.Context) *ai.Message { return mainText("attempt 3") },
			func(int, *ai.Context) *ai.Message { return mainText("attempt 4") },
			func(int, *ai.Context) *ai.Message {
				t.Fatalf("5th attempt must not happen after 4-reject circuit breaker")
				return mainText("attempt 5")
			},
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-cb4",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var reviews []*Review
	p := NewPeriodic(adv, PeriodicOptions{
		OnReview: func(r *Review) { reviews = append(reviews, r) },
	})
	defer p.Install()()

	if err := mainAgent.Prompt("do something hard"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if len(reviews) != 4 {
		t.Fatalf("final reviews = %d, want 4", len(reviews))
	}
	for i := 0; i < 3; i++ {
		if reviews[i].CircuitBroken {
			t.Fatalf("review %d must not trip circuit breaker yet", i+1)
		}
	}
	if !reviews[3].CircuitBroken {
		t.Fatalf("4th consecutive rejection must trip circuit breaker")
	}
}

// 验收判据 9：候选与证据未变仍被否决立即熔断
func TestPeriodicFinalReviewCircuitBreaksWhenUnchanged(t *testing.T) {
	advStream := &scriptedAdvisorStream{
		fallback: advisorReply("1. Verdict — needs proof"),
	}
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainText("same reply") },
			func(int, *ai.Context) *ai.Message { return mainText("same reply") },
			func(int, *ai.Context) *ai.Message {
				t.Fatalf("unchanged candidate+evidence must stop immediately on 2nd rejection")
				return mainText("unreachable")
			},
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-unchanged",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var reviews []*Review
	p := NewPeriodic(adv, PeriodicOptions{
		OnReview: func(r *Review) { reviews = append(reviews, r) },
	})
	defer p.Install()()

	if err := mainAgent.Prompt("go"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if len(reviews) != 2 || reviews[0].CircuitBroken || !reviews[1].CircuitBroken {
		t.Fatalf("expected 2nd rejection with unchanged candidate to break circuit, got %+v", reviews)
	}
}

// 验收判据 13：不重复实现空转检测，只订阅 guardrails 信号
func TestPeriodicSubscribesToGuardrailSignals(t *testing.T) {
	flaky := stubTool("bash", func(int) (*agent.AgentToolResult, error) {
		return nil, errors.New("command failed")
	})
	advStream := &scriptedAdvisorStream{
		replies: []*ai.Message{
			advisorReply("1. Concern — wrong command\n2. Evidence — bash failed twice\n3. Correction — check syntax"),
			advisorReply("NO_CONCERNS"),
		},
	}

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{flaky},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainToolCall("b1", "bash", map[string]any{"cmd": "bad"}) },
			func(int, *ai.Context) *ai.Message { return mainToolCall("b2", "bash", map[string]any{"cmd": "bad"}) },
			func(int, *ai.Context) *ai.Message { return mainText("changed approach and fixed") },
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-sig",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var reviews []*Review
	// 故意设大间隔（EveryNLoops=50, SegmentSize=50），证明触发完全来自 guardrails 信号订阅
	p := NewPeriodic(adv, PeriodicOptions{
		Trigger:  Trigger{EveryNLoops: 50, SegmentSize: 50},
		OnReview: func(r *Review) { reviews = append(reviews, r) },
	})
	defer p.Install()()

	if err := mainAgent.Prompt("run build"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if len(reviews) != 2 {
		t.Fatalf("reviews = %d, want 2 (1 guardrail-triggered + 1 final), got %+v", len(reviews), reviews)
	}
	if reviews[0].Reason != "guardrail" {
		t.Fatalf("first review reason = %q, want guardrail", reviews[0].Reason)
	}
	calls := advStream.snapshotCalls()
	tail := calls[0].llmCtx.Messages[len(calls[0].llmCtx.Messages)-1].Text()
	if !strings.Contains(tail, "loop guardrail signal (exact_failure/") {
		t.Fatalf("guardrail signal must be surfaced in material notes, got:\n%s", tail)
	}
}

// 验收判据 5：周期与终审超时后主模型继续，不自动重试
func TestPeriodicTimeoutContinuesWithoutRetry(t *testing.T) {
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model: advisorModel(200000, nil),
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainText("done") },
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         blockingStream(nil),
		Timeout:          40 * time.Millisecond,
		SessionID:        "sess-to",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{})
	defer p.Install()()

	if err := mainAgent.Prompt("go"); err != nil {
		t.Fatalf("prompt must continue after advisor timeout, got %v", err)
	}
	if s := adv.Stats(); s.Calls != 1 || s.Failures != 1 {
		t.Fatalf("failed advisor call must not auto-retry, stats = %+v", s)
	}
}

// 硬边界（压缩 / 模型变更）有活动才闭合段，无活动不空刷；重合只审一次
func TestPeriodicHardBoundariesAndCoincidence(t *testing.T) {
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Guardrails: &agent.GuardrailsOptions{},
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         (&scriptedAdvisorStream{}).fn(),
		SessionID:        "sess-hb",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{Trigger: Trigger{EveryNLoops: 5, SegmentSize: 10}})

	// 无活动时切模型/压缩不空加 loop
	p.OnBoundary(BoundaryModel)
	p.OnBoundary(BoundaryCompaction)
	if st := p.State(); st.TotalLoops != 0 {
		t.Fatalf("idle hard boundaries must not increment loops, got %+v", st)
	}

	// 发生一次变更动作后再压缩 → 闭合 1 个 loop 并清零段内动作
	_, _ = p.PrepareNextTurn(context.Background(), &agent.TurnContext{
		ToolResults: []*ai.Message{{Role: ai.RoleToolResult, ToolName: "edit"}},
	})
	p.OnBoundary(BoundaryCompaction)
	if st := p.State(); st.TotalLoops != 1 || st.LoopsSinceReview != 1 || st.SegmentActions != 0 {
		t.Fatalf("compaction after activity must close segment, got %+v", st)
	}

	// 连续再切一次模型（此刻段内无活动）→ 不空加
	p.OnBoundary(BoundaryModel)
	if st := p.State(); st.TotalLoops != 1 {
		t.Fatalf("consecutive boundary with no activity must not double-count, got %+v", st)
	}
}

// 周期触发与回复前终审重合时只审一次；新用户回合重置终审熔断计数
func TestPeriodicCoincidenceReviewsOnceAndUserPromptResetsCircuit(t *testing.T) {
	editTool := stubTool("edit", nil)
	advStream := &scriptedAdvisorStream{
		replies: []*ai.Message{
			advisorReply("NO_CONCERNS"),            // 回合 1：软边界恰好到达 EveryNLoops=1，重合只审 1 次（终审）
			advisorReply("1. Verdict — bad"),       // 回合 2 终审 #1
			advisorReply("1. Verdict — still bad"), // 回合 2 终审 #2（候选未变 → 熔断）
			advisorReply("NO_CONCERNS"),            // 回合 3：新用户消息重置熔断后可再次终审
		},
	}
	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			// 回合 1：1 次 edit（< SegmentSize=10）后文本收尾 → 软边界闭合使 loops=1 == EveryNLoops=1
			func(int, *ai.Context) *ai.Message { return mainToolCall("e1", "edit", map[string]any{"p": "a"}) },
			func(int, *ai.Context) *ai.Message { return mainText("round 1 done") },
			// 回合 2：两次相同回复触发未变熔断
			func(int, *ai.Context) *ai.Message { return mainText("stuck") },
			func(int, *ai.Context) *ai.Message { return mainText("stuck") },
			// 回合 3：新用户消息后再次正常终审
			func(int, *ai.Context) *ai.Message { return mainText("round 3 done") },
		),
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         advStream.fn(),
		SessionID:        "sess-coincide",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	var reasons []string
	p := NewPeriodic(adv, PeriodicOptions{
		Trigger:  Trigger{EveryNLoops: 1, SegmentSize: 10},
		OnReview: func(r *Review) { reasons = append(reasons, r.Reason) },
	})
	defer p.Install()()

	if err := mainAgent.Prompt("round 1"); err != nil {
		t.Fatalf("round 1: %v", err)
	}
	if len(reasons) != 1 || reasons[0] != "final" {
		t.Fatalf("coincident periodic+final must review once as final, got %v", reasons)
	}
	if err := mainAgent.Prompt("round 2"); err != nil {
		t.Fatalf("round 2: %v", err)
	}
	if err := mainAgent.Prompt("round 3"); err != nil {
		t.Fatalf("round 3: %v", err)
	}
	if len(reasons) != 4 {
		t.Fatalf("round 3 must review again after user prompt resets circuit, got %v", reasons)
	}
}

// TestPeriodicUninstallRemovesHooks 卸载后旧钩子被移除：重绑新控制器互不干扰，
// 反复切会话不在 Agent 上累积死闭包（卸载走 Add* 返回的移除函数）
func TestPeriodicUninstallRemovesHooks(t *testing.T) {
	editTool := stubTool("edit", nil)
	adv1 := &scriptedAdvisorStream{fallback: advisorReply("NO_CONCERNS")}
	adv2 := &scriptedAdvisorStream{fallback: advisorReply("NO_CONCERNS")}

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{editTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainToolCall("c1", "edit", map[string]any{"f": "1.go"}) },
			func(int, *ai.Context) *ai.Message { return mainText("done") },
		),
	})

	newPeriodic := func(stream *scriptedAdvisorStream) *Periodic {
		adv, err := New(Options{
			Agent:            mainAgent,
			Model:            advisorModel(200000, nil),
			StreamFn:         stream.fn(),
			SessionID:        "sess-unbind",
			DisableInterrupt: true,
		})
		if err != nil {
			t.Fatalf("new advisor: %v", err)
		}
		return NewPeriodic(adv, PeriodicOptions{Trigger: Trigger{EveryNLoops: 100}})
	}

	detach1 := newPeriodic(adv1).Install()
	detach1()
	detach1() // 幂等

	p2 := newPeriodic(adv2)
	detach2 := p2.Install()
	defer detach2()

	if err := mainAgent.Prompt("one edit"); err != nil {
		t.Fatalf("prompt: %v", err)
	}
	if calls := adv1.snapshotCalls(); len(calls) != 0 {
		t.Fatalf("uninstalled controller must receive no advisor calls, got %d", len(calls))
	}
	if calls := adv2.snapshotCalls(); len(calls) != 1 {
		t.Fatalf("rebound controller must review once (final), got %d", len(calls))
	}
}

// TestPeriodicKeepsGuardrailSignalsOnFailure 顾问请求失败时护栏信号不丢：
// 已取走的信号塞回待办，下一次成功请求仍作为附注送审
func TestPeriodicKeepsGuardrailSignalsOnFailure(t *testing.T) {
	// 固定返回同结果：第 2 次同参数调用触发 guardrail no_progress 信号
	readTool := stubTool("read", func(int) (*agent.AgentToolResult, error) {
		return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("same content")}}, nil
	})

	// 第一次请求返回错误终止态，后续请求沉默；记录每次请求入参
	var mu sync.Mutex
	var llmCtxs []*ai.Context
	replied := 0
	failFirst := func(model *ai.Model, llmCtx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		mu.Lock()
		n := replied
		replied++
		llmCtxs = append(llmCtxs, llmCtx)
		mu.Unlock()
		return ai.LazyStream(func() (*ai.EventStream, error) {
			inner := ai.NewEventStream(1)
			if n == 0 {
				errMsg := &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonError, ErrorMessage: "advisor down"}
				inner.Push(ai.ErrorEvent(errMsg))
				inner.End(errMsg)
			} else {
				msg := advisorReply("NO_CONCERNS")
				inner.Push(ai.DoneEvent(msg))
				inner.End(msg)
			}
			return inner, nil
		})
	}

	mainAgent := agent.NewAgent(agent.AgentOptions{
		Model:      advisorModel(200000, nil),
		Tools:      []*agent.AgentTool{readTool},
		Guardrails: &agent.GuardrailsOptions{},
		StreamFn: mainFakeStream(
			func(int, *ai.Context) *ai.Message { return mainToolCall("c1", "read", map[string]any{"p": "same.go"}) },
			func(int, *ai.Context) *ai.Message { return mainToolCall("c2", "read", map[string]any{"p": "same.go"}) },
			func(int, *ai.Context) *ai.Message { return mainText("read the same file twice, nothing new") },
		),
		SessionID: "sess-sig",
	})
	adv, err := New(Options{
		Agent:            mainAgent,
		Model:            advisorModel(200000, nil),
		StreamFn:         failFirst,
		SessionID:        "sess-sig",
		DisableInterrupt: true,
	})
	if err != nil {
		t.Fatalf("new advisor: %v", err)
	}
	p := NewPeriodic(adv, PeriodicOptions{Trigger: Trigger{EveryNLoops: 1}})
	detach := p.Install()
	defer detach()

	if err := mainAgent.Prompt("read twice"); err != nil {
		t.Fatalf("prompt: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	// 第 1 次周期评审（read 权重 0，由第 2 轮的 no_progress 信号触发）失败，
	// 第 2 次是紧随其后的回复前终审
	if len(llmCtxs) != 2 {
		t.Fatalf("expected failed periodic consult + final review, got %d requests", len(llmCtxs))
	}
	tail := llmCtxs[1].Messages[len(llmCtxs[1].Messages)-1].Text()
	if !strings.Contains(tail, "loop guardrail signal") {
		t.Fatalf("signals fetched before the failed consult must be re-queued and sent with the final review, tail: %s", tail)
	}
}
