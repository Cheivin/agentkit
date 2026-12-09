package subagent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// fakeStream 返回脚本化的请求实现（同 agentkit 测试基建口径）；越界时钳到
// 最后一个脚本（切片变量只读，并发扇出无 race）。模拟真实适配器：脚本执行
// 完成后若 ctx 已取消则返回中止终态
func fakeStream(scripts ...func(call int, ctx *ai.Context) *ai.Message) agent.StreamFn {
	var mu sync.Mutex
	n := 0
	return func(model *ai.Model, ctx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		mu.Lock()
		call := n
		n++
		mu.Unlock()
		idx := call
		if idx >= len(scripts) {
			idx = len(scripts) - 1
		}
		s := ai.NewEventStream(4)
		go func() {
			var final *ai.Message
			if len(scripts) > 0 {
				final = scripts[idx](call, ctx)
			} else {
				final = assistantMsg("ok", nil)
			}
			// 确定性检查（不用 select default：两 case 都 ready 时会随机选中
			// default，取消可能永远选不中）。模拟真实适配器的取消行为
			if done := opts.Context.Done(); done != nil {
				select {
				case <-done:
					aborted := &ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopReasonAborted, ErrorMessage: "aborted"}
					s.Push(ai.ErrorEvent(aborted))
					s.End(aborted)
					return
				default:
				}
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.EventStart, Partial: final})
			s.Push(ai.DoneEvent(final))
			s.End(final)
		}()
		return s
	}
}

// toolCallMsg 构造带单个工具调用的助手消息（驱动多轮循环）
func toolCallMsg(id, name string, args map[string]any) *ai.Message {
	return &ai.Message{
		Role:       ai.RoleAssistant,
		StopReason: ai.StopReasonToolUse,
		Content:    []ai.ContentBlock{ai.TextBlock("stepping"), ai.ToolCallBlock(id, name, args)},
	}
}

// assistantMsg 构造助手消息（可选用量）
func assistantMsg(text string, usage *ai.Usage) *ai.Message {
	m := &ai.Message{
		Role:       ai.RoleAssistant,
		StopReason: ai.StopReasonStop,
		Content:    []ai.ContentBlock{ai.TextBlock(text)},
		Usage:      usage,
	}
	return m
}

// echoTool 构造回显工具，记录调用与参数
func echoTool(name, result string, calls *atomic.Int64) *agent.AgentTool {
	return &agent.AgentTool{
		Name: name, Description: "test tool",
		Parameters: map[string]any{"type": "object"},
		Execute: func(string, map[string]any, context.Context, agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			if calls != nil {
				calls.Add(1)
			}
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(result)}}, nil
		},
	}
}

func testModel() *ai.Model {
	return &ai.Model{ID: "sub", Provider: "mock", ContextWindow: 100000}
}

func TestLocalRejectsInvalidRequests(t *testing.T) {
	l := NewLocal(Options{Model: testModel(), StreamFn: fakeStream()})
	if _, err := l.Run(context.Background(), Request{Task: "  "}); err == nil {
		t.Fatalf("empty task must be rejected")
	}
	if _, err := l.Run(context.Background(), Request{Task: "x", Context: "weird"}); err == nil {
		t.Fatalf("unknown context mode must be rejected")
	}
}

func TestLocalDepthLimitRejectsRecursion(t *testing.T) {
	l := NewLocal(Options{Model: testModel(), MaxDepth: 2, StreamFn: fakeStream()})
	if _, err := l.Run(context.Background(), Request{Task: "x", Depth: 2}); err == nil {
		t.Fatalf("depth == max must be rejected")
	}
	if _, err := l.Run(context.Background(), Request{Task: "x", Depth: 3}); err == nil {
		t.Fatalf("depth beyond max must be rejected")
	}
	if _, err := l.Run(context.Background(), Request{Task: "x", Depth: 1}); err != nil {
		t.Fatalf("depth below max must pass: %v", err)
	}
}

func TestLocalRunsIsolatedAndReturnsFinalOnly(t *testing.T) {
	var gotSysPrompt string
	var gotMessages int
	var gotTools int
	stream := fakeStream(
		func(_ int, ctx *ai.Context) *ai.Message {
			gotSysPrompt = ctx.SystemPrompt
			if gotMessages == 0 {
				gotMessages = len(ctx.Messages) // 只记首请求：child 必须从全新转录起步
			}
			return toolCallMsg("c1", "read", map[string]any{"p": "a.go"})
		},
		func(_ int, ctx *ai.Context) *ai.Message {
			return assistantMsg("FINAL ANSWER: 42", &ai.Usage{Input: 100, Output: 10, TotalTokens: 110})
		},
	)
	echo := echoTool("read", "file content", nil)
	l := NewLocal(Options{
		SystemPrompt: "sub system prompt",
		Model:        testModel(),
		StreamFn:     stream,
		BuildTools:   func(int) []*agent.AgentTool { gotTools++; return []*agent.AgentTool{echo} },
	})
	res, err := l.Run(context.Background(), Request{Task: "find the answer"})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if res.Output != "FINAL ANSWER: 42" {
		t.Fatalf("output must be the final assistant text, got %q", res.Output)
	}
	if gotSysPrompt != "sub system prompt" {
		t.Fatalf("child must use its own system prompt, got %q", gotSysPrompt)
	}
	if gotTools != 1 {
		t.Fatalf("tool factory must be invoked once, got %d", gotTools)
	}
	if gotMessages != 1 {
		t.Fatalf("child transcript must start fresh (task only), got %d prior messages", gotMessages)
	}
	if res.Usage == nil || res.Usage.TotalTokens != 110 {
		t.Fatalf("usage must be aggregated, got %+v", res.Usage)
	}
	if res.SessionID != "" {
		t.Fatalf("local impl has no session id, got %q", res.SessionID)
	}
}

func TestLocalToolSubsetFiltersAndExcludesRecursion(t *testing.T) {
	var seen []string
	stream := fakeStream(func(_ int, ctx *ai.Context) *ai.Message {
		for _, tool := range ctx.Tools {
			seen = append(seen, tool.Name)
		}
		return assistantMsg("done", nil)
	})
	read := echoTool("read", "r", nil)
	grep := echoTool("grep", "g", nil)
	write := echoTool("write", "w", nil)
	deleg := echoTool(DelegateToolName, "d", nil)
	l := NewLocal(Options{
		Model:    testModel(),
		StreamFn: stream,
		BuildTools: func(int) []*agent.AgentTool {
			return []*agent.AgentTool{read, grep, write, deleg}
		},
	})
	// Request.Tools 指定只读子集；委托工具无论怎么配都必须被排除
	if _, err := l.Run(context.Background(), Request{Task: "x", Tools: []string{"read", "grep", DelegateToolName}}); err != nil {
		t.Fatalf("run: %v", err)
	}
	joined := strings.Join(seen, ",")
	if strings.Contains(joined, "write") {
		t.Fatalf("tools outside the requested subset must not reach the child, got %s", joined)
	}
	if strings.Contains(joined, DelegateToolName) {
		t.Fatalf("the delegate tool itself must never reach the child (recursion guard), got %s", joined)
	}
	if !strings.Contains(joined, "read") || !strings.Contains(joined, "grep") {
		t.Fatalf("requested subset must be mounted, got %s", joined)
	}

	// 空 Tools = 继承全部（仍排除委托工具）
	seen = nil
	if _, err := l.Run(context.Background(), Request{Task: "x"}); err != nil {
		t.Fatalf("run: %v", err)
	}
	joined = strings.Join(seen, ",")
	if !strings.Contains(joined, "write") {
		t.Fatalf("empty subset inherits the full derived set, got %s", joined)
	}
	if strings.Contains(joined, DelegateToolName) {
		t.Fatalf("delegate tool must still be excluded, got %s", joined)
	}
}

func TestLocalContextModes(t *testing.T) {
	var firstMsg string
	stream := fakeStream(func(_ int, ctx *ai.Context) *ai.Message {
		if len(ctx.Messages) > 0 {
			firstMsg = ctx.Messages[0].Text()
		}
		return assistantMsg("ok", nil)
	})
	l := NewLocal(Options{
		Model:          testModel(),
		StreamFn:       stream,
		SummaryContext: func(context.Context) (string, error) { return "parent did X and Y", nil },
		ForkContext: func() []*ai.Message {
			return []*ai.Message{ai.NewUserTextMessage("parent transcript line")}
		},
	})

	firstMsg = ""
	if _, err := l.Run(context.Background(), Request{Task: "x", Context: ContextSummary}); err != nil {
		t.Fatalf("summary run: %v", err)
	}
	if !strings.Contains(firstMsg, "parent did X and Y") {
		t.Fatalf("summary mode must inject the parent summary, got %q", firstMsg)
	}

	firstMsg = ""
	if _, err := l.Run(context.Background(), Request{Task: "x", Context: ContextFork}); err != nil {
		t.Fatalf("fork run: %v", err)
	}
	if !strings.Contains(firstMsg, "parent transcript line") {
		t.Fatalf("fork mode must inject the parent transcript, got %q", firstMsg)
	}

	firstMsg = ""
	if _, err := l.Run(context.Background(), Request{Task: "x", Context: ContextFresh}); err != nil {
		t.Fatalf("fresh run: %v", err)
	}
	if firstMsg != "x" {
		t.Fatalf("fresh mode must not inject parent context (first message is the task), got %q", firstMsg)
	}

	// summary 提供者失败降级为 fresh，不报错
	l2 := NewLocal(Options{
		Model:          testModel(),
		StreamFn:       stream,
		SummaryContext: func(context.Context) (string, error) { return "", errors.New("summarizer down") },
	})
	if _, err := l2.Run(context.Background(), Request{Task: "x", Context: ContextSummary}); err != nil {
		t.Fatalf("summary failure must degrade to fresh: %v", err)
	}
}

func TestLocalMaxTurnsGate(t *testing.T) {
	// 每轮都调工具，MaxTurns=2 必须在两轮后停住
	var calls atomic.Int64
	echo := echoTool("read", "r", &calls)
	l := NewLocal(Options{
		Model:    testModel(),
		StreamFn: fakeStream(func(_ int, _ *ai.Context) *ai.Message { return toolCallMsg("c", "read", map[string]any{"p": "a.go"}) }),
		BuildTools: func(int) []*agent.AgentTool {
			return []*agent.AgentTool{echo}
		},
		MaxTurns: 2,
	})
	res, err := l.Run(context.Background(), Request{Task: "loop forever"})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	// MaxTurns=2：两轮执行后第 3 批被 halt（不执行真工具），run 干净收场
	if n := calls.Load(); n != 2 {
		t.Fatalf("tool must run exactly 2 turns before the halt, got %d", n)
	}
	if res.Output != "stepping" {
		t.Fatalf("final assistant text must be returned, got %q", res.Output)
	}
}

func TestLocalTokenBudgetGate(t *testing.T) {
	// 每轮 assistant 携带 1000 token 用量，闸设 2500：第 3 轮事件累计 3000 触发中止
	turn := 0
	l := NewLocal(Options{
		Model: testModel(),
		StreamFn: fakeStream(func(_ int, _ *ai.Context) *ai.Message {
			turn++
			// 带用量的工具调用消息：每轮累计 1000，第 3 轮越过 2500 闸
			return &ai.Message{
				Role:       ai.RoleAssistant,
				StopReason: ai.StopReasonToolUse,
				Content:    []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("step %d", turn)), ai.ToolCallBlock("c", "read", map[string]any{"p": "a.go"})},
				Usage:      &ai.Usage{Input: 900, Output: 100, TotalTokens: 1000},
			}
		}),
		BuildTools:     func(int) []*agent.AgentTool { return []*agent.AgentTool{echoTool("read", "r", nil)} },
		MaxTotalTokens: 2500,
	})
	res, err := l.Run(context.Background(), Request{Task: "burn tokens"})
	if err != nil {
		t.Fatalf("token gate must produce a partial result, not an error: %v", err)
	}
	if !res.Truncated {
		t.Fatalf("token gate must mark the result truncated")
	}
	if res.Usage == nil || res.Usage.TotalTokens < 2500 {
		t.Fatalf("usage must reflect what was consumed, got %+v", res.Usage)
	}
}

func TestLocalParentCancelPropagates(t *testing.T) {
	parentCtx, cancel := context.WithCancel(context.Background())
	started := make(chan struct{})
	l := NewLocal(Options{
		Model: testModel(),
		StreamFn: fakeStream(func(_ int, _ *ai.Context) *ai.Message {
			close(started)
			<-time.After(50 * time.Millisecond)
			return assistantMsg("never reached", nil)
		}),
		Timeout: 30 * time.Second,
	})
	go func() {
		<-started
		cancel()
	}()
	res, err := l.Run(parentCtx, Request{Task: "slow task"})
	if err != nil {
		t.Fatalf("parent cancel must yield a partial result, not an error: %v", err)
	}
	if !res.Truncated {
		t.Fatalf("canceled run must be marked truncated")
	}
}

func TestLocalTimeoutYieldsPartialResult(t *testing.T) {
	l := NewLocal(Options{
		Model: testModel(),
		StreamFn: fakeStream(func(_ int, _ *ai.Context) *ai.Message {
			time.Sleep(200 * time.Millisecond)
			return assistantMsg("too late", nil)
		}),
		Timeout: 50 * time.Millisecond,
	})
	res, err := l.Run(context.Background(), Request{Task: "slow"})
	if err != nil {
		t.Fatalf("timeout must yield a partial result, not an error: %v", err)
	}
	if !res.Truncated {
		t.Fatalf("timed-out run must be marked truncated")
	}
}

func TestLocalAskChannel(t *testing.T) {
	// 第 1 轮调 ask_supervisor 提问，拿到答案后收尾
	var stream agent.StreamFn
	askSeen := false
	stream = fakeStream(
		func(_ int, ctx *ai.Context) *ai.Message {
			for _, tool := range ctx.Tools {
				if tool.Name == AskToolName {
					askSeen = true
				}
			}
			return &ai.Message{
				Role: ai.RoleAssistant, StopReason: ai.StopReasonToolUse,
				Content: []ai.ContentBlock{ai.TextBlock("asking"), ai.ToolCallBlock("q1", AskToolName, map[string]any{"question": "which branch?"})},
			}
		},
		func(_ int, _ *ai.Context) *ai.Message { return assistantMsg("used the answer", nil) },
	)
	l := NewLocal(Options{Model: testModel(), StreamFn: stream})
	res, err := l.Run(context.Background(), Request{
		Task: "decide something",
		Ask:  func(q string) (string, error) { return "use main", nil },
	})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if !askSeen {
		t.Fatalf("ask channel must mount the ask_supervisor tool")
	}
	if res.Output != "used the answer" {
		t.Fatalf("unexpected output %q", res.Output)
	}

	// Ask 为 nil 时不挂提问工具
	askSeen = false
	l2 := NewLocal(Options{Model: testModel(), StreamFn: stream})
	if _, err := l2.Run(context.Background(), Request{Task: "decide yourself"}); err != nil {
		t.Fatalf("run: %v", err)
	}
	if askSeen {
		t.Fatalf("nil ask channel must not mount the ask tool")
	}
}

func TestLocalEventForwarding(t *testing.T) {
	var forwarded int32
	var sourceSeen atomic.Value
	l := NewLocal(Options{
		Model: testModel(),
		StreamFn: fakeStream(func(_ int, _ *ai.Context) *ai.Message {
			return assistantMsg("done", nil)
		}),
		OnEvent: func(source string, ev agent.AgentEvent) {
			atomic.AddInt32(&forwarded, 1)
			sourceSeen.Store(source)
		},
	})
	if _, err := l.Run(context.Background(), Request{Task: "x"}); err != nil {
		t.Fatalf("run: %v", err)
	}
	if atomic.LoadInt32(&forwarded) == 0 {
		t.Fatalf("child events must be forwarded")
	}
	if src, _ := sourceSeen.Load().(string); !strings.HasPrefix(src, "sub:") {
		t.Fatalf("forwarded events must carry a namespaced source, got %q", src)
	}
}

func TestLocalConcurrentFanOut(t *testing.T) {
	// 并发扇出：每个委托独立实例，结果互不串扰
	l := NewLocal(Options{
		Model: testModel(),
		StreamFn: fakeStream(func(call int, _ *ai.Context) *ai.Message {
			return assistantMsg(fmt.Sprintf("result-%d", call), nil)
		}),
	})
	const n = 8
	var wg sync.WaitGroup
	results := make([]string, n)
	errs := make([]error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			res, err := l.Run(context.Background(), Request{Task: fmt.Sprintf("task %d", i)})
			if res != nil {
				results[i] = res.Output
			}
			errs[i] = err
		}(i)
	}
	wg.Wait()
	for i := 0; i < n; i++ {
		if errs[i] != nil {
			t.Fatalf("fan-out %d failed: %v", i, errs[i])
		}
		if !strings.HasPrefix(results[i], "result-") {
			t.Fatalf("fan-out %d got foreign output %q", i, results[i])
		}
	}
}

func TestDelegateToolWrapsAndAggregatesUsage(t *testing.T) {
	d := stubDelegate{res: &Result{
		Output:    "sub conclusion",
		Usage:     &ai.Usage{Input: 500, Output: 50, TotalTokens: 550},
		Truncated: true,
	}}
	tool := DelegateTool(&d, ToolOptions{Depth: 1})
	if tool.Name != DelegateToolName {
		t.Fatalf("tool name = %q", tool.Name)
	}
	res, err := tool.Execute("c1", map[string]any{"task": "  do it  ", "context": "summary"}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if !strings.Contains(res.Content[0].Text, "sub conclusion") {
		t.Fatalf("tool result must carry the subagent output, got %q", res.Content[0].Text)
	}
	if !strings.Contains(res.Content[0].Text, "truncated") {
		t.Fatalf("truncation must be annotated, got %q", res.Content[0].Text)
	}
	if res.Usage == nil || res.Usage.TotalTokens != 550 {
		t.Fatalf("usage must be aggregated into the tool result, got %+v", res.Usage)
	}
	if d.lastReq.Task != "do it" || d.lastReq.Context != ContextSummary || d.lastReq.Depth != 1 {
		t.Fatalf("unexpected request %+v", d.lastReq)
	}

	// 空任务被拒
	res, _ = tool.Execute("c2", map[string]any{"task": ""}, context.Background(), nil)
	if !strings.Contains(res.Content[0].Text, "task is required") {
		t.Fatalf("empty task must be rejected, got %q", res.Content[0].Text)
	}
}

// stubDelegate 记录最近一次请求的假委托
type stubDelegate struct {
	res     *Result
	err     error
	lastReq Request
}

func (s *stubDelegate) Run(_ context.Context, req Request) (*Result, error) {
	s.lastReq = req
	return s.res, s.err
}
