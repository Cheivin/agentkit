package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

// loopConfig carries per-run configuration into the loop.
type loopConfig struct {
	model         *ai.Model
	thinkingLevel string
	sessionID     string
	logger        *slog.Logger
	// streamLogger 是未经 OrDiscard 包装的原始 Logger（nil = 未注入），
	// 供请求层回退到 Models 自带的 logger；loop 自身日志仍用 logger。
	streamLogger *slog.Logger

	streamFn      StreamFn
	toolExecution ToolExecutionMode

	beforeToolCall   func(ctx BeforeToolCallContext) (*BeforeToolCallResult, error)
	afterToolCall    func(ctx AfterToolCallContext) (*AfterToolCallResult, error)
	prepareNextTurns []func(ctx context.Context, c *TurnContext) (*TurnUpdate, error)
	turnStopping     []TurnStoppingHandler
	guardrails       *guardrailController
	beforeRequest    func(ctx *AgentContext, turn int) []*ai.Message
	getAPIKey        func(provider string) string

	getSteeringMessages func() []*ai.Message
	getFollowUpMessages func() []*ai.Message
	// steeringAvailable peeks the steering queue without draining, so a tool
	// batch can interrupt itself mid-flight when a new user message arrives.
	steeringAvailable func() bool
}

// runLoop runs the agent loop with new prompt messages. It implements the
// runAgentLoop: the inner loop processes tool calls and steering messages,
// the outer loop continues when follow-up messages arrive.
func runLoop(prompts []*ai.Message, context *AgentContext, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) error {
	newMessages := append([]*ai.Message{}, prompts...)
	current := &AgentContext{
		SystemPrompt: context.SystemPrompt,
		Messages:     append(append([]*ai.Message{}, context.Messages...), prompts...),
		Tools:        context.Tools,
	}

	if err := emit(AgentEvent{Type: EventAgentStart}); err != nil {
		return err
	}
	if err := emit(AgentEvent{Type: EventTurnStart}); err != nil {
		return err
	}
	for _, p := range prompts {
		if err := emit(AgentEvent{Type: EventMessageStart, Message: p}); err != nil {
			return err
		}
		if err := emit(AgentEvent{Type: EventMessageEnd, Message: p}); err != nil {
			return err
		}
	}
	return runLoopBody(current, newMessages, config, emit, ctx)
}

// runLoopContinue resumes from the existing transcript without adding a
// message.
func runLoopContinue(context *AgentContext, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) error {
	if len(context.Messages) == 0 {
		return errors.New("cannot continue: no messages in context")
	}
	if context.Messages[len(context.Messages)-1].Role == ai.RoleAssistant {
		return errors.New("cannot continue from message role: assistant")
	}
	newMessages := []*ai.Message{}
	current := &AgentContext{
		SystemPrompt: context.SystemPrompt,
		Messages:     append([]*ai.Message{}, context.Messages...),
		Tools:        context.Tools,
	}
	if err := emit(AgentEvent{Type: EventAgentStart}); err != nil {
		return err
	}
	if err := emit(AgentEvent{Type: EventTurnStart}); err != nil {
		return err
	}
	return runLoopBody(current, newMessages, config, emit, ctx)
}

// runLoopBody is the main loop shared by runLoop and runLoopContinue.
func runLoopBody(current *AgentContext, newMessages []*ai.Message, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) error {
	firstTurn := true
	started := time.Now()
	modelID := ""
	if config.model != nil {
		modelID = config.model.Provider + "/" + config.model.ID
	}
	config.logger.Info("agent run start", "session", config.sessionID, "model", modelID, "messages", len(current.Messages))
	// Deferred args are evaluated at defer time in Go, so the duration must
	// be computed inside a closure to see the real elapsed time.
	defer func() {
		config.logger.Info("agent run end", "session", config.sessionID,
			"duration", time.Since(started).Round(time.Millisecond), "messages", len(current.Messages))
	}()
	// Check for steering messages at start (user may have typed while waiting).
	pending := config.getSteeringMessages()
	// turn 是本次运行内的请求序号，跨内外两层循环累计
	turn := 0
	// lastAssistant 是最近一条助手消息，TurnStopping 阶段要拿它做终检
	var lastAssistant *ai.Message

	for {
		hasMoreToolCalls := true

		for hasMoreToolCalls || len(pending) > 0 {
			if !firstTurn {
				if err := emit(AgentEvent{Type: EventTurnStart}); err != nil {
					return err
				}
			}
			firstTurn = false
			config.logger.Debug("agent turn start", "session", config.sessionID)

			// Inject pending messages before the next assistant response.
			if len(pending) > 0 {
				for _, m := range pending {
					if err := emit(AgentEvent{Type: EventMessageStart, Message: m}); err != nil {
						return err
					}
					if err := emit(AgentEvent{Type: EventMessageEnd, Message: m}); err != nil {
						return err
					}
					current.Messages = append(current.Messages, m)
					newMessages = append(newMessages, m)
				}
				pending = nil
			}

			// Stream the assistant response.
			message, err := streamAssistantResponse(current, config, emit, ctx, turn)
			turn++
			if err != nil {
				config.logger.Warn("agent stream aborted", "session", config.sessionID, "err", err)
				return err
			}
			newMessages = append(newMessages, message)
			lastAssistant = message

			if message.StopReason == ai.StopReasonError || message.StopReason == ai.StopReasonAborted {
				config.logger.Warn("agent stream ended", "session", config.sessionID, "reason", message.StopReason, "err", message.ErrorMessage)
				if err := emit(AgentEvent{Type: EventTurnEnd, Message: message}); err != nil {
					return err
				}
				return emit(AgentEvent{Type: EventAgentEnd, Messages: newMessages})
			}

			// Execute tool calls.
			var toolResults []*ai.Message
			hasMoreToolCalls = false
			if calls := toolCallsOf(message); len(calls) > 0 {
				executed := executeToolBatch(current, message, calls, config, emit, ctx)
				toolResults = executed.messages
				hasMoreToolCalls = !executed.terminate
				for _, r := range toolResults {
					current.Messages = append(current.Messages, r)
					newMessages = append(newMessages, r)
				}
				if executed.err != nil {
					// 工具批次失败：结束本轮并把错误上抛，不能静默当成功
					config.logger.Warn("agent tool batch failed", "session", config.sessionID, "err", executed.err)
					if err := emit(AgentEvent{Type: EventTurnEnd, Message: message, ToolResults: toolResults}); err != nil {
						return err
					}
					return executed.err
				}
			} else if config.guardrails != nil {
				// 收尾轮：全局无产出计数清零
				config.guardrails.afterAssistant(message, false)
			}

			if err := emit(AgentEvent{Type: EventTurnEnd, Message: message, ToolResults: toolResults}); err != nil {
				return err
			}

			// 轮后处理器：构造期 PrepareNextTurn 在前，AddPrepareNextTurn 注册的按序在后
			for _, h := range config.prepareNextTurns {
				update, err := h(ctx, &TurnContext{
					Message:     message,
					ToolResults: toolResults,
					Context:     current,
					NewMessages: newMessages,
				})
				if err != nil {
					return err
				}
				if update != nil {
					if update.Context != nil {
						current = update.Context
					}
					if update.Model != nil {
						config.model = update.Model
					}
					if update.ThinkingLevel != nil {
						config.thinkingLevel = *update.ThinkingLevel
					}
					if len(update.Messages) > 0 {
						pending = append(pending, update.Messages...)
					}
				}
			}

			if steered := config.getSteeringMessages(); len(steered) > 0 {
				pending = append(pending, steered...)
				config.logger.Debug("agent steering messages injected", "session", config.sessionID, "count", len(steered))
			}
		}

		// 主模型不再发起工具调用：终检阶段可否决停止，注入消息后回到采样
		if len(config.turnStopping) > 0 && lastAssistant != nil {
			decision, err := runTurnStopping(ctx, TurnStoppingContext{
				Message:     lastAssistant,
				Context:     current,
				NewMessages: newMessages,
			}, config.turnStopping)
			if err != nil {
				config.logger.Warn("agent turn stopping failed", "session", config.sessionID, "err", err)
				return err
			}
			if decision != nil && decision.Continue {
				config.logger.Debug("agent turn stopping vetoed", "session", config.sessionID, "messages", len(decision.Messages))
				pending = append(pending, decision.Messages...)
				continue
			}
		}

		// The agent would stop here; check for follow-up messages.
		followUps := config.getFollowUpMessages()
		if len(followUps) > 0 {
			config.logger.Debug("agent follow-up messages injected", "session", config.sessionID, "count", len(followUps))
			pending = followUps
			continue
		}
		break
	}

	return emit(AgentEvent{Type: EventAgentEnd, Messages: newMessages})
}

// executeToolBatch 装配一批工具调用：先过护栏预检（maxTurns / 全局无产出硬停），
// 截断保护，最后正常执行
func executeToolBatch(current *AgentContext, assistant *ai.Message, calls []ai.ContentBlock, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) toolBatch {
	if reason := config.guardrails.checkMaxTurns(); reason != "" {
		return haltToolCalls(calls, emit, reason, true)
	}
	if reason, terminate := config.guardrails.afterAssistant(assistant, true); reason != "" {
		return haltToolCalls(calls, emit, reason, terminate)
	}
	if assistant.StopReason == ai.StopReasonLength {
		// Output hit the token limit: every tool call may carry
		// truncated arguments. Fail them all instead of executing
		// potentially borked calls.
		return failTruncatedToolCalls(calls, emit)
	}
	batch := executeToolCalls(current, assistant, config, emit, ctx)
	config.guardrails.recordToolTurn()
	return batch
}

// haltToolCalls 以护栏原因终结本批工具调用：不执行，全部换成合成错误结果；
// terminate 为 true 时本轮后直接退出内层循环
func haltToolCalls(calls []ai.ContentBlock, emit func(AgentEvent) error, reason string, terminate bool) toolBatch {
	var messages []*ai.Message
	for _, call := range calls {
		// 事件发射失败（含宿主落盘）必须中止并上抛，与正常执行路径同一口径：
		// 吞掉错误会让内存历史与 JSONL 分歧，重启后这些 tool_call 变孤儿
		if err := emit(AgentEvent{Type: EventToolExecutionStart, ToolCallID: call.ToolCallID, ToolName: call.ToolName, Args: call.Arguments}); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		f := finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(reason)}},
			isError:  true,
		}
		if err := emitToolExecutionEnd(f, emit); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		tr := toolResultMessage(f)
		if err := emitMessagePair(emit, tr); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		messages = append(messages, tr)
	}
	return toolBatch{messages: messages, terminate: terminate}
}

// runTurnStopping 依次调用终检者，第一个否决即生效（bail），其余不再调用
func runTurnStopping(ctx context.Context, c TurnStoppingContext, handlers []TurnStoppingHandler) (*TurnStoppingDecision, error) {
	for _, h := range handlers {
		if h == nil {
			continue
		}
		decision, err := h(ctx, c)
		if err != nil {
			return nil, err
		}
		if decision != nil && decision.Continue {
			return decision, nil
		}
	}
	return nil, nil
}

// streamAssistantResponse streams one assistant response, emitting message
// lifecycle events and appending the message to the context.
func streamAssistantResponse(current *AgentContext, config *loopConfig, emit func(AgentEvent) error, ctx context.Context, turn int) (*ai.Message, error) {
	model := config.model
	if model == nil {
		return aiMessageError("no model selected"), nil
	}

	messages := stripOrphanedToolCalls(current.Messages)
	// 提醒只进本次请求：追加到末尾保住前缀缓存，且不写回 current.Messages
	if config.beforeRequest != nil {
		messages = append(messages, config.beforeRequest(current, turn)...)
	}
	// 护栏全局提醒同样只进本次请求（与 beforeRequest 同一红线）
	messages = append(messages, config.guardrails.takeNotices()...)

	llmCtx := &ai.Context{
		SystemPrompt: current.SystemPrompt,
		Messages:     messages,
		Tools:        toolsToLlm(current.Tools),
	}

	apiKey := ""
	if config.getAPIKey != nil {
		apiKey = config.getAPIKey(model.Provider)
	}

	stream := config.streamFn(model, llmCtx, &ai.StreamOptions{
		APIKey:    apiKey,
		Reasoning: config.thinkingLevel,
		SessionID: config.sessionID,
		Context:   ctx,
		Logger:    config.streamLogger,
	})

	var added bool
	var streamErr error
	err := stream.Range(func(ev ai.AssistantMessageEvent) error {
		switch ev.Type {
		case ai.EventStart:
			current.Messages = append(current.Messages, ev.Partial)
			added = true
			return emit(AgentEvent{Type: EventMessageStart, Message: ev.Partial})
		case ai.EventTextStart, ai.EventTextDelta, ai.EventTextEnd,
			ai.EventThinkingStart, ai.EventThinkingDelta, ai.EventThinkingEnd,
			ai.EventToolCallStart, ai.EventToolCallDelta, ai.EventToolCallEnd:
			ae := ev
			current.Messages[len(current.Messages)-1] = ev.Partial
			return emit(AgentEvent{
				Type:                  EventMessageUpdate,
				Message:               ev.Partial,
				AssistantMessageEvent: &ae,
			})
		case ai.EventDone, ai.EventError:
			return errStopStream
		}
		return nil
	})
	if err != nil && !errors.Is(err, errStopStream) {
		streamErr = err
		// 消费侧中止：关闭流解除生产者 Push 阻塞，否则生产者永久卡死
		stream.Close()
	}

	final, resultErr := stream.Result()
	if resultErr != nil {
		if streamErr != nil && errors.Is(resultErr, ai.ErrStreamClosed) {
			// 流被本方关闭：监听器错误优先于关闭哨兵
			return aiMessageError(streamErr.Error()), streamErr
		}
		return aiMessageError("stream failed: " + resultErr.Error()), nil
	}
	if streamErr != nil {
		// The consumer aborted (listener error or context); propagate.
		return final, streamErr
	}

	if added {
		current.Messages[len(current.Messages)-1] = final
	} else {
		current.Messages = append(current.Messages, final)
		if err := emit(AgentEvent{Type: EventMessageStart, Message: final}); err != nil {
			return final, err
		}
	}
	if err := emit(AgentEvent{Type: EventMessageEnd, Message: final}); err != nil {
		return final, err
	}
	return final, nil
}

var errStopStream = errors.New("stop stream iteration")

// toolBatch is the outcome of executing the tool calls of one message.
type toolBatch struct {
	messages  []*ai.Message
	terminate bool
	// err 批次内事件发射或持久化失败：运行必须中止并向上返回，不能当干净成功收尾
	err error
}

// executeToolCalls prepares and executes the tool calls of an assistant
// message, emitting tool lifecycle events and producing tool result messages
// in assistant source order.
func executeToolCalls(current *AgentContext, assistant *ai.Message, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) toolBatch {
	calls := toolCallsOf(assistant)

	// Sequential mode if configured or any tool requires it.
	sequential := config.toolExecution == ToolExecutionSequential
	for _, c := range calls {
		if tool := findTool(current.Tools, c.ToolName); tool != nil && tool.ExecutionMode == ToolExecutionSequential {
			sequential = true
		}
	}
	if sequential {
		return executeToolCallsSequential(current, assistant, calls, config, emit, ctx)
	}
	return executeToolCallsParallel(current, assistant, calls, config, emit, ctx)
}

type finalizedToolCall struct {
	toolCall ai.ContentBlock
	result   *AgentToolResult
	isError  bool
}

func executeToolCallsSequential(current *AgentContext, assistant *ai.Message, calls []ai.ContentBlock, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) toolBatch {
	var messages []*ai.Message
	var finalized []finalizedToolCall
	for _, call := range calls {
		if err := emit(AgentEvent{Type: EventToolExecutionStart, ToolCallID: call.ToolCallID, ToolName: call.ToolName, Args: call.Arguments}); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		// A steering message queued while the previous tool ran skips the
		// remaining tools (mirroring the parallel batch interrupt).
		if config.steeringAvailable != nil && config.steeringAvailable() {
			f := skippedToolResult(call, "a new user message arrived")
			if err := emitToolExecutionEnd(f, emit); err != nil {
				return toolBatch{messages: messages, terminate: true, err: err}
			}
			finalized = append(finalized, f)
			tr := toolResultMessage(f)
			if err := emitMessagePair(emit, tr); err != nil {
				return toolBatch{messages: messages, terminate: true, err: err}
			}
			messages = append(messages, tr)
			continue
		}
		f, err := runOneToolCall(current, assistant, call, config, emit, ctx)
		if err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		finalized = append(finalized, f)
		tr := toolResultMessage(f)
		if err := emitMessagePair(emit, tr); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		messages = append(messages, tr)
		if ctx.Err() != nil {
			break
		}
	}
	return toolBatch{messages: messages, terminate: shouldTerminate(finalized)}
}

// steeringPollInterval is how often the parallel batch checks the steering
// queue while tools run, so a mid-batch steering message interrupts the batch
// within one tick instead of waiting for the whole batch to drain.
const steeringPollInterval = 10 * time.Millisecond

func executeToolCallsParallel(current *AgentContext, assistant *ai.Message, calls []ai.ContentBlock, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) toolBatch {
	// safeEmit 把 listener 调用串行化并捕获首个错误：worker goroutine 与批末
	// 装配共用它，宿主监听器始终被串行回调（与顺序模式一致），首个错误后短路，
	// 批收尾时统一中止运行——并行路径不再把持久化失败吞成普通工具错误
	var emitMu sync.Mutex
	var emitErr error
	safeEmit := func(ev AgentEvent) error {
		emitMu.Lock()
		defer emitMu.Unlock()
		if emitErr != nil {
			return emitErr
		}
		emitErr = emit(ev)
		return emitErr
	}

	// Preflight sequentially (validation + beforeToolCall), then run the
	// allowed tools concurrently; report results in source order.
	type entry struct {
		call      ai.ContentBlock
		immediate bool
		finalize  func(toolCtx context.Context) (finalizedToolCall, error)
	}
	entries := make([]entry, 0, len(calls))
	for _, call := range calls {
		if err := safeEmit(AgentEvent{Type: EventToolExecutionStart, ToolCallID: call.ToolCallID, ToolName: call.ToolName, Args: call.Arguments}); err != nil {
			return toolBatch{terminate: true, err: err}
		}
		prepared, immediate, err := prepareToolCall(current, assistant, call, config, ctx)
		if err != nil {
			return toolBatch{terminate: true, err: err}
		}
		if immediate != nil {
			if err := emitToolExecutionEnd(*immediate, safeEmit); err != nil {
				return toolBatch{terminate: true, err: err}
			}
			f := *immediate
			entries = append(entries, entry{call: call, immediate: true, finalize: func(context.Context) (finalizedToolCall, error) { return f, nil }})
			continue
		}
		entries = append(entries, entry{call: call, finalize: func(toolCtx context.Context) (finalizedToolCall, error) {
			return runPreparedToolCall(current, assistant, prepared, config, safeEmit, toolCtx)
		}})
	}

	// Batch-scoped context so a steering message (or a global abort) cancels
	// every in-flight tool at its next ctx checkpoint instead of waiting for
	// the whole batch to drain. Tools that never got admitted are reported as
	// skipped; tools admitted mid-flight are reported as interrupted.
	toolCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var wg sync.WaitGroup
	results := make([]finalizedToolCall, len(entries))
	started := make([]bool, len(entries))  // admitted into finalize
	finished := make([]bool, len(entries)) // wrote a result
	var mu sync.Mutex
	interrupted := false
	stopReason := ""

	// tryStart admits tool i into execution; it fails once the batch has been
	// interrupted, returning the reason so the tool can be reported as skipped.
	tryStart := func(i int) (bool, string) {
		mu.Lock()
		defer mu.Unlock()
		if interrupted {
			return false, stopReason
		}
		started[i] = true
		return true, ""
	}
	finish := func(i int, f finalizedToolCall) {
		mu.Lock()
		results[i] = f
		finished[i] = true
		mu.Unlock()
	}
	interrupt := func(reason string) {
		mu.Lock()
		interrupted = true
		stopReason = reason
		mu.Unlock()
	}

	for i, e := range entries {
		wg.Add(1)
		go func(i int, e entry) {
			defer wg.Done()
			ok, reason := tryStart(i)
			if !ok {
				f := skippedToolResult(e.call, reason)
				// skipped 也走 safeEmit：发射失败进批收尾的统一错误路径
				_ = emitToolExecutionEnd(f, safeEmit)
				finish(i, f)
				return
			}
			f, err := e.finalize(toolCtx)
			if err != nil {
				f = finalizedToolCall{toolCall: e.call, result: &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("tool execution failed: " + err.Error())}}, isError: true}
			}
			finish(i, f)
		}(i, e)
	}

	// Wait for the batch, polling for a steering message. On steering (or a
	// global abort) cancel the batch, snapshot which tools already finished,
	// and wait for the in-flight ones to observe the cancellation.
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	ticker := time.NewTicker(steeringPollInterval)
	defer ticker.Stop()
	var doneBeforeCancel []bool
waitLoop:
	for {
		select {
		case <-done:
			break waitLoop
		case <-ctx.Done():
			interrupt("the run was aborted")
			cancel()
			mu.Lock()
			doneBeforeCancel = append([]bool{}, finished...)
			mu.Unlock()
			<-done
			break waitLoop
		case <-ticker.C:
			if config.steeringAvailable != nil && config.steeringAvailable() {
				interrupt("a new user message arrived")
				cancel()
				mu.Lock()
				doneBeforeCancel = append([]bool{}, finished...)
				mu.Unlock()
				<-done
				break waitLoop
			}
		}
	}

	// 并行批的持久化错误在批收尾时统一中止：worker 与 skipped 分支的发射
	// 失败已被 safeEmit 记录，这里不再把结果当干净成功装配进历史
	if emitErr != nil {
		return toolBatch{terminate: true, err: emitErr}
	}

	// Tools that were still running (or never admitted) when the batch was
	// interrupted are reported to the model as interrupted or skipped, so it
	// knows exactly what ran and what did not.
	if doneBeforeCancel != nil {
		config.logger.Warn("agent tool batch interrupted", "session", config.sessionID, "reason", stopReason)
		for i := range results {
			if doneBeforeCancel[i] {
				continue
			}
			if started[i] {
				results[i] = interruptedToolResult(entries[i].call, stopReason)
			} else {
				results[i] = skippedToolResult(entries[i].call, stopReason)
			}
		}
	}

	var messages []*ai.Message
	var finalized []finalizedToolCall
	// 已知取舍（P1-4）：并行批的结果在整批收尾后才逐条发射落盘——批中途崩溃
	// 会丢掉全部已完成但未发射的结果，放大孤儿窗口。逐个完成逐个发射需要
	// “源序缓冲 + 护栏主协程观测”的重排，改动面大，暂以文档声明该窗口。
	for i, f := range results {
		// 护栏在主协程按源序观测实际执行的工具，避免并发 goroutine 竞争控制器状态，
		// 也避免把被拦截/中断的调用重复计入空转
		if !entries[i].immediate && (doneBeforeCancel == nil || doneBeforeCancel[i]) {
			f = config.guardrails.observe(f)
		}
		finalized = append(finalized, f)
		tr := toolResultMessage(f)
		if err := emitMessagePair(safeEmit, tr); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		messages = append(messages, tr)
	}
	return toolBatch{messages: messages, terminate: shouldTerminate(finalized)}
}

// skippedToolResult reports a tool that never got to run because the batch
// was interrupted (a new user message arrived or the run was aborted).
func skippedToolResult(call ai.ContentBlock, reason string) finalizedToolCall {
	return finalizedToolCall{
		toolCall: call,
		result: &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(
			"Tool " + call.ToolName + " was not run because " + reason + ".")}},
		isError: true,
	}
}

// interruptedToolResult reports a tool that was running when the batch was
// interrupted; its side effects may be partial.
func interruptedToolResult(call ai.ContentBlock, reason string) finalizedToolCall {
	return finalizedToolCall{
		toolCall: call,
		result: &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(
			"Tool " + call.ToolName + " was interrupted before completing because " + reason + "; it may have had partial effects.")}},
		isError: true,
	}
}

// runOneToolCall prepares, executes, and finalizes a single tool call
// (sequential path).
func runOneToolCall(current *AgentContext, assistant *ai.Message, call ai.ContentBlock, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) (finalizedToolCall, error) {
	prepared, immediate, err := prepareToolCall(current, assistant, call, config, ctx)
	if err != nil {
		return finalizedToolCall{}, err
	}
	var f finalizedToolCall
	if immediate != nil {
		f = *immediate
	} else {
		f, err = runPreparedToolCall(current, assistant, prepared, config, emit, ctx)
		if err != nil {
			return finalizedToolCall{}, err
		}
		f = config.guardrails.observe(f)
	}
	if err := emitToolExecutionEnd(f, emit); err != nil {
		return finalizedToolCall{}, err
	}
	return f, nil
}

// runPreparedToolCall executes an already-prepared tool call and applies the
// afterToolCall hook.
func runPreparedToolCall(current *AgentContext, assistant *ai.Message, prepared *preparedToolCall, config *loopConfig, emit func(AgentEvent) error, ctx context.Context) (finalizedToolCall, error) {
	config.logger.Debug("agent tool start", "session", config.sessionID, "tool", prepared.call.ToolName, "args", shortJSON(prepared.args))
	started := time.Now()
	result, isError := executePreparedToolCall(prepared, emit, ctx, config.logger)

	if config.afterToolCall != nil {
		after, err := config.afterToolCall(AfterToolCallContext{
			AssistantMessage: assistant,
			ToolCall:         prepared.call,
			Args:             prepared.args,
			Result:           result,
			IsError:          isError,
			Context:          current,
		})
		if err != nil {
			result = &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("tool finalization failed: " + err.Error())}}
			isError = true
		} else if after != nil {
			if after.Content != nil {
				result.Content = after.Content
			}
			if after.Details != nil {
				result.Details = after.Details
			}
			if after.IsError != nil {
				isError = *after.IsError
			}
			if after.Terminate != nil {
				result.Terminate = *after.Terminate
			}
		}
	}

	f := finalizedToolCall{toolCall: prepared.call, result: result, isError: isError}
	config.logger.Info("agent tool end", "session", config.sessionID, "tool", prepared.call.ToolName, "duration", time.Since(started).Round(time.Millisecond), "error", isError)
	if err := emitToolExecutionEnd(f, emit); err != nil {
		return finalizedToolCall{}, err
	}
	return f, nil
}

func emitToolExecutionEnd(f finalizedToolCall, emit func(AgentEvent) error) error {
	return emit(AgentEvent{
		Type: EventToolExecutionEnd, ToolCallID: f.toolCall.ToolCallID, ToolName: f.toolCall.ToolName,
		Result: f.result, IsError: f.isError,
	})
}

// preparedToolCall is a tool call that passed validation and preflight.
type preparedToolCall struct {
	call ai.ContentBlock
	tool *AgentTool
	args map[string]any
}

// prepareToolCall validates the call, applies prepareArguments and the
// beforeToolCall hook. Returns (prepared, nil) for execution, or
// (nil, immediate) for immediate outcomes (blocked, invalid, missing tool).
func prepareToolCall(current *AgentContext, assistant *ai.Message, call ai.ContentBlock, config *loopConfig, ctx context.Context) (*preparedToolCall, *finalizedToolCall, error) {
	// 参数 JSON 非法：适配器解析失败时保留原始串标记，绝不带空参数执行
	if call.RawArgs != "" {
		_, parseErr := ai.ParseToolArguments(call.RawArgs)
		reason := "arguments json invalid"
		if parseErr != nil {
			reason = "arguments json invalid: " + parseErr.Error()
		}
		config.logger.Warn("agent tool skipped", "session", config.sessionID, "tool", call.ToolName, "reason", reason)
		return nil, &finalizedToolCall{
			toolCall: call,
			result: &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(
				`Tool call "` + call.ToolName + `" was not executed: ` + reason + `. Re-issue the tool call with complete valid JSON arguments.`)}},
			isError: true,
		}, nil
	}
	tool := findTool(current.Tools, call.ToolName)
	if tool == nil {
		config.logger.Warn("agent tool not found", "session", config.sessionID, "tool", call.ToolName)
		return nil, &finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("Tool " + call.ToolName + " not found")}},
			isError:  true,
		}, nil
	}

	rawArgs := call.Arguments
	if tool.PrepareArguments != nil {
		prepared, err := tool.PrepareArguments(rawArgs)
		if err != nil {
			return nil, &finalizedToolCall{
				toolCall: call,
				result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("Invalid arguments: " + err.Error())}},
				isError:  true,
			}, nil
		}
		rawArgs = prepared
	}
	args, err := ai.ValidateToolArguments(&ai.Tool{Name: tool.Name, Description: tool.Description, Parameters: tool.Parameters}, rawArgs)
	if err != nil {
		return nil, &finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("Invalid arguments: " + err.Error())}},
			isError:  true,
		}, nil
	}
	argsMap, _ := args.(map[string]any)
	if argsMap == nil {
		return nil, &finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("Invalid arguments: expected an object")}},
			isError:  true,
		}, nil
	}

	if config.beforeToolCall != nil {
		before, err := config.beforeToolCall(BeforeToolCallContext{
			AssistantMessage: assistant, ToolCall: call, Args: argsMap, Context: current,
		})
		if err != nil {
			return nil, nil, err
		}
		if before != nil && before.Block {
			reason := before.Reason
			if reason == "" {
				reason = "Tool execution was blocked"
			}
			return nil, &finalizedToolCall{
				toolCall: call,
				result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(reason)}},
				isError:  true,
			}, nil
		}
	}
	// 护栏熔断预检：达到阈值的重复调用在执行前拦截
	if reason := config.guardrails.beforeTool(call.ToolName, argsMap); reason != "" {
		config.logger.Warn("agent tool blocked by guardrails", "session", config.sessionID, "tool", call.ToolName)
		return nil, &finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(reason)}},
			isError:  true,
		}, nil
	}
	if ctx.Err() != nil {
		return nil, &finalizedToolCall{
			toolCall: call,
			result:   &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock("Operation aborted")}},
			isError:  true,
		}, nil
	}
	return &preparedToolCall{call: call, tool: tool, args: argsMap}, nil, nil
}

// executePreparedToolCall runs the tool, forwarding partial updates as
// tool_execution_update events. A tool error becomes an error result.
func executePreparedToolCall(prepared *preparedToolCall, emit func(AgentEvent) error, ctx context.Context, logger *slog.Logger) (*AgentToolResult, bool) {
	var mu sync.Mutex
	accepting := true
	updates := []func(){}

	name := prepared.call.ToolName
	started := time.Now()
	result, err := prepared.tool.Execute(prepared.call.ToolCallID, prepared.args, ctx, func(partial AgentToolResult) {
		mu.Lock()
		defer mu.Unlock()
		if !accepting {
			return
		}
		p := partial
		updates = append(updates, func() {
			_ = emit(AgentEvent{
				Type: EventToolExecutionUpdate, ToolCallID: prepared.call.ToolCallID,
				ToolName: prepared.call.ToolName, Args: prepared.call.Arguments,
				PartialResult: p,
			})
		})
	})
	mu.Lock()
	accepting = false
	pending := updates
	updates = nil
	mu.Unlock()
	for _, u := range pending {
		u()
	}
	if err != nil {
		logger.Warn("agent tool end error", "tool", name, "duration", time.Since(started).Round(time.Millisecond), "err", err)
		return &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(err.Error())}}, true
	}
	if result == nil {
		result = &AgentToolResult{}
	}
	return result, false
}

// failTruncatedToolCalls reports every tool call of a truncated message as an
// error without executing it (stopReason "length").
func failTruncatedToolCalls(calls []ai.ContentBlock, emit func(AgentEvent) error) toolBatch {
	var messages []*ai.Message
	for _, call := range calls {
		// 事件发射失败（含宿主落盘）必须中止并上抛，与正常执行路径同一口径
		if err := emit(AgentEvent{Type: EventToolExecutionStart, ToolCallID: call.ToolCallID, ToolName: call.ToolName, Args: call.Arguments}); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		f := finalizedToolCall{
			toolCall: call,
			result: &AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(
				`Tool call "` + call.ToolName + `" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.`)},
			},
			isError: true,
		}
		if err := emitToolExecutionEnd(f, emit); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		tr := toolResultMessage(f)
		if err := emitMessagePair(emit, tr); err != nil {
			return toolBatch{messages: messages, terminate: true, err: err}
		}
		messages = append(messages, tr)
	}
	return toolBatch{messages: messages}
}

// emitMessagePair emits message_start and message_end for a transcript
// message (tool results, injected user messages).
func emitMessagePair(emit func(AgentEvent) error, m *ai.Message) error {
	if err := emit(AgentEvent{Type: EventMessageStart, Message: m}); err != nil {
		return err
	}
	return emit(AgentEvent{Type: EventMessageEnd, Message: m})
}

func shouldTerminate(finalized []finalizedToolCall) bool {
	if len(finalized) == 0 {
		return false
	}
	for _, f := range finalized {
		if f.result == nil || !f.result.Terminate {
			return false
		}
	}
	return true
}

// toolResultMessage builds the toolResult message persisted to the
// transcript.
func toolResultMessage(f finalizedToolCall) *ai.Message {
	m := &ai.Message{
		Role:       ai.RoleToolResult,
		ToolCallID: f.toolCall.ToolCallID,
		ToolName:   f.toolCall.ToolName,
		IsError:    f.isError,
		Timestamp:  time.Now().UnixMilli(),
	}
	if f.result != nil {
		m.Content = f.result.Content
		m.Details = f.result.Details
		m.Usage = f.result.Usage
		if len(f.result.AddedToolNames) > 0 {
			m.AddedToolNames = f.result.AddedToolNames
		}
	}
	if m.Content == nil {
		m.Content = []ai.ContentBlock{}
	}
	return m
}

func toolCallsOf(m *ai.Message) []ai.ContentBlock {
	var calls []ai.ContentBlock
	for _, b := range m.Content {
		if b.Type == ai.ContentTypeToolCall {
			calls = append(calls, b)
		}
	}
	return calls
}

// stripOrphanedToolCalls returns a copy of messages with tool calls that have
// no matching tool result removed (and any result that references a call we
// never emitted). This happens after an abort or provider error mid-tool-call:
// the assistant message keeps a tool_call that was never executed, and
// providers reject such a sequence (e.g. OpenAI "Format Error" 400), poisoning
// every later turn. The original transcript is left untouched — the user still
// sees the aborted message, but the provider never receives the invalid tail.
func stripOrphanedToolCalls(messages []*ai.Message) []*ai.Message {
	emitted := map[string]bool{}
	for _, m := range messages {
		if m.Role == ai.RoleAssistant {
			for _, c := range m.Content {
				if c.Type == ai.ContentTypeToolCall {
					emitted[c.ToolCallID] = true
				}
			}
		}
	}
	answered := map[string]bool{}
	for _, m := range messages {
		if m.Role == ai.RoleToolResult && m.ToolCallID != "" && emitted[m.ToolCallID] {
			answered[m.ToolCallID] = true
		}
	}
	out := make([]*ai.Message, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case ai.RoleAssistant:
			if !hasToolCall(m) {
				out = append(out, m)
				continue
			}
			cp := m.Clone()
			cp.Content = make([]ai.ContentBlock, 0, len(m.Content))
			kept := false
			for _, c := range m.Content {
				if c.Type == ai.ContentTypeToolCall && !answered[c.ToolCallID] {
					continue // orphaned: the tool never produced a result
				}
				cp.Content = append(cp.Content, c)
				if c.Type == ai.ContentTypeText || c.Type == ai.ContentTypeToolCall {
					kept = true
				}
			}
			if kept {
				out = append(out, cp)
			}
			// else: the message was only an orphaned tool call → drop it
		case ai.RoleToolResult:
			if m.ToolCallID == "" || emitted[m.ToolCallID] {
				out = append(out, m)
			}
			// else: result for a call we never emitted → drop it
		default:
			out = append(out, m)
		}
	}
	return out
}

func hasToolCall(m *ai.Message) bool {
	for _, c := range m.Content {
		if c.Type == ai.ContentTypeToolCall {
			return true
		}
	}
	return false
}

func findTool(tools []*AgentTool, name string) *AgentTool {
	for _, t := range tools {
		if t.Name == name {
			return t
		}
	}
	return nil
}

func toolsToLlm(tools []*AgentTool) []*ai.Tool {
	if len(tools) == 0 {
		return nil
	}
	out := make([]*ai.Tool, 0, len(tools))
	for _, t := range tools {
		out = append(out, &ai.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
	}
	return out
}

func aiMessageError(message string) *ai.Message {
	return &ai.Message{
		Role:         ai.RoleAssistant,
		StopReason:   ai.StopReasonError,
		ErrorMessage: message,
		Content:      []ai.ContentBlock{},
		Timestamp:    time.Now().UnixMilli(),
	}
}

// shortJSON renders a tool argument map for logs, bounded so a huge command
// cannot flood the diagnostic log.
func shortJSON(v any) string {
	if v == nil {
		return ""
	}
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	if len(data) > 200 {
		return string(data[:200]) + "…"
	}
	return string(data)
}
