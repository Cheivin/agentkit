package agent

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"

	"github.com/Cheivin/agentkit/logging"
	"github.com/Cheivin/agentkit/loop/ai"
)

// AgentOptions 配置 Agent
type AgentOptions struct {
	// 初始状态
	SystemPrompt  string
	Model         *ai.Model
	ThinkingLevel string
	Tools         []*AgentTool
	Messages      []*ai.Message

	// Models 是内置模型请求层的实例（可选）：设置后可自定义凭据存储、
	// HTTP 客户端、User-Agent、停滞预算与日志；nil 时使用 ai.DefaultStream
	// （环境变量/请求级密钥）。它是"内置请求调用"的配置入口，不是必填项。
	Models *ai.Models

	// StreamFn 完全接管请求（如自建网关）。设置后 Models 被忽略。
	StreamFn StreamFn

	// 钩子函数
	BeforeToolCall  func(ctx BeforeToolCallContext) (*BeforeToolCallResult, error)
	AfterToolCall   func(ctx AfterToolCallContext) (*AfterToolCallResult, error)
	PrepareNextTurn func(ctx context.Context, c *TurnContext) (*TurnUpdate, error)

	// TurnStopping 在主模型不再发起工具调用、即将回复用户时依次调用：终检
	// 可以否决停止（Continue=true）并注入消息回到采样。nil = 不介入。
	TurnStopping []TurnStoppingHandler

	// Guardrails 防死循环护栏；nil = 不启用。启用后默认只 warn 不阻断，
	// 阈值见包内常量；幂等/变更工具集合经 ClassifyTool 与下游共享。
	Guardrails *GuardrailsOptions

	// BeforeRequest 在每次采样请求前调用，turn 为本次运行内的请求序号（从 0 起）。
	// 返回的消息只进本次请求的上下文，不写回对话记录、不 emit、不持久化。
	// 追加在末尾不破坏前缀缓存，宿主用它注入 system-reminder 类提醒。
	BeforeRequest func(ctx *AgentContext, turn int) []*ai.Message

	SteeringMode QueueMode // 转向队列模式
	FollowUpMode QueueMode // 跟进队列模式

	SessionID string // 会话 ID，转发给缓存感知后端

	// Logger 是注入的日志出口（nil = 丢弃日志）。库不持有全局日志状态。
	Logger *slog.Logger

	ToolExecution ToolExecutionMode // 工具执行模式：parallel/sequential

	GetAPIKey func(provider string) string // 动态获取 API 密钥
}

// activeRun 追踪进行中的 prompt 运行
type activeRun struct {
	cancel context.CancelFunc
	done   chan struct{}
}

// Agent 有状态的 agent 循环包装器
type Agent struct {
	mu sync.Mutex

	state AgentState

	listeners        []*listenerEntry
	steeringQ        *PendingQueue
	followUpQ        *PendingQueue
	streamFn         StreamFn
	opts             AgentOptions
	prepareNextTurns []*prepareEntry
	turnStopping     []*stoppingEntry
	guardrailSigs    []*signalEntry
	activeRun        *activeRun
}

// NewAgent 创建 Agent
func NewAgent(options AgentOptions) *Agent {
	if options.StreamFn == nil {
		options.StreamFn = defaultStreamFn(options.Models)
	}
	if options.SteeringMode == "" {
		options.SteeringMode = QueueOneAtATime
	}
	if options.FollowUpMode == "" {
		options.FollowUpMode = QueueOneAtATime
	}
	if options.ToolExecution == "" {
		options.ToolExecution = ToolExecutionParallel
	}
	var prepareHooks []*prepareEntry
	if options.PrepareNextTurn != nil {
		prepareHooks = append(prepareHooks, &prepareEntry{fn: options.PrepareNextTurn})
	}
	var sigHooks []*signalEntry
	if options.Guardrails != nil && options.Guardrails.OnSignal != nil {
		sigHooks = append(sigHooks, &signalEntry{fn: options.Guardrails.OnSignal})
	}
	a := &Agent{
		state: AgentState{
			SystemPrompt:     options.SystemPrompt,
			Model:            options.Model,
			ThinkingLevel:    options.ThinkingLevel,
			Tools:            append([]*AgentTool{}, options.Tools...),
			Messages:         append([]*ai.Message{}, options.Messages...),
			PendingToolCalls: map[string]bool{},
		},
		steeringQ:        newPendingQueue(options.SteeringMode),
		followUpQ:        newPendingQueue(options.FollowUpMode),
		streamFn:         options.StreamFn,
		opts:             options,
		prepareNextTurns: prepareHooks,
		turnStopping:     stoppingEntries(options.TurnStopping),
		guardrailSigs:    sigHooks,
	}
	return a
}

// stoppingEntries 构造期收尾终检者转成条目切片
func stoppingEntries(handlers []TurnStoppingHandler) []*stoppingEntry {
	out := make([]*stoppingEntry, 0, len(handlers))
	for _, h := range handlers {
		if h != nil {
			out = append(out, &stoppingEntry{fn: h})
		}
	}
	return out
}

// State 返回 agent 状态的副本。切片容器是拷贝，但元素是**活引用**：
// Messages / Tools 的元素与 StreamingMessage、Model 与内核共享，宿主直改
// 元素内部字段（如 Content、Details）会绕过消息锁污染运行状态。读取消息
// 内容走 Text() / Blocks() / Clone()；跨 goroutine 消费需自行快照。
func (a *Agent) State() AgentState {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.state
	s.Tools = append([]*AgentTool{}, a.state.Tools...)
	s.Messages = append([]*ai.Message{}, a.state.Messages...)
	s.PendingToolCalls = cloneBoolMap(a.state.PendingToolCalls)
	return s
}

func cloneBoolMap(m map[string]bool) map[string]bool {
	out := make(map[string]bool, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

// SetModel 替换后续轮次使用的模型
func (a *Agent) SetModel(model *ai.Model) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Model = model
}

// SetSystemPrompt 替换系统提示词
func (a *Agent) SetSystemPrompt(prompt string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.SystemPrompt = prompt
}

// SetThinkingLevel 设置推理级别
func (a *Agent) SetThinkingLevel(level string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.ThinkingLevel = level
}

// SetTools 替换可用工具
func (a *Agent) SetTools(tools []*AgentTool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Tools = append([]*AgentTool{}, tools...)
}

// SetMessages 替换对话记录（用于压缩重建上下文）
func (a *Agent) SetMessages(messages []*ai.Message) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = append([]*ai.Message{}, messages...)
}

// AddTurnStopping 追加一个收尾终检处理器（与构造期 TurnStopping 顺序共存），
// 返回幂等的移除函数（nil handler 返回空操作）
func (a *Agent) AddTurnStopping(h TurnStoppingHandler) func() {
	if h == nil {
		return func() {}
	}
	e := &stoppingEntry{fn: h}
	a.mu.Lock()
	a.turnStopping = append(a.turnStopping, e)
	a.mu.Unlock()
	return removeEntryFn(a, e, func() []*stoppingEntry { return a.turnStopping },
		func(s []*stoppingEntry) { a.turnStopping = s })
}

// AddPrepareNextTurn 追加一个轮后处理器（按注册顺序在构造期 PrepareNextTurn 之后
// 运行），返回幂等的移除函数（nil handler 返回空操作）
func (a *Agent) AddPrepareNextTurn(h func(ctx context.Context, c *TurnContext) (*TurnUpdate, error)) func() {
	if h == nil {
		return func() {}
	}
	e := &prepareEntry{fn: h}
	a.mu.Lock()
	a.prepareNextTurns = append(a.prepareNextTurns, e)
	a.mu.Unlock()
	return removeEntryFn(a, e, func() []*prepareEntry { return a.prepareNextTurns },
		func(s []*prepareEntry) { a.prepareNextTurns = s })
}

// AddGuardrailSignal 追加一个护栏信号订阅者（与 Guardrails.OnSignal 共存），
// 返回幂等的移除函数（nil fn 返回空操作）
func (a *Agent) AddGuardrailSignal(fn func(Signal)) func() {
	if fn == nil {
		return func() {}
	}
	e := &signalEntry{fn: fn}
	a.mu.Lock()
	a.guardrailSigs = append(a.guardrailSigs, e)
	a.mu.Unlock()
	return removeEntryFn(a, e, func() []*signalEntry { return a.guardrailSigs },
		func(s []*signalEntry) { a.guardrailSigs = s })
}

// removeEntryFn 生成按条目指针身份移除的幂等闭包（与 Subscribe 的取消同一模式）；
// getter/setter 在锁内执行
func removeEntryFn[T any](a *Agent, e *T, get func() []*T, set func([]*T)) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			s := get()
			for i, x := range s {
				if x == e {
					set(append(s[:i], s[i+1:]...))
					return
				}
			}
		})
	}
}

// GuardrailsEnabled 报告本实例是否已启用护栏
func (a *Agent) GuardrailsEnabled() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.opts.Guardrails != nil
}

// GuardrailsIdempotentTools 返回护栏生效的幂等（只读）工具集合（未启用返回 nil）
func (a *Agent) GuardrailsIdempotentTools() map[string]bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.opts.Guardrails == nil {
		return nil
	}
	if a.opts.Guardrails.IdempotentTools != nil {
		return cloneBoolMap(a.opts.Guardrails.IdempotentTools)
	}
	return cloneBoolMap(DefaultIdempotentTools)
}

// ResetQueues 清空所有队列消息
func (a *Agent) ResetQueues() {
	a.steeringQ.Clear()
	a.followUpQ.Clear()
}

// listenerEntry 订阅监听器与稳定标识的配对
type listenerEntry struct {
	fn AgentListener
}

type (
	// prepareEntry 轮后处理器条目，按指针身份移除
	prepareEntry struct {
		fn func(ctx context.Context, c *TurnContext) (*TurnUpdate, error)
	}
	// stoppingEntry 收尾终检者条目，按指针身份移除
	stoppingEntry struct {
		fn TurnStoppingHandler
	}
	// signalEntry 护栏信号订阅者条目，按指针身份移除
	signalEntry struct {
		fn func(Signal)
	}
)

// Subscribe 注册事件监听器，返回取消订阅函数
func (a *Agent) Subscribe(listener AgentListener) func() {
	a.mu.Lock()
	defer a.mu.Unlock()
	entry := &listenerEntry{fn: listener}
	a.listeners = append(a.listeners, entry)
	var once sync.Once
	return func() {
		once.Do(func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			for i, e := range a.listeners {
				if e == entry {
					a.listeners = append(a.listeners[:i], a.listeners[i+1:]...)
					return
				}
			}
		})
	}
}

// Steer 排队消息在当前助手轮次后注入
func (a *Agent) Steer(m *ai.Message) {
	a.steeringQ.Enqueue(m)
}

// FollowUp 排队消息在 agent 即将停止时运行
func (a *Agent) FollowUp(m *ai.Message) {
	a.followUpQ.Enqueue(m)
}

// HasQueuedMessages 报告是否有队列消息
func (a *Agent) HasQueuedMessages() bool {
	return a.steeringQ.HasItems() || a.followUpQ.HasItems()
}

// Abort cancels the current run, if any.
func (a *Agent) Abort() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.activeRun != nil {
		a.activeRun.cancel()
	}
}

// WaitForIdle 阻塞直到当前运行完成
func (a *Agent) WaitForIdle() {
	a.mu.Lock()
	run := a.activeRun
	a.mu.Unlock()
	if run != nil {
		<-run.done
	}
}

// Reset 清空对话状态和队列消息
func (a *Agent) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = nil
	a.state.IsStreaming = false
	a.state.StreamingMessage = nil
	a.state.PendingToolCalls = map[string]bool{}
	a.state.ErrorMessage = ""
	a.steeringQ.Clear()
	a.followUpQ.Clear()
}

// Prompt 从文本或消息启动新的 prompt
func (a *Agent) Prompt(input any) error {
	return a.PromptContext(context.Background(), input)
}

// PromptContext 同 Prompt，父 ctx 取消传播到本次运行（子 agent 跟随父中止）
func (a *Agent) PromptContext(ctx context.Context, input any) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if a.isRunning() {
		return errors.New("agent is already processing a prompt; use Steer or FollowUp to queue messages")
	}
	var messages []*ai.Message
	switch v := input.(type) {
	case string:
		messages = []*ai.Message{ai.NewUserTextMessage(v)}
	case *ai.Message:
		messages = []*ai.Message{v}
	case []*ai.Message:
		messages = v
	default:
		return errors.New("invalid prompt input")
	}
	return a.runWithLifecycleParent(ctx, func(ctx context.Context, emit func(AgentEvent) error) error {
		return runLoop(messages, a.snapshot(), a.loopConfig(), emit, ctx)
	})
}

// Continue 从当前对话继续，最后一条消息必须是用户或工具结果
func (a *Agent) Continue() error {
	if a.isRunning() {
		return errors.New("agent is already processing")
	}
	a.mu.Lock()
	msgs := a.state.Messages
	a.mu.Unlock()
	if len(msgs) == 0 {
		return errors.New("no messages to continue from")
	}
	last := msgs[len(msgs)-1]
	if last.Role == ai.RoleAssistant {
		// Drain steering or follow-up queues first.
		if steered := a.steeringQ.Drain(); len(steered) > 0 {
			return a.runWithLifecycle(func(ctx context.Context, emit func(AgentEvent) error) error {
				return runLoop(steered, a.snapshot(), a.loopConfig(), emit, ctx)
			})
		}
		if followUps := a.followUpQ.Drain(); len(followUps) > 0 {
			return a.runWithLifecycle(func(ctx context.Context, emit func(AgentEvent) error) error {
				return runLoop(followUps, a.snapshot(), a.loopConfig(), emit, ctx)
			})
		}
		return errors.New("cannot continue from message role: assistant")
	}
	return a.runWithLifecycle(func(ctx context.Context, emit func(AgentEvent) error) error {
		return runLoopContinue(a.snapshot(), a.loopConfig(), emit, ctx)
	})
}

func (a *Agent) isRunning() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.activeRun != nil
}

// snapshot 复制当前状态用于运行
func (a *Agent) snapshot() *AgentContext {
	a.mu.Lock()
	defer a.mu.Unlock()
	return &AgentContext{
		SystemPrompt: a.state.SystemPrompt,
		Messages:     append([]*ai.Message{}, a.state.Messages...),
		Tools:        append([]*AgentTool{}, a.state.Tools...),
	}
}

// loopConfig 构建每次运行的循环配置。模型与思考级别取当前状态而非构造
// 参数，保证 SetModel / SetThinkingLevel 的切换对下一次提问生效。
func (a *Agent) loopConfig() *loopConfig {
	a.mu.Lock()
	model := a.state.Model
	thinkingLevel := a.state.ThinkingLevel
	prepareHooks := make([]func(ctx context.Context, c *TurnContext) (*TurnUpdate, error), 0, len(a.prepareNextTurns))
	for _, e := range a.prepareNextTurns {
		prepareHooks = append(prepareHooks, e.fn)
	}
	stoppingHooks := make([]TurnStoppingHandler, 0, len(a.turnStopping))
	for _, e := range a.turnStopping {
		stoppingHooks = append(stoppingHooks, e.fn)
	}
	sigHooks := make([]func(Signal), 0, len(a.guardrailSigs))
	for _, e := range a.guardrailSigs {
		sigHooks = append(sigHooks, e.fn)
	}
	guardOpts := a.opts.Guardrails
	a.mu.Unlock()

	var resolvedGuard *GuardrailsOptions
	if guardOpts != nil {
		cp := *guardOpts
		if len(sigHooks) > 0 {
			cp.OnSignal = func(sig Signal) {
				for _, fn := range sigHooks {
					fn(sig)
				}
			}
		} else {
			cp.OnSignal = nil
		}
		resolvedGuard = &cp
	}

	return &loopConfig{
		model:               model,
		thinkingLevel:       thinkingLevel,
		sessionID:           a.opts.SessionID,
		streamFn:            a.streamFn,
		toolExecution:       a.opts.ToolExecution,
		beforeToolCall:      a.opts.BeforeToolCall,
		afterToolCall:       a.opts.AfterToolCall,
		prepareNextTurns:    prepareHooks,
		turnStopping:        stoppingHooks,
		guardrails:          newGuardrailController(resolvedGuard, logging.OrDiscard(a.opts.Logger)),
		beforeRequest:       a.opts.BeforeRequest,
		getAPIKey:           a.opts.GetAPIKey,
		logger:              logging.OrDiscard(a.opts.Logger),
		streamLogger:        a.opts.Logger,
		getSteeringMessages: func() []*ai.Message { return a.steeringQ.Drain() },
		getFollowUpMessages: func() []*ai.Message { return a.followUpQ.Drain() },
		steeringAvailable:   func() bool { return a.steeringQ.HasItems() },
	}
}

// runWithLifecycle 执行运行：设置中止上下文、发射事件、记录失败/中止
func (a *Agent) runWithLifecycle(executor func(ctx context.Context, emit func(AgentEvent) error) error) error {
	return a.runWithLifecycleParent(context.Background(), executor)
}

// runWithLifecycleParent 同 runWithLifecycle，父 ctx 取消传播到运行 ctx
func (a *Agent) runWithLifecycleParent(parent context.Context, executor func(ctx context.Context, emit func(AgentEvent) error) error) error {
	a.mu.Lock()
	if a.activeRun != nil {
		a.mu.Unlock()
		return errors.New("agent is already processing")
	}
	ctx, cancel := context.WithCancel(parent)
	run := &activeRun{cancel: cancel, done: make(chan struct{})}
	a.activeRun = run
	a.state.IsStreaming = true
	a.state.StreamingMessage = nil
	a.state.ErrorMessage = ""
	listeners := make([]AgentListener, 0, len(a.listeners))
	for _, e := range a.listeners {
		listeners = append(listeners, e.fn)
	}
	a.mu.Unlock()

	emit := func(ev AgentEvent) error {
		// Reduce internal state, then await listeners in subscription order.
		if err := a.applyEvent(ev); err != nil {
			return err
		}
		for _, l := range listeners {
			if err := l(ev); err != nil {
				return err
			}
		}
		return nil
	}

	var runErr error
	func() {
		defer close(run.done)
		defer func() {
			if r := recover(); r != nil {
				runErr = errors.New("agent run panic: " + toString(r))
			}
		}()
		runErr = executor(ctx, emit)
	}()

	a.mu.Lock()
	a.state.IsStreaming = false
	a.state.StreamingMessage = nil
	a.state.PendingToolCalls = map[string]bool{}
	a.activeRun = nil
	a.mu.Unlock()
	return runErr
}

// applyEvent 根据循环事件更新内部状态
func (a *Agent) applyEvent(ev AgentEvent) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	switch ev.Type {
	case EventMessageStart, EventMessageUpdate:
		a.state.StreamingMessage = ev.Message
	case EventMessageEnd:
		a.state.StreamingMessage = nil
		a.state.Messages = append(a.state.Messages, ev.Message)
	case EventToolExecutionStart:
		a.state.PendingToolCalls[ev.ToolCallID] = true
	case EventToolExecutionEnd:
		delete(a.state.PendingToolCalls, ev.ToolCallID)
	case EventTurnEnd:
		if ev.Message != nil && ev.Message.Role == ai.RoleAssistant && ev.Message.ErrorMessage != "" {
			a.state.ErrorMessage = ev.Message.ErrorMessage
		}
	case EventAgentEnd:
		a.state.StreamingMessage = nil
	}
	return nil
}

// toString 渲染 recover 的 panic 值
func toString(v any) string {
	if err, ok := v.(error); ok {
		return err.Error()
	}
	return fmt.Sprint(v)
}
