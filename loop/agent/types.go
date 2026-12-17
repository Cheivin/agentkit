// Package agent implements the agent runtime: the stateful Agent wrapper,
// the agent loop, and the event bus.
package agent

import (
	"context"
	"sync"

	"github.com/Cheivin/agentkit/loop/ai"
)

// QueueMode controls how many queued messages are injected at a drain point.
type QueueMode string

const (
	// QueueAll drains and injects every queued message.
	QueueAll QueueMode = "all"
	// QueueOneAtATime drains and injects only the oldest queued message.
	QueueOneAtATime QueueMode = "one-at-a-time"
)

// ToolExecutionMode controls how tool calls from one assistant message run.
type ToolExecutionMode string

const (
	// ToolExecutionSequential executes tool calls one after another.
	ToolExecutionSequential ToolExecutionMode = "sequential"
	// ToolExecutionParallel prepares tool calls sequentially, then executes
	// them concurrently; results are reported in assistant source order.
	ToolExecutionParallel ToolExecutionMode = "parallel"
)

// Thinking levels supported by models with reasoning.
const (
	ThinkingOff     = "off"
	ThinkingMinimal = "minimal"
	ThinkingLow     = "low"
	ThinkingMedium  = "medium"
	ThinkingHigh    = "high"
	ThinkingXHigh   = "xhigh"
	ThinkingMax     = "max"
)

// AgentToolResult is the result of a tool execution.
type AgentToolResult struct {
	// Content is returned to the model.
	Content []ai.ContentBlock
	// Details carries structured data for logs or UI rendering.
	Details any
	// Usage from the tool execution itself, if available.
	Usage *ai.Usage
	// AddedToolNames names tools introduced by this result.
	AddedToolNames []string
	// Terminate hints that the agent should stop after this tool batch.
	// Early termination only happens when every result in the batch sets it.
	Terminate bool
}

// AgentToolUpdateCallback streams partial execution updates. Calls made after
// the execute promise settles are ignored.
type AgentToolUpdateCallback func(partial AgentToolResult)

// AgentTool is a tool definition executed by the agent runtime.
type AgentTool struct {
	Name        string
	Label       string
	Description string

	// PromptSnippet 是追加到系统提示词的工具专属说明（协作方式、使用约束等）。
	// 为空则不出现在提示词中；由宿主组装提示词时读取。
	PromptSnippet string

	// Parameters is a JSON Schema document (draft 2020-12).
	Parameters map[string]any

	// PrepareArguments optionally normalizes raw tool-call arguments before
	// schema validation. It must return an object matching Parameters.
	PrepareArguments func(args any) (map[string]any, error)

	// Execute runs the tool. Returning an error encodes it as an error tool
	// result; the error message becomes the result content.
	//
	// ctx 义务（契约）：工具必须响应 ctx 取消——批次中断（steering / Abort）
	// 依赖工具在检查点退出；完全不读 ctx 的工具会让整批无限期等待（内核
	// 只在工具退出后才收尾，不强制杀进程）。
	Execute func(toolCallID string, params map[string]any, ctx context.Context,
		onUpdate AgentToolUpdateCallback) (*AgentToolResult, error)

	// ExecutionMode overrides the default tool execution mode for this tool.
	ExecutionMode ToolExecutionMode
}

// AgentEvent is a lifecycle event emitted by the Agent for UI and
// persistence. Event emission order: agent_start → turn_start →
// message_* → tool_execution_* → turn_end → … → agent_end.
type AgentEvent struct {
	Type string

	// agent_end
	Messages []*ai.Message
	// turn_end
	ToolResults []*ai.Message

	// message_start / message_update / message_end / turn_end
	Message *ai.Message
	// message_update carries the underlying streaming event.
	AssistantMessageEvent *ai.AssistantMessageEvent

	// tool_execution_start / tool_execution_update / tool_execution_end
	ToolCallID    string
	ToolName      string
	Args          any
	PartialResult any
	Result        *AgentToolResult
	IsError       bool
}

// Agent event types.
const (
	EventAgentStart = "agent_start"
	EventAgentEnd   = "agent_end"
	EventTurnStart  = "turn_start"
	EventTurnEnd    = "turn_end"

	EventMessageStart  = "message_start"
	EventMessageUpdate = "message_update"
	EventMessageEnd    = "message_end"

	EventToolExecutionStart  = "tool_execution_start"
	EventToolExecutionUpdate = "tool_execution_update"
	EventToolExecutionEnd    = "tool_execution_end"
)

// BeforeToolCallContext is passed to the beforeToolCall hook.
type BeforeToolCallContext struct {
	AssistantMessage *ai.Message
	ToolCall         ai.ContentBlock
	Args             map[string]any
	Context          *AgentContext
}

// BeforeToolCallResult may block a tool call.
type BeforeToolCallResult struct {
	Block  bool
	Reason string
}

// AfterToolCallContext is passed to the afterToolCall hook.
type AfterToolCallContext struct {
	AssistantMessage *ai.Message
	ToolCall         ai.ContentBlock
	Args             map[string]any
	Result           *AgentToolResult
	IsError          bool
	Context          *AgentContext
}

// AfterToolCallResult overrides parts of the executed tool result.
type AfterToolCallResult struct {
	Content   []ai.ContentBlock
	Details   any
	IsError   *bool
	Terminate *bool
}

// AgentContext is a snapshot of the transcript state passed to the loop.
type AgentContext struct {
	SystemPrompt string
	Messages     []*ai.Message
	Tools        []*AgentTool
}

// AgentState is the public state of an Agent.
type AgentState struct {
	SystemPrompt     string
	Model            *ai.Model
	ThinkingLevel    string
	Tools            []*AgentTool
	Messages         []*ai.Message
	IsStreaming      bool
	StreamingMessage *ai.Message
	PendingToolCalls map[string]bool
	ErrorMessage     string
}

// StreamFn streams a single model request. It must never return a Go error:
// failures are encoded as error events in the returned stream.
type StreamFn func(model *ai.Model, ctx *ai.Context, opts *ai.StreamOptions) *ai.EventStream

// defaultStreamFn 返回内置请求层的默认实现：
//   - 给了 Models：用该实例（可携带凭据存储/HTTP 客户端等选项）
//   - 否则：新建无凭据存储、无选项的默认实例（环境变量与请求级密钥）
func defaultStreamFn(models *ai.Models) StreamFn {
	if models != nil {
		return models.Stream
	}
	return ai.NewModels(nil).Stream
}

// TurnContext describes a completed turn for the prepareNextTurn hook.
type TurnContext struct {
	Message     *ai.Message
	ToolResults []*ai.Message
	Context     *AgentContext
	NewMessages []*ai.Message
}

// TurnUpdate replaces runtime state before the next provider request.
type TurnUpdate struct {
	Context       *AgentContext
	Model         *ai.Model
	ThinkingLevel *string
	// Messages 在本轮结束后、下一次采样前注入的消息（走标准消息事件与落盘，不占 steering 队列）
	Messages []*ai.Message
}

// TurnStoppingContext describes the state when the agent is about to stop:
// the model produced a reply with no further tool calls (or every tool result
// asked to terminate).
type TurnStoppingContext struct {
	// Message 是最后一条助手消息
	Message *ai.Message
	// Context 是当前上下文快照
	Context *AgentContext
	// NewMessages 是本次运行新增的消息
	NewMessages []*ai.Message
}

// TurnStoppingDecision 收尾决策；返回 nil 表示放行。
type TurnStoppingDecision struct {
	// Continue 为 true 表示否决停止，注入 Messages 后回到采样
	Continue bool
	// Messages 是否决时注入的消息；为空则直接重新采样
	Messages []*ai.Message
}

// TurnStoppingHandler 在主模型回复用户之前做终检，按切片顺序依次调用。
// 第一个返回 Continue 的 handler 生效（bail），其余不再调用。
// Continue 且不注入消息会直接重新采样，宿主需自带熔断以防死循环。
type TurnStoppingHandler func(ctx context.Context, c TurnStoppingContext) (*TurnStoppingDecision, error)

// AgentListener receives agent events in subscription order. Returning an
// error aborts the current run.
//
// 调用契约：内核保证串行调用——即使工具批次并行执行，事件也经串行化包装
// 回调，宿主无需自行加锁；返回错误将中止本次运行（持久化失败必须中止，
// 不能当干净成功收尾）。并行批的持久化错误在批收尾时统一上抛。
type AgentListener func(ev AgentEvent) error

// PendingQueue is the steering/follow-up message queue. It is safe for
// concurrent use: the agent loop drains it while the caller (UI input,
// web backend) enqueues steering/follow-up messages from other goroutines.
type PendingQueue struct {
	mu       sync.Mutex
	messages []*ai.Message
	mode     QueueMode
}

func newPendingQueue(mode QueueMode) *PendingQueue {
	return &PendingQueue{mode: mode}
}

func (q *PendingQueue) Enqueue(m *ai.Message) {
	q.mu.Lock()
	q.messages = append(q.messages, m)
	q.mu.Unlock()
}

func (q *PendingQueue) HasItems() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.messages) > 0
}

// Drain returns the messages to inject at this drain point.
func (q *PendingQueue) Drain() []*ai.Message {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.messages) == 0 {
		return nil
	}
	if q.mode == QueueAll {
		out := q.messages
		q.messages = nil
		return out
	}
	out := q.messages[:1]
	q.messages = q.messages[1:]
	return out
}

func (q *PendingQueue) Clear() {
	q.mu.Lock()
	q.messages = nil
	q.mu.Unlock()
}

func (q *PendingQueue) SetMode(mode QueueMode) {
	q.mu.Lock()
	q.mode = mode
	q.mu.Unlock()
}
