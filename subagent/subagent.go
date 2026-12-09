// Package subagent 委托契约：把一个任务交给另一个 agent 执行，只回结论不回
// 过程。契约与实现分离——进程内实现（Local）只是其中一种，mesh 的 remote_agent
// 可以实现同一契约而不必搬进 agentkit。下游不 import 即零成本。
package subagent

import (
	"context"

	"github.com/Cheivin/agentkit/loop/ai"
)

// ContextMode 委托请求的上下文三模式（沿用 mesh 已验证的语义，不发明新名字）
type ContextMode string

const (
	// ContextFresh 不带父上下文，子 agent 全新转录
	ContextFresh ContextMode = "fresh"
	// ContextSummary 带一份父会话摘要
	ContextSummary ContextMode = "summary"
	// ContextFork 带父会话最近转录
	ContextFork ContextMode = "fork"
)

const (
	// DelegateToolName 委托工具名；进程内实现构建子 agent 时必须排除它防递归
	DelegateToolName = "subagent"
	// AskToolName 提问工具名：Request.Ask 非 nil 时挂给子 agent
	AskToolName = "ask_supervisor"
	// DefaultMaxDepth 嵌套委托深度默认硬上限
	DefaultMaxDepth = 3
)

type (
	// Delegate 把一个任务委托给另一个 agent 执行。
	Delegate interface {
		// Run 同步执行并返回结果；ctx 取消必须传播到被委托方。
		Run(ctx context.Context, req Request) (*Result, error)
	}

	// Request 一次委托请求
	Request struct {
		Task    string      // 任务描述
		Context ContextMode // 上下文模式：fresh（默认）| summary | fork
		Model   *ai.Model   // 可选模型提示；空用实现默认
		Tools   []string    // 工具子集（名字）；空 = 继承实现默认
		Depth   int         // 当前嵌套深度，由委托方维护；达到实现上限即拒绝
		// Ask 可选提问通道：非 nil 时子 agent 可经 ask_supervisor 工具阻塞提问；
		// nil = 子任务自行决定，不提供提问
		Ask func(question string) (string, error)
	}

	// Result 一次委托结果
	Result struct {
		Output    string    // 最终结论（最后一条助手消息文本）
		SessionID string    // 被委托方会话 id（本地实现为空）
		Usage     *ai.Usage // 本次委托的累计用量（多轮累加）
		Truncated bool      // 输出触顶（token 闸 / 输出长度 / 被中止）
	}
)
