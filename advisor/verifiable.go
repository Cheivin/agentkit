package advisor

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
	"github.com/Cheivin/agentkit/subagent"
)

// ③ 可查证形态：顾问从"一次无工具请求"变成一个只读 subagent 的 ReAct 循环
// （多轮、读文件、grep 找漏改的调用点，最后输出 ≤300 词短评）。公共部分
// （派生子 agent、只读策略、步数 + token 双闸、usage 汇总）全部复用
// subagent.Local，本包只留 prompt 与材料；双闸生效必须自测——公开实测数据
// 全部基于无工具顾问，不能直接套用。

const (
	// DefaultMaxSteps ③ 形态步数闸：单次评审最多几个工具轮次
	DefaultMaxSteps = 8
	// DefaultVerifiableMaxTokens ③ 形态 token 闸：单次评审累计用量上限
	DefaultVerifiableMaxTokens = 60000
)

// VerifiableOptions ③ 形态的顾问侧配置
type VerifiableOptions struct {
	// Tools 只读工具工厂（宿主派生：只给 read/grep/find/ls，绝不给
	// write/edit/bash/code；工厂产出还会被 subagent 排除递归工具）。必填
	Tools func() []*agent.AgentTool
	// MaxSteps 步数闸；<= 0 取 DefaultMaxSteps
	MaxSteps int
	// MaxTotalTokens token 闸；<= 0 取 DefaultVerifiableMaxTokens
	MaxTotalTokens int
}

// verifiableConsult 以只读 ReAct 循环跑一次顾问评审：材料渲染成文本作为任务
// 描述交给 subagent，子 agent 带只读工具自查工作区后输出短评。
func (a *Advisor) verifiableConsult(ctx context.Context, sysPrompt string, msgs []*ai.Message, notes []string, v VerifiableOptions) (*Review, error) {
	if v.Tools == nil {
		return nil, errors.New("advisor: verifiable form requires a read-only tool factory")
	}
	// 默认验收/运行中 prompt 在 ③ 下自动升级为硬化版；显式覆盖保持原样
	if sysPrompt == PromptOnDemand {
		sysPrompt = PromptVerifiable
	} else if sysPrompt == PromptInFlight {
		sysPrompt = PromptInFlightVerifiable
	}
	maxSteps := v.MaxSteps
	if maxSteps <= 0 {
		maxSteps = DefaultMaxSteps
	}
	maxTokens := v.MaxTotalTokens
	if maxTokens <= 0 {
		maxTokens = DefaultVerifiableMaxTokens
	}
	l := subagent.NewLocal(subagent.Options{
		SystemPrompt:   sysPrompt,
		Model:          a.opts.Model,
		Models:         a.opts.Models,
		StreamFn:       a.opts.StreamFn,
		APIKey:         a.opts.APIKey,
		BuildTools:     func(int) []*agent.AgentTool { return v.Tools() },
		MaxTurns:       maxSteps,
		MaxTotalTokens: maxTokens,
		Timeout:        a.opts.Timeout,
		// 新消息打断：等待期间用户输入即中止自查
		Interrupt: a.isInterrupted,
		Logger:    a.opts.Logger,
	})
	started := time.Now()
	res, err := l.Run(ctx, subagent.Request{Task: materialAsTask(msgs, notes)})
	if err != nil {
		return nil, err
	}
	out := strings.TrimSpace(res.Output)
	if out == "" {
		return nil, errors.New("advisor returned no content")
	}
	return &Review{
		Text:      out,
		Model:     modelID(a.opts.Model),
		Timestamp: started.UnixMilli(),
		Duration:  time.Since(started),
		Usage:     res.Usage,
		Truncated: res.Truncated,
	}, nil
}

// materialAsTask 把渲染后的材料消息拼成子 agent 的任务描述；送审说明与省略
// 标注跟在材料之后
func materialAsTask(msgs []*ai.Message, notes []string) string {
	var b strings.Builder
	for _, m := range msgs {
		if m == nil {
			continue
		}
		b.WriteString(m.Text())
		b.WriteString("\n\n")
	}
	if len(notes) > 0 {
		b.WriteString("<material_notes>\n")
		for _, n := range notes {
			b.WriteString("- " + n + "\n")
		}
		b.WriteString("</material_notes>\n\n")
	}
	b.WriteString("Review the material above. You may open files with your read-only tools to verify claims; reply exactly as your instructions require.")
	return b.String()
}
