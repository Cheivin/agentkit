package permissions

import "github.com/Cheivin/agentkit/loop/agent"

// BeforeToolCall 把 Decider 适配成 agent 的 beforeToolCall hook：拒绝时返回
// Block，原因以 "Permission denied: …" 呈现给模型。宿主可直接：
//
//	agent.NewAgent(agent.AgentOptions{BeforeToolCall: decider.BeforeToolCall, ...})
func (d *Decider) BeforeToolCall(ctx agent.BeforeToolCallContext) (*agent.BeforeToolCallResult, error) {
	// cwd 走快照：与 SetCwd 互斥，避免并发切换会话时的数据竞争
	allowed, reason := d.Check(CheckContext{ToolName: ctx.ToolCall.ToolName, Args: ctx.Args, Cwd: d.cwdSnapshot()})
	if allowed {
		return nil, nil
	}
	if reason == "" {
		reason = "denied by permission policy"
	}
	return &agent.BeforeToolCallResult{Block: true, Reason: "Permission denied: " + reason}, nil
}
