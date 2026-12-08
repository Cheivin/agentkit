package tools

import "github.com/Cheivin/agentkit/loop/agent"

// AllTools returns the default coding tools: read, bash, edit, write — plus
// code when ops carries a CodeCaller (the code tool is unusable without one).
func AllTools(ops *Operations) []*agent.AgentTool {
	list := []*agent.AgentTool{
		ReadTool(ops),
		BashTool(ops),
		EditTool(ops),
		WriteTool(ops),
	}
	if ops != nil && ops.CodeCaller != nil {
		list = append(list, CodeTool(ops))
	}
	return list
}

// ReadOnlyTools returns read/grep/find/ls for restricted modes.
func ReadOnlyTools(ops *Operations) []*agent.AgentTool {
	return []*agent.AgentTool{
		ReadTool(ops),
		GrepTool(ops),
		FindTool(ops),
		LSTool(ops),
	}
}
