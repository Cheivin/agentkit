// 只用循环内核：一个 Agent、一个工具、一个 StreamFn，不碰文件系统。
package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"

	"github.com/Cheivin/agentkit/examples/internal/fake"
	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

func main() {
	echo := &agent.AgentTool{
		Name:        "echo",
		Description: "echo text back",
		Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{"text": map[string]any{"type": "string"}},
		},
		Execute: func(id string, params map[string]any, ctx context.Context, onUpdate agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprint(params["text"]))}}, nil
		},
	}

	// 最小单元：ai（模型请求/流类型）+ agent（循环/工具调度）。
	// 日志与网关都由宿主注入：StreamFn 就是"自己的网关"，这里用离线假流；
	// logger 用 stdlib slog（换成自己的实现即可）。
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelWarn}))
	a := agent.NewAgent(agent.AgentOptions{
		Model:    &ai.Model{ID: "fake", API: ai.APIOpenAICompletions, Provider: "demo"},
		StreamFn: fake.Stream("loop-only: hello from the kernel"),
		Tools:    []*agent.AgentTool{echo},
		Logger:   logger,
	})
	unsub := a.Subscribe(func(ev agent.AgentEvent) error {
		if ev.Type == agent.EventToolExecutionStart {
			fmt.Println("tool call:", ev.ToolName)
		}
		return nil
	})
	defer unsub()

	if err := a.Prompt("hi"); err != nil {
		panic(err)
	}
	a.WaitForIdle()
	fmt.Println("reply:", fake.LastAssistantText(a.State().Messages))
}
