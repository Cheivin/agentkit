package subagent

import (
	"context"
	"testing"

	"github.com/Cheivin/agentkit/loop/ai"
)

// TestForkContextClonesMessages（P1-10 回归）：fork 上下文必须逐条 Clone——
// 子 agent 改动消息不得穿透回父会话。撤掉 parentContext 的 Clone，本测试必失败。
func TestForkContextClonesMessages(t *testing.T) {
	parent := []*ai.Message{ai.NewUserTextMessage("parent")}
	l := NewLocal(Options{ForkContext: func() []*ai.Message { return parent }})

	out := l.parentContext(context.Background(), Request{}, ContextFork)
	if len(out) != 2 { // 父转录 + 任务边界标注
		t.Fatalf("fork context = %d messages, want 2", len(out))
	}
	out[0].Content[0].Text = "mutated by child"

	if parent[0].Text() != "parent" {
		t.Fatalf("child mutation leaked into the parent transcript: %q", parent[0].Text())
	}
}
