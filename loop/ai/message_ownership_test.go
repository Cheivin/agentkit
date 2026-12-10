package ai

import (
	"testing"
)

// TestEstimateMessageTokensConcurrentWithWriter（P0-4 回归）：估算必须与
// 适配器的锁内写入互斥——流式期间并发压缩估算不再是 data race。
// 撤掉 EstimateMessageTokens 的 m.mu.RLock，-race 下必报。
func TestEstimateMessageTokensConcurrentWithWriter(t *testing.T) {
	m := NewAssistantMessage("openai-completions", "demo", "test")
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 4000; i++ {
			m.mu.Lock()
			m.Content = append(m.Content, ContentBlock{Type: ContentTypeText, Text: "hello world "})
			m.Details = map[string]any{"n": i}
			m.mu.Unlock()
		}
	}()
	for i := 0; i < 4000; i++ {
		_ = EstimateMessageTokens(m)
	}
	<-done
	if len(m.Content) != 4000 {
		t.Fatalf("writer iterations lost: %d", len(m.Content))
	}
}

// TestCloneDeepCopiesContainers（P1-2 回归）：Clone 的容器必须真正脱离原
// 消息——改克隆的 Arguments / Data / Details 不得污染原消息。
// 撤掉 Clone 的深拷循环，本测试必失败。
func TestCloneDeepCopiesContainers(t *testing.T) {
	m := &Message{
		Role:    RoleAssistant,
		Details: map[string]any{"nested": map[string]any{"k": "v"}, "list": []any{"a", nil}},
		Content: []ContentBlock{
			{Type: ContentTypeToolCall, ToolCallID: "c1", ToolName: "t",
				Arguments: map[string]any{"path": "a"}, Data: []byte("img")},
		},
	}
	c := m.Clone()
	c.Content[0].Arguments["path"] = "b"
	c.Content[0].Data[0] = 'X'
	c.Details.(map[string]any)["nested"].(map[string]any)["k"] = "changed"

	if got := m.Content[0].Arguments["path"]; got != "a" {
		t.Fatalf("clone mutation leaked into Arguments: %v", got)
	}
	if m.Content[0].Data[0] != 'i' {
		t.Fatalf("clone mutation leaked into Data: %q", string(m.Content[0].Data))
	}
	nested := m.Details.(map[string]any)["nested"].(map[string]any)["k"]
	if nested != "v" {
		t.Fatalf("clone mutation leaked into Details: %v", nested)
	}
	// 值类型保持：JSON 往返式深拷会把 int 变 float64，此处不得发生
	if _, ok := m.Details.(map[string]any)["list"].([]any); !ok {
		t.Fatalf("Details slice type must be preserved")
	}
}
