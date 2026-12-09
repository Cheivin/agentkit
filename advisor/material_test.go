package advisor

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// advisorModel 返回测试用顾问模型
func advisorModel(window int, input []string) *ai.Model {
	return &ai.Model{ID: "advisor", Provider: "test", ContextWindow: window, Input: input}
}

// userMsg 返回带标记的用户消息
func userMsg(marker string, pad int) *ai.Message {
	return ai.NewUserTextMessage(strings.Repeat("x", pad) + " " + marker)
}

func TestDefaultMaterialKeepsFirstAndRecent(t *testing.T) {
	msgs := []*ai.Message{userMsg("MARKER_first", 8000)}
	for i := 1; i <= 5; i++ {
		msgs = append(msgs, userMsg("MARKER_mid"+string(rune('0'+i)), 8000))
	}
	msgs = append(msgs, userMsg("MARKER_last", 8000))

	// 窗口 5000 - 预留 1000 = 预算 4000：极端超预算退化为"首条锚定 + 尾部 1 条"
	material := DefaultMaterial(advisorModel(5000, nil), 1000)
	out, notes := material(context.Background(), &agent.AgentContext{
		SystemPrompt: "main system prompt",
		Messages:     msgs,
	})
	if len(out) != 3 {
		t.Fatalf("expected 3 material messages (sys + first + last), got %d", len(out))
	}
	joined := materialText(out)
	if !strings.Contains(joined, "MARKER_first") || !strings.Contains(joined, "MARKER_last") {
		t.Fatalf("first and last message must be kept")
	}
	if strings.Contains(joined, "MARKER_mid") {
		t.Fatalf("middle messages must be omitted under budget")
	}
	if !strings.Contains(out[0].Text(), "<main_system_prompt>") {
		t.Fatalf("main system prompt must be its own leading message")
	}
	if !hasNote(notes, "5 earlier messages") {
		t.Fatalf("omission must be annotated, got notes %v", notes)
	}
}

// materialText 拼接材料全部消息文本（断言辅助）
func materialText(msgs []*ai.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		b.WriteString(m.Text())
		b.WriteString("\n")
	}
	return b.String()
}

func TestDefaultMaterialNoTrimWithoutWindow(t *testing.T) {
	msgs := []*ai.Message{userMsg("MARKER_first", 8000), userMsg("MARKER_mid", 8000), userMsg("MARKER_last", 8000)}
	material := DefaultMaterial(advisorModel(0, nil), 1000)
	out, notes := material(context.Background(), &agent.AgentContext{Messages: msgs})
	// 无窗口预算：逐条全保留（一条材料消息对应一条转录消息）
	if len(out) != 3 {
		t.Fatalf("unknown window must keep every segment as its own message, got %d", len(out))
	}
	if !strings.Contains(out[1].Text(), "MARKER_mid") {
		t.Fatalf("unknown window must not trim")
	}
	if hasNote(notes, "earlier messages") {
		t.Fatalf("no omission note expected, got %v", notes)
	}
}

func TestDefaultMaterialTruncatesToolResults(t *testing.T) {
	long := strings.Repeat("y", maxToolResultChars*3)
	msgs := []*ai.Message{{
		Role:       ai.RoleToolResult,
		ToolCallID: "call-1",
		ToolName:   "read",
		Content:    []ai.ContentBlock{ai.TextBlock(long)},
	}}
	material := DefaultMaterial(advisorModel(0, nil), 0)
	out, _ := material(context.Background(), &agent.AgentContext{Messages: msgs})
	text := out[0].Text()
	if !strings.Contains(text, "TOOL RESULT: ") {
		t.Fatalf("tool result must be rendered")
	}
	if strings.Count(text, "y") > maxToolResultChars {
		t.Fatalf("tool result must be truncated, got %d chars", strings.Count(text, "y"))
	}
	if !strings.Contains(text, "(truncated)") {
		t.Fatalf("truncation must be marked")
	}
}

func TestDefaultMaterialOmitsReasoning(t *testing.T) {
	msgs := []*ai.Message{{
		Role: ai.RoleAssistant,
		Content: []ai.ContentBlock{
			ai.ThinkingBlock("SECRET_REASONING"),
			ai.TextBlock("visible answer"),
			ai.ToolCallBlock("call-1", "read", map[string]any{"path": "a.go"}),
		},
	}}
	material := DefaultMaterial(advisorModel(0, nil), 0)
	out, notes := material(context.Background(), &agent.AgentContext{Messages: msgs})
	text := out[0].Text()
	if strings.Contains(text, "SECRET_REASONING") {
		t.Fatalf("reasoning must not be sent")
	}
	if !strings.Contains(text, "visible answer") || !strings.Contains(text, `TOOL CALL: read {"path":"a.go"}`) {
		t.Fatalf("assistant text and tool call must be rendered, got %q", text)
	}
	if !hasNote(notes, "private reasoning") {
		t.Fatalf("reasoning omission must be annotated, got %v", notes)
	}
}

func TestDefaultMaterialImagesFollowModelSupport(t *testing.T) {
	msgs := []*ai.Message{{
		Role:    ai.RoleUser,
		Content: []ai.ContentBlock{ai.TextBlock("look"), ai.ImageBlock([]byte{1, 2, 3}, "image/png")},
	}}

	withImages, _ := DefaultMaterial(advisorModel(0, []string{"text", "image"}), 0)(
		context.Background(), &agent.AgentContext{Messages: msgs})
	if len(withImages[0].Content) != 2 || withImages[0].Content[1].Type != ai.ContentTypeImage {
		t.Fatalf("image must be attached when the advisor model supports images")
	}

	without, _ := DefaultMaterial(advisorModel(0, []string{"text"}), 0)(
		context.Background(), &agent.AgentContext{Messages: msgs})
	if len(without[0].Content) != 1 {
		t.Fatalf("image must be dropped when unsupported, got %d blocks", len(without[0].Content))
	}
}

func TestDefaultMaterialTruncatesSystemPrompt(t *testing.T) {
	ac := &agent.AgentContext{
		SystemPrompt: strings.Repeat("s", 40000),
		Messages:     []*ai.Message{userMsg("MARKER_first", 100)},
	}
	material := DefaultMaterial(advisorModel(20000, nil), 1000)
	out, notes := material(context.Background(), ac)
	if !hasNote(notes, "main system prompt was truncated") {
		t.Fatalf("system prompt truncation must be annotated, got %v", notes)
	}
	if ai.EstimateTextTokens(out[0].Text()) > 20000-1000 {
		t.Fatalf("material must fit the budget")
	}
}

func TestSelectSegmentsKeepsLastUnconditionally(t *testing.T) {
	segs := []segment{
		{text: "first", tokens: 3000},
		{text: "mid", tokens: 3000},
		{text: "last", tokens: 3000},
	}
	kept, omitted, _ := selectSegments(segs, 100)
	if len(kept) != 2 || kept[0].text != "first" || kept[1].text != "last" {
		t.Fatalf("first and last must survive, got %+v", kept)
	}
	if omitted != 1 {
		t.Fatalf("expected 1 omitted, got %d", omitted)
	}
}

func TestDefaultMaterialAnnotatesOversizedFirstSegment(t *testing.T) {
	// 首段 8000 token、预算 2000：首段保留不截断，但必须有标注让顾问知道超预算
	msgs := []*ai.Message{userMsg("MARKER_first", 8000*4), userMsg("MARKER_last", 100)}
	material := DefaultMaterial(advisorModel(5000, nil), 3000)
	out, notes := material(context.Background(), &agent.AgentContext{Messages: msgs})
	if len(out) != 2 {
		t.Fatalf("expected 2 material messages (first + last), got %d", len(out))
	}
	if !strings.Contains(out[0].Text(), "MARKER_first") {
		t.Fatalf("first message must be kept whole")
	}
	if !hasNote(notes, "exceeds the advisor window budget") {
		t.Fatalf("oversized first segment must be annotated, got %v", notes)
	}
}

// hasNote 报告 notes 里是否有包含 substr 的标注
func hasNote(notes []string, substr string) bool {
	for _, n := range notes {
		if strings.Contains(n, substr) {
			return true
		}
	}
	return false
}

func TestDefaultMaterialPrefixStability(t *testing.T) {
	// 缓存收益的核心验收：转录增长后，材料的前缀消息必须逐字节一致——
	// 供应商按消息序列做前缀缓存，前缀越长命中率越高。
	material := DefaultMaterial(advisorModel(200000, nil), 1000)
	base := []*ai.Message{userMsg("MARKER_first", 400)}
	for i := 1; i <= 4; i++ {
		base = append(base, userMsg(fmt.Sprintf("MARKER_mid%d", i), 400))
	}
	short := base
	long := append(append([]*ai.Message{}, base...), userMsg("MARKER_tail1", 400), userMsg("MARKER_tail2", 400))

	shortOut, _ := material(context.Background(), &agent.AgentContext{
		SystemPrompt: "stable system prompt", Messages: short,
	})
	longOut, _ := material(context.Background(), &agent.AgentContext{
		SystemPrompt: "stable system prompt", Messages: long,
	})
	if len(shortOut) < 2 || len(longOut) < len(shortOut) {
		t.Fatalf("material must grow message-wise: short=%d long=%d", len(shortOut), len(longOut))
	}
	for i, m := range shortOut {
		if longOut[i].Text() != m.Text() {
			t.Fatalf("material message %d must be byte-identical across transcript growth:\nshort: %q\nlong:  %q", i, m.Text(), longOut[i].Text())
		}
	}
	// 增长的部分只出现在尾部
	if !strings.Contains(longOut[len(longOut)-1].Text(), "MARKER_tail2") {
		t.Fatalf("new transcript messages must be appended at the tail")
	}
}
