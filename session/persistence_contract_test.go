package session

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/Cheivin/agentkit/loop/ai"
)

// TestAppendMessageStoresClone（P1-3 回归）：入库即 Clone——落盘后宿主改动
// 原消息不得影响会话内的消息。撤掉 AppendMessage 的 Clone，本测试必失败。
func TestAppendMessageStoresClone(t *testing.T) {
	mgr := NewSessionManager(t.TempDir())
	s, err := mgr.CreateSession("/tmp/proj")
	if err != nil {
		t.Fatal(err)
	}
	msg := ai.NewUserTextMessage("hello")
	if err := s.AppendMessage(msg); err != nil {
		t.Fatal(err)
	}
	// 落盘后宿主继续改原消息
	msg.Content[0].Text = "mutated"

	loaded, err := mgr.LoadSession(s.FilePath)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded.Entries) != 1 || loaded.Entries[0].Message == nil {
		t.Fatalf("loaded entries = %d", len(loaded.Entries))
	}
	if got := loaded.Entries[0].Message.Text(); got != "hello" {
		t.Fatalf("session must own its message copy, got %q", got)
	}
}

// TestBranchPersistsAcrossReload（P1-7 回归）：分支选择落盘为 branch entry，
// 重载后 leaf 仍在分支点，上下文不含被放弃的后续消息。撤掉 Branch 的落盘
// 或重载回放，本测试必失败。
func TestBranchPersistsAcrossReload(t *testing.T) {
	mgr := NewSessionManager(t.TempDir())
	s, err := mgr.CreateSession("/tmp/proj")
	if err != nil {
		t.Fatal(err)
	}
	m1 := ai.NewUserTextMessage("m1")
	m2 := ai.NewUserTextMessage("m2")
	m3 := ai.NewUserTextMessage("m3")
	for _, m := range []*ai.Message{m1, m2, m3} {
		if err := s.AppendMessage(m); err != nil {
			t.Fatal(err)
		}
	}
	first := s.Entries[0].ID
	s.Branch(first) // 回退到第一条
	if err := s.AppendMessage(ai.NewUserTextMessage("m4")); err != nil {
		t.Fatal(err)
	}

	loaded, err := mgr.LoadSession(s.FilePath)
	if err != nil {
		t.Fatal(err)
	}
	msgs := 0
	for _, e := range loaded.ContextEntries() {
		if e.Type == EntryMessage {
			msgs++
		}
	}
	if msgs != 2 {
		t.Fatalf("context after reloaded branch = %d messages, want 2 (m1 + m4)", msgs)
	}
	if got := loaded.ContextEntries()[0].Message.Text(); got != "m1" {
		t.Fatalf("context head = %q, want m1", got)
	}
	if got := loaded.ContextEntries()[1].Message.Text(); got != "m4" {
		t.Fatalf("context tail = %q, want m4", got)
	}
}

// TestAppendEntryRollsBackIndexOnWriteFailure（P2-7 回归）：写盘失败必须
// 回滚 idIndex，不留指向未持久化条目的幻影。撤掉 delete 回滚，本测试必失败。
func TestAppendEntryRollsBackIndexOnWriteFailure(t *testing.T) {
	dir := t.TempDir()
	// 用普通文件占位，让会话目录创建必然失败
	blocker := filepath.Join(dir, "blocker")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := &Session{
		FilePath: filepath.Join(blocker, "nested", "s.jsonl"),
		Header:   SessionHeader{Type: "session", ID: "t1"},
	}
	if err := s.AppendMessage(ai.NewUserTextMessage("hi")); err == nil {
		t.Fatal("append must fail when the session dir cannot be created")
	}
	if len(s.Entries) != 0 {
		t.Fatalf("Entries must stay empty on failure, got %d", len(s.Entries))
	}
	s.mu.Lock()
	n := len(s.idIndex)
	s.mu.Unlock()
	if n != 0 {
		t.Fatalf("idIndex must roll back on write failure, got %d phantom entries", n)
	}
}
