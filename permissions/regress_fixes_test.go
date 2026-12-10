package permissions

import (
	"sync"
	"testing"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// TestDecideToolPathRulesUseResolvedTarget（P0-1 回归）：路径级工具规则必须
// 按解析后的真实目标路径判定——原始相对串或 ".." 穿越不能躲开 deny 规则。
// 撤掉 decideTool 调用前的 resolvePath，本测试必失败。
func TestDecideToolPathRulesUseResolvedTarget(t *testing.T) {
	d := NewDecider(policyFrom(t, `{"tools": {"write:/tmp/proj/secret/*": "deny"}}`), "/tmp/proj", nil)

	cases := []struct {
		name string
		path string
		want Decision
	}{
		{"relative into denied dir", "secret/a.txt", Deny},
		{"traversal into denied dir", "./x/../secret/a.txt", Deny},
		{"direct absolute hit", "/tmp/proj/secret/a.txt", Deny},
		{"outside denied dir falls through", "/tmp/proj/ok.txt", Allow},
	}
	for _, tc := range cases {
		dec, _ := d.Decide(CheckContext{ToolName: "write", Args: map[string]any{"path": tc.path}})
		if dec != tc.want {
			t.Errorf("%s: path %q decision = %v, want %v", tc.name, tc.path, dec, tc.want)
		}
	}
}

// TestBeforeToolCallCwdRace（P0-6 回归）：BeforeToolCall 钩子读 cwd 必须与
// SetCwd 互斥。撤掉 cwdSnapshot() 改回裸读 d.cwd，-race 下必报。
func TestBeforeToolCallCwdRace(t *testing.T) {
	d := NewDecider(policyFrom(t, `{"special": {"externalDirectory": "deny"}}`), "/tmp/proj", nil)
	done := make(chan struct{})
	var wg sync.WaitGroup

	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(done)
		for i := 0; i < 2000; i++ {
			d.SetCwd("/tmp/proj")
			d.SetCwd("/tmp/other")
		}
	}()

	call := agent.BeforeToolCallContext{
		ToolCall: ai.ContentBlock{Type: ai.ContentTypeToolCall, ToolCallID: "c1", ToolName: "write"},
		Args:     map[string]any{"path": "/tmp/proj/a.txt"},
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-done:
					return
				default:
				}
				if _, err := d.BeforeToolCall(call); err != nil {
					t.Errorf("BeforeToolCall: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

// TestNormalizeCommandNewlineBecomesSeparator（P2-1 回归）：换行折叠成
// 命令分段符，`echo hi\nrm -rf /` 不再伪装成只读 echo 的参数。
// 撤掉 normalizeCommand 的换行改写，TestDecideBashNewlineSmuggling 必失败。
func TestNormalizeCommandNewlineBecomesSeparator(t *testing.T) {
	if got, want := normalizeCommand("echo hi\nrm -rf /"), "echo hi ; rm -rf /"; got != want {
		t.Fatalf("normalizeCommand newline = %q, want %q", got, want)
	}
}

// TestDecideBashNewlineSmuggling（P2-1 回归）：换行拼接的破坏性命令必须 Deny。
func TestDecideBashNewlineSmuggling(t *testing.T) {
	d := NewDecider(&Policy{}, "/tmp/proj", nil)
	dec, _ := d.Decide(CheckContext{ToolName: "bash", Args: map[string]any{"command": "echo hi\nrm -rf /"}})
	if dec != Deny {
		t.Fatalf("newline-joined destructive command = %v, want Deny", dec)
	}
}

// TestClassifyRiskEscalation（P2-1 回归）：读类动词携带重定向升级为
// projectLocal，携带 -exec / -ok 升级为 system；纯读维持只读。
func TestClassifyRiskEscalation(t *testing.T) {
	cases := []struct {
		cmd  string
		want RiskLevel
	}{
		{"cat /etc/hosts", RiskReadOnly},
		{"cat /etc/hosts > /tmp/out", RiskProjectLocal},
		{"grep -r TODO . >> notes.txt", RiskProjectLocal},
		{"find . -name x -exec rm {} \\;", RiskSystem},
		{"find . -type f -ok rm {} \\;", RiskSystem},
	}
	for _, tc := range cases {
		if got := classifyRisk(tc.cmd); got != tc.want {
			t.Errorf("classifyRisk(%q) = %v, want %v", tc.cmd, got, tc.want)
		}
	}
}

// TestAllowAlwaysCacheKeyIncludesSubject（P2-2 回归）：allow-always 缓存键
// 必须含具体目标——对路径 A 的放行不能静默放行同因的路径 B。
// 撤掉 allowAlwaysKey 改回按 reason 缓存，本测试必失败。
func TestAllowAlwaysCacheKeyIncludesSubject(t *testing.T) {
	handler := &fakeAsk{responses: []AskResponse{
		{AllowAlways: true}, // /tmp/other/a.txt
		{AllowOnce: true},   // /tmp/other/b.txt 仍需询问
	}}
	d := NewDecider(policyFrom(t, `{"special": {"externalDirectory": "ask"}}`), "/tmp/proj", handler)

	if ok, _ := d.Check(CheckContext{ToolName: "write", Args: map[string]any{"path": "/tmp/other/a.txt"}}); !ok {
		t.Fatal("first ask should be allowed (allow always)")
	}
	if ok, _ := d.Check(CheckContext{ToolName: "write", Args: map[string]any{"path": "/tmp/other/b.txt"}}); !ok {
		t.Fatal("different target with the same reason must be asked again, not cached")
	}
	if len(handler.responses) != 0 {
		t.Fatalf("second target should have consumed a prompt, %d left", len(handler.responses))
	}
	// 同一目标第三次调用命中缓存，不再询问
	if ok, _ := d.Check(CheckContext{ToolName: "write", Args: map[string]any{"path": "/tmp/other/a.txt"}}); !ok {
		t.Fatal("same target should hit the allow-always cache")
	}
	if len(handler.responses) != 0 {
		t.Fatal("cached target must not prompt again")
	}
}
