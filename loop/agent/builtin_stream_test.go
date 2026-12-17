package agent

import (
	"bytes"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/Cheivin/agentkit/loop/ai"
)

// logBuffer 是并发安全的日志缓冲：内置请求层在独立的 stream goroutine 里写日志。
type logBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *logBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *logBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// TestBuiltinRequestLayer: 不注入 StreamFn 时，loop 默认走内置请求层
// （OpenAI Chat Completions 适配器 + 真 HTTP 请求），密钥经 GetAPIKey 注入。
func TestBuiltinRequestLayer(t *testing.T) {
	var gotAuth, gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		buf := make([]byte, 1024)
		n, _ := r.Body.Read(buf)
		gotBody = string(buf[:n])
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"builtin-ok\"}}]}\n\n")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	logs := &logBuffer{}
	model := &ai.Model{ID: "m", API: ai.APIOpenAICompletions, Provider: "p", BaseURL: srv.URL}
	a := NewAgent(AgentOptions{
		Model:     model,
		Logger:    slog.New(slog.NewTextHandler(logs, nil)),
		GetAPIKey: func(provider string) string { return "sk-builtin" },
	})
	if err := a.Prompt("hi"); err != nil {
		t.Fatal(err)
	}
	a.WaitForIdle()

	msgs := a.State().Messages
	last := msgs[len(msgs)-1]
	if last.Role != ai.RoleAssistant || !strings.Contains(last.Text(), "builtin-ok") {
		t.Fatalf("builtin stream reply = %+v", last)
	}
	if gotAuth != "Bearer sk-builtin" {
		t.Fatalf("authorization = %q", gotAuth)
	}
	if !strings.Contains(gotBody, `"messages"`) {
		t.Fatalf("request body = %q", gotBody)
	}
	// 默认流模式（未注入 StreamFn/Models）也必须把 Agent 注入的 Logger 透传到请求层。
	if !strings.Contains(logs.String(), "ai request") {
		t.Fatalf("builtin stream dropped logger output: %q", logs.String())
	}
}

// TestBuiltinStreamLoggerFromModels: Agent 未注入 Logger 时，请求层必须回退到
// Models 自带的 logger，而不是用一个丢弃日志的包装值把它覆盖掉。
func TestBuiltinStreamLoggerFromModels(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"models-logger-ok\"}}]}\n\n")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	logs := &logBuffer{}
	models := ai.NewModels(nil, ai.Options{Logger: slog.New(slog.NewTextHandler(logs, nil))})
	model := &ai.Model{ID: "m", API: ai.APIOpenAICompletions, Provider: "p", BaseURL: srv.URL}
	a := NewAgent(AgentOptions{
		Model:  model,
		Models: models,
	})
	if err := a.Prompt("hi"); err != nil {
		t.Fatal(err)
	}
	a.WaitForIdle()

	msgs := a.State().Messages
	last := msgs[len(msgs)-1]
	if last.Role != ai.RoleAssistant || !strings.Contains(last.Text(), "models-logger-ok") {
		t.Fatalf("models stream reply = %+v", last)
	}
	if !strings.Contains(logs.String(), "ai request") {
		t.Fatalf("request layer ignored Models logger: %q", logs.String())
	}
}
