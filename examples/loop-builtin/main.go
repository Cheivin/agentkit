// 循环 + 内置请求层：不注入 StreamFn，loop 直接走 ai（真 HTTP，本地 mock 服务）。
package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

func main() {
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"builtin: hello from ai\"}}]}\n\n")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	// 内置请求层实例：凭据存储、HTTP 客户端、UA、日志等选项都从这里注入。
	registry := ai.NewModels(nil, ai.Options{UserAgent: "loop-builtin-example"})
	registry.AddProvider(&ai.Provider{ID: "mock", Name: "Mock", BaseURL: srv.URL, RequiresKey: true})
	model := &ai.Model{ID: "mock-model", API: ai.APIOpenAICompletions, Provider: "mock", BaseURL: srv.URL}
	registry.AddModel(model)

	a := agent.NewAgent(agent.AgentOptions{
		Model:     model,
		Models:    registry,
		GetAPIKey: func(string) string { return "sk-builtin" },
	})
	if err := a.Prompt("hi"); err != nil {
		panic(err)
	}
	a.WaitForIdle()

	fmt.Println("request authorized:", gotAuth == "Bearer sk-builtin")
	fmt.Println("reply:", lastText(a.State().Messages))
}

// lastText 取最后一条助手消息的文本。
func lastText(msgs []*ai.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			return strings.TrimSpace(msgs[i].Text())
		}
	}
	return ""
}
