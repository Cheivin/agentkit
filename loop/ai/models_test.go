package ai

import (
	"strings"
	"testing"
)

type memStore struct {
	keys map[string]string
}

func (s *memStore) GetAPIKey(provider string) (string, bool) {
	k, ok := s.keys[provider]
	return k, ok
}

func TestModelsStreamDispatch(t *testing.T) {
	srv := newResponsesServer(t, nil)
	defer srv.Close()

	m := NewModels(&memStore{keys: map[string]string{"openai": "stored-key"}})
	m.AddModel(&Model{ID: "gpt-5.2", API: APIOpenAIResponses, Provider: "openai", BaseURL: srv.URL})

	model, ok := m.GetModel("openai", "gpt-5.2")
	if !ok {
		t.Fatal("model not found")
	}
	stream := m.Stream(model, &Context{Messages: []*Message{NewUserTextMessage("hi")}}, nil)
	_, msg, err := collectStream(stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if msg.StopReason == "" {
		t.Errorf("expected a normal stream, got %+v", msg)
	}
}

func TestModelsMissingAPIKey(t *testing.T) {
	// No key anywhere: the stream must encode the guidance as an error event.
	m := NewModels(nil)
	m.AddModel(&Model{ID: "gpt-5.2", API: APIOpenAIResponses, Provider: "openai", BaseURL: "http://api.example.com/v1"})
	model, _ := m.GetModel("openai", "gpt-5.2")
	stream := m.Stream(model, &Context{Messages: []*Message{NewUserTextMessage("hi")}}, nil)
	_, msg, err := collectStream(stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if msg.StopReason != StopReasonError {
		t.Errorf("stop reason = %q, want error", msg.StopReason)
	}
	if !strings.Contains(msg.ErrorMessage, "OPENAI_API_KEY") {
		t.Errorf("guidance missing env var name: %q", msg.ErrorMessage)
	}
}

func TestModelsUnknownAPI(t *testing.T) {
	m := NewModels(nil)
	m.AddModel(&Model{ID: "x", API: "unknown-api", Provider: "local", BaseURL: "http://localhost:1"})
	model, _ := m.GetModel("local", "x")
	stream := m.Stream(model, &Context{Messages: []*Message{NewUserTextMessage("hi")}}, &StreamOptions{APIKey: "k"})
	_, msg, err := collectStream(stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if msg.StopReason != StopReasonError || !strings.Contains(msg.ErrorMessage, "unknown-api") {
		t.Errorf("error not encoded: %+v", msg)
	}
}

// TestRegisterAPIStreamPerInstance 注册表是实例级的：同名 API 在两个实例上各注册
// 一次互不干扰，覆盖内置适配器也不 panic
func TestRegisterAPIStreamPerInstance(t *testing.T) {
	calls := map[string]int{}
	fake := func(tag string) APIStreamFunc {
		return func(*Model, *Context, *StreamOptions) *EventStream {
			calls[tag]++
			s := NewEventStream(1)
			msg := NewAssistantMessage("fake", "fake", "m")
			msg.StopReason = StopReasonStop
			s.Push(DoneEvent(msg))
			s.End(msg)
			return s
		}
	}

	first := NewModels(nil)
	second := NewModels(nil)
	first.RegisterAPIStream("fake-api", fake("first"))
	second.RegisterAPIStream("fake-api", fake("second"))
	// 覆盖内置适配器：旧的进程级注册表在这里会 panic
	first.RegisterAPIStream(APIOpenAIResponses, fake("override"))

	for _, c := range []struct {
		m    *Models
		api  string
		want string
	}{
		{first, "fake-api", "first"},
		{second, "fake-api", "second"},
		{first, APIOpenAIResponses, "override"},
	} {
		c.m.AddModel(&Model{ID: "x", API: c.api, Provider: "p", BaseURL: "http://localhost:1"})
		model, _ := c.m.GetModel("p", "x")
		if _, _, err := collectStream(c.m.Stream(model, &Context{}, &StreamOptions{APIKey: "k"})); err != nil {
			t.Fatalf("%s stream: %v", c.api, err)
		}
		if calls[c.want] != 1 {
			t.Fatalf("%s called %d times, want 1 (calls=%v)", c.want, calls[c.want], calls)
		}
	}
	// 另一个实例的内置适配器没被覆盖
	if _, ok := second.apiStream(APIOpenAIResponses); !ok {
		t.Fatalf("second instance lost its built-in adapter")
	}
	if calls["second"] != 1 || calls["override"] != 1 {
		t.Fatalf("calls = %v", calls)
	}
}

func TestModelsLocalNoKeyRequired(t *testing.T) {
	srv := newResponsesServer(t, nil)
	defer srv.Close()

	m := NewModels(nil)
	m.AddProvider(&Provider{ID: "local", Name: "Local", BaseURL: srv.URL, RequiresKey: false})
	m.AddModel(&Model{ID: "llama", API: APIOpenAIResponses, Provider: "local", BaseURL: srv.URL})
	model, _ := m.GetModel("local", "llama")
	stream := m.Stream(model, &Context{Messages: []*Message{NewUserTextMessage("hi")}}, nil)
	_, msg, err := collectStream(stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if msg.StopReason != StopReasonToolUse && msg.StopReason != StopReasonStop {
		t.Errorf("expected a normal stream for keyless local provider, got %+v", msg)
	}
}

func TestResolveAPIKeyPriority(t *testing.T) {
	model := &Model{Provider: "openai"}
	store := &memStore{keys: map[string]string{"openai": "stored"}}

	// Explicit option wins.
	if got := ResolveAPIKey(model, &StreamOptions{APIKey: "explicit"}, store); got != "explicit" {
		t.Errorf("explicit = %q", got)
	}
	// Stored credential wins over env.
	t.Setenv("OPENAI_API_KEY", "env-key")
	if got := ResolveAPIKey(model, &StreamOptions{}, store); got != "stored" {
		t.Errorf("stored = %q", got)
	}
	// Env fallback.
	if got := ResolveAPIKey(model, &StreamOptions{}, nil); got != "env-key" {
		t.Errorf("env = %q", got)
	}
	// Unknown provider falls back to the conventional env var name.
	other := &Model{Provider: "my-custom-provider"}
	t.Setenv("MY_CUSTOM_PROVIDER_API_KEY", "custom")
	if got := ResolveAPIKey(other, &StreamOptions{}, nil); got != "custom" {
		t.Errorf("convention env = %q", got)
	}
}

func TestModelsAvailableFilter(t *testing.T) {
	m := NewModels(&memStore{keys: map[string]string{"openai": "stored-key"}})

	// openai/gpt-5.2 has a stored key -> available.
	m.AddModel(&Model{ID: "gpt-5.2", API: APIOpenAIResponses, Provider: "openai", BaseURL: "https://api.openai.com/v1"})
	// anthropic has no key anywhere and is remote -> unavailable, even though
	// its provider does not set RequiresKey.
	m.AddModel(&Model{ID: "claude-opus-4-1", API: APIAnthropicMessages, Provider: "anthropic", BaseURL: "https://api.anthropic.com/v1"})
	// Local endpoint needs no key -> available.
	m.AddModel(&Model{ID: "llama", API: APIOpenAIResponses, Provider: "local", BaseURL: "http://127.0.0.1:8080/v1"})
	// deepseek keyed only via env -> available.
	t.Setenv("DEEPSEEK_API_KEY", "env-key")
	m.AddModel(&Model{ID: "deepseek-chat", API: APIOpenAICompletions, Provider: "deepseek", BaseURL: "https://api.deepseek.com/v1"})
	// Custom remote provider with no key and no registered provider -> unavailable.
	m.AddModel(&Model{ID: "custom", API: APIOpenAICompletions, Provider: "acme", BaseURL: "https://api.acme.example/v1"})

	got := map[string]bool{}
	for _, model := range m.AvailableModels() {
		got[model.Provider+"/"+model.ID] = true
	}
	for _, want := range []string{
		"openai/gpt-5.2",
		"local/llama",
		"deepseek/deepseek-chat",
	} {
		if !got[want] {
			t.Errorf("expected %q in available models", want)
		}
	}
	for _, banned := range []string{
		"anthropic/claude-opus-4-1",
		"acme/custom",
	} {
		if got[banned] {
			t.Errorf("%q should not be selectable without a key", banned)
		}
	}
}

// TestAllModelsSorted：AllModels 按 provider/id 排序，目录遍历与回退首选确定。
func TestAllModelsSorted(t *testing.T) {
	m := NewModels(nil)
	m.AddModel(&Model{ID: "b", Provider: "zeta"})
	m.AddModel(&Model{ID: "c", Provider: "alpha"})
	m.AddModel(&Model{ID: "a", Provider: "zeta"})
	got := m.AllModels()
	want := []string{"alpha/c", "zeta/a", "zeta/b"}
	for i, spec := range want {
		if got[i].Provider+"/"+got[i].ID != spec {
			t.Fatalf("models[%d] = %s/%s, want %s", i, got[i].Provider, got[i].ID, spec)
		}
	}
}

func TestApplySessionAffinityHeadersOpenaiSendsSuperset(t *testing.T) {
	// MianBa 网关口径：按各自命名识别会话 id 的缓存网关可能只认
	// x-session-id / x-opencode-session，openai 档一次发全五个
	m := &Model{SessionAffinity: "openai"}
	headers := map[string]string{}
	applySessionAffinityHeaders(headers, m, &StreamOptions{SessionID: "sess-9"})
	for _, k := range []string{"session_id", "x-client-request-id", "x-session-affinity", "x-session-id", "x-opencode-session"} {
		if headers[k] != "sess-9" {
			t.Fatalf("openai affinity must send %s, got %q", k, headers[k])
		}
	}

	// 未启用 / 无会话 id 时不发
	h0 := map[string]string{}
	applySessionAffinityHeaders(h0, &Model{}, &StreamOptions{SessionID: "x"})
	if len(h0) != 0 {
		t.Fatalf("empty affinity must send nothing")
	}
	h2 := map[string]string{}
	applySessionAffinityHeaders(h2, m, &StreamOptions{})
	if len(h2) != 0 {
		t.Fatalf("missing session id must send nothing")
	}
}
