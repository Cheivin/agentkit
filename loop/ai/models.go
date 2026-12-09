package ai

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"sort"
	"sync"
	"time"
)

// Options 配置模型网关实例的传输行为；零值使用包默认（库无进程级全局状态）。
type Options struct {
	// UserAgent 覆盖默认 User-Agent（空 = 库默认，形如 "agentkit (goos/goarch)"）。
	UserAgent string

	// Client 覆盖流式 HTTP 客户端（nil = 按停滞预算新建）。
	Client *http.Client

	// StreamIdleTimeout 覆盖停滞预算（nil = 默认 2min；指向 0 = 禁用看门狗）。
	StreamIdleTimeout *time.Duration

	// AuthHint 追加到"缺少 API key"错误后的宿主指引（如设置入口与凭据文件位置）。
	AuthHint string

	// Logger 是注入的日志出口（nil = 丢弃日志）。
	Logger *slog.Logger
}

// StreamOptions are the per-request options forwarded to API adapters,

type StreamOptions struct {
	// APIKey overrides any stored or ambient credential for this request.
	APIKey string

	// Headers are merged over the model's headers for this request.
	Headers map[string]string

	// MaxTokens caps the output token budget. Zero lets the adapter derive a
	// sensible default from the model's context window.
	MaxTokens int

	// Reasoning is the thinking level: "" or "off" disables it, otherwise
	// one of "minimal"|"low"|"medium"|"high"|"xhigh"|"max".
	Reasoning string

	// SessionID is forwarded to cache-aware backends for prompt caching.
	SessionID string

	// Context cancels the request. A canceled context produces a terminal
	// error event with StopReason "aborted".
	Context context.Context

	// Client overrides the HTTP client for this request (nil = instance default).
	Client *http.Client

	// StreamIdleTimeout overrides the stall budget (nil = instance default;
	// a pointer to zero disables the watchdog).
	StreamIdleTimeout *time.Duration

	// UserAgent overrides the default User-Agent (empty = instance default).
	UserAgent string

	// Logger is the instance's injected logger (set by Models.Stream from
	// Options.Logger; nil = discard).
	Logger *slog.Logger
}

// APIStreamFunc streams a single model request, dispatching to the API
// adapter registered for the model's API. It must never return an error:
// failures are encoded as error events in the returned stream.
type APIStreamFunc func(model *Model, ctx *Context, opts *StreamOptions) *EventStream

// builtinAPIStreams 内置三家适配器，实例化即就绪
func builtinAPIStreams() map[string]APIStreamFunc {
	return map[string]APIStreamFunc{
		APIOpenAIResponses:   openAIResponsesStream,
		APIOpenAICompletions: openAICompletionsStream,
		APIAnthropicMessages: anthropicMessagesStream,
	}
}

// Provider describes a service endpoint that hosts models.
type Provider struct {
	ID      string
	Name    string
	BaseURL string

	// EnvKeys are the environment variables that may hold an API key,
	// overriding the defaults in auth.go.
	EnvKeys []string

	// RequiresKey controls whether requests fail when no API key resolves.
	// Local endpoints (e.g. llama.cpp) set this to false.
	RequiresKey bool
}

// Models is the model catalog registry with request dispatch.
type Models struct {
	mu        sync.RWMutex
	models    map[string]*Model
	providers map[string]*Provider
	streams   map[string]APIStreamFunc
	store     CredentialStore
	opts      Options
}

// NewModels creates an empty registry. store may be nil; options configure the
// instance's transport (zero value uses package defaults).
func NewModels(store CredentialStore, options ...Options) *Models {
	var o Options
	if len(options) > 0 {
		o = options[0]
	}
	return &Models{
		models:    map[string]*Model{},
		providers: map[string]*Provider{},
		streams:   builtinAPIStreams(),
		store:     store,
		opts:      o,
	}
}

// RegisterAPIStream installs or replaces the stream implementation for an API
// adapter identifier (see the API* constants). Built-in adapters are seeded by
// NewModels; hosts override or extend them here, per instance.
func (m *Models) RegisterAPIStream(api string, fn APIStreamFunc) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.streams[api] = fn
}

func (m *Models) apiStream(api string) (APIStreamFunc, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	fn, ok := m.streams[api]
	return fn, ok
}

// AddProvider registers a provider endpoint.
func (m *Models) AddProvider(p *Provider) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if p != nil {
		m.providers[p.ID] = p
	}
}

// Reset clears all registered models and providers (used when reloading
// models.json).
func (m *Models) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.models = map[string]*Model{}
	m.providers = map[string]*Provider{}
}

// AddModel registers a model under its "provider/id" key.
func (m *Models) AddModel(model *Model) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.models[model.Provider+"/"+model.ID] = model
}

// GetModel looks up a model by provider and id.
func (m *Models) GetModel(provider, id string) (*Model, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	model, ok := m.models[provider+"/"+id]
	return model, ok
}

// AllModels returns all registered models sorted by provider/id, so listings
// and fallback picks (index 0) are deterministic.
func (m *Models) AllModels() []*Model {
	m.mu.RLock()
	out := make([]*Model, 0, len(m.models))
	for _, model := range m.models {
		out = append(out, model)
	}
	m.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].Provider != out[j].Provider {
			return out[i].Provider < out[j].Provider
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// AvailableModels returns the models that can actually be streamed: they
// either resolve an API key (stored credential or environment variable), or
// belong to a provider that needs no key (e.g. a local endpoint). This
// mirrors the missing-key rejection in Stream, so a selectable model will not
// fail at request time for want of credentials.
func (m *Models) AvailableModels() []*Model {
	var out []*Model
	for _, model := range m.AllModels() {
		if m.usable(model) {
			out = append(out, model)
		}
	}
	return out
}

// usable reports whether a model can stream without a missing-key error:
// either a key resolves (stored credential or environment variable) or the
// endpoint is a local one that needs no key. Builtin remote providers set
// RequiresKey, so Stream rejects keyless requests with guidance; availability
// mirrors that rule — a selectable model never fails at request time for want
// of credentials.
func (m *Models) usable(model *Model) bool {
	if model == nil {
		return false
	}
	return ResolveAPIKey(model, nil, m.store) != "" || isLocalBaseURL(model.BaseURL)
}

// Providers returns all registered providers.
func (m *Models) Providers() []*Provider {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]*Provider, 0, len(m.providers))
	for _, p := range m.providers {
		out = append(out, p)
	}
	return out
}

func (m *Models) provider(id string) *Provider {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.providers[id]
}

// Stream dispatches a request to the adapter registered for the model's API.
// Auth resolution happens asynchronously inside a lazy stream: a missing key
// produces an error event with guidance, never a Go error.
func (m *Models) Stream(model *Model, ctx *Context, opts *StreamOptions) *EventStream {
	o := &StreamOptions{}
	if opts != nil {
		*o = *opts
	}
	// 实例级传输选项作为请求的默认值；请求级显式设置优先。
	if o.Client == nil {
		o.Client = m.opts.Client
	}
	if o.StreamIdleTimeout == nil {
		o.StreamIdleTimeout = m.opts.StreamIdleTimeout
	}
	if o.UserAgent == "" {
		o.UserAgent = m.opts.UserAgent
	}
	if o.Logger == nil {
		o.Logger = m.opts.Logger
	}
	return LazyStream(func() (*EventStream, error) {
		if model == nil {
			return nil, errors.New("no model selected")
		}
		fn, ok := m.apiStream(model.API)
		if !ok {
			return nil, fmt.Errorf("no stream implementation for API %q (model %s)", model.API, model.ID)
		}
		o.APIKey = ResolveAPIKey(model, o, m.store)
		p := m.provider(model.Provider)
		if o.APIKey == "" && (p == nil || p.RequiresKey) && !isLocalBaseURL(model.BaseURL) {
			err := MissingAPIKeyError(model)
			if m.opts.AuthHint != "" {
				err = fmt.Errorf("%w %s", err, m.opts.AuthHint)
			}
			return nil, err
		}
		return fn(model, ctx, o), nil
	})
}

// DefaultStream dispatches a request through the global API registry without
// a credential store: explicit keys and environment variables only.
func DefaultStream(model *Model, ctx *Context, opts *StreamOptions) *EventStream {
	return NewModels(nil).Stream(model, ctx, opts)
}

// isLocalBaseURL reports whether the endpoint is a local host (localhost,
// loopback), which typically needs no API key.
func isLocalBaseURL(baseURL string) bool {
	u, err := url.Parse(baseURL)
	if err != nil {
		return false
	}
	host := u.Hostname()
	return host == "localhost" || host == "127.0.0.1" || host == "::1"
}

// ApplyModelHeaders merges model-level headers with request-level headers,
// request-level winning per header. Keys are canonicalized so a lowercased
// "user-agent" overrides "User-Agent" deterministically. An empty value marks
// the header for suppression — a null in models.json or a request-level
// header set to "" removes the header and any default for it.
func ApplyModelHeaders(model *Model, opts *StreamOptions) map[string]string {
	merged := map[string]string{}
	merge := func(src map[string]string) {
		for k, v := range src {
			if k == "" {
				continue
			}
			merged[http.CanonicalHeaderKey(k)] = v
		}
	}
	if model != nil {
		merge(model.Headers)
	}
	if opts != nil {
		merge(opts.Headers)
	}
	return merged
}

// applySessionAffinityHeaders adds cache-affinity headers when the model opts
// in (SessionAffinity non-empty) and a session ID is present. Mirrors Pi's
// compat.sendSessionAffinityHeaders / sessionAffinityFormat, widened by the
// MianBa gateway's observed behavior: caches/粘路由的网关按各自命名识别会话
// id，多发的头服务端忽略不认识的，因此 "openai" 档一次发全五个（实测口径）：
//
//	"openrouter": x-session-id
//	"openai":     session_id, x-client-request-id, x-session-affinity,
//	              x-session-id, x-opencode-session
//	other:        x-client-request-id, x-session-affinity
func applySessionAffinityHeaders(headers map[string]string, model *Model, opts *StreamOptions) {
	if model == nil || opts == nil || model.SessionAffinity == "" || opts.SessionID == "" {
		return
	}
	switch model.SessionAffinity {
	case "openrouter":
		headers["x-session-id"] = opts.SessionID
	case "openai":
		headers["session_id"] = opts.SessionID
		headers["x-client-request-id"] = opts.SessionID
		headers["x-session-affinity"] = opts.SessionID
		headers["x-session-id"] = opts.SessionID
		headers["x-opencode-session"] = opts.SessionID
	default:
		headers["x-client-request-id"] = opts.SessionID
		headers["x-session-affinity"] = opts.SessionID
	}
}
