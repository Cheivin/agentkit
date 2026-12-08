// Package models 模型接入装配：凭据存储（auth.json）、自定义模型文件（models.json）、
// 模型运行时（解析/回退/热重载；内置目录由宿主经 UseBuiltin 注入）。
package models

import (
	"fmt"
	"strings"
	"sync"

	"github.com/Cheivin/agentkit/logging"
	"github.com/Cheivin/agentkit/loop/ai"
	"log/slog"
)

// ModelRuntime wires the model catalog, credential store, and streaming
// dispatch together.
type ModelRuntime struct {
	Models *ai.Models
	Auth   *AuthStore

	// customFirst 是 models.json 里的第一个自定义模型（用户显式配置的第一个，
	// 默认模型 fallback 链的第二优先级）；AddCustomModels/Reload 时更新。
	// mu 保护 customFirst/defaultSpec 与 Reload 的整体过程：HTTP 配置写盘后的
	// 热重载扇出会并发触发多个会话各 Reload 一次共享 runtime（web/config.go
	// reloadAfterConfigWrite），无锁读写 slice 头/指针会撞 race
	mu          sync.Mutex
	customFirst *ai.Model
	defaultSpec string           // 宿主显式默认模型（"provider/id"）；UseDefault 注入
	builtin     func(*ai.Models) // 宿主内置目录注册器；Reload 重建目录时重放
	logger      *slog.Logger
}

// NewModelRuntime builds the runtime from the auth store.
// options configure the instance's transport (zero value uses ai defaults).
// 内置目录由宿主经 UseBuiltin 注入；未注入时目录只含自定义模型。
func NewModelRuntime(auth *AuthStore, options ...ai.Options) *ModelRuntime {
	var logger *slog.Logger
	if len(options) > 0 {
		logger = options[0].Logger
	}
	return &ModelRuntime{Models: ai.NewModels(auth, options...), Auth: auth, logger: logging.OrDiscard(logger)}
}

// UseDefault 注入宿主的默认模型偏好（"provider/id"）并链式返回；优先级在
// customFirst 之后、目录首项之前。不设置时跳过该层。
func (r *ModelRuntime) UseDefault(spec string) *ModelRuntime {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.defaultSpec = strings.TrimSpace(spec)
	return r
}

// UseBuiltin 注入宿主的内置模型目录注册器并立即装入当前注册表；Reload
// 重建目录时（Reset 之后）会重新调用它，保证内置条目不因重置丢失。
// 传 nil 表示目录只含自定义模型。
func (r *ModelRuntime) UseBuiltin(register func(*ai.Models)) *ModelRuntime {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.builtin = register
	if register != nil {
		register(r.Models)
	}
	return r
}

// AddCustomModels registers user-defined models from models.json.
func (r *ModelRuntime) AddCustomModels(modelsFile string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	custom, err := LoadCustomModels(modelsFile)
	if err != nil {
		return err
	}
	for _, m := range custom {
		r.Models.AddModel(m)
	}
	if len(custom) > 0 && custom[0] != nil {
		r.customFirst = custom[0]
	}
	return nil
}

// Reload re-reads models.json and rebuilds the catalog (built-ins plus custom
// models), so price/billing edits take effect without a restart. A missing
// file keeps just the built-ins; a parse error leaves the catalog untouched.
// 串行化并发 Reload：Reset 与 re-add 交错会让并发 GetModel 瞬时 miss，
// SwitchModel 报 unknown model
func (r *ModelRuntime) Reload(modelsFile string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	custom, err := LoadCustomModels(modelsFile)
	if err != nil {
		return err
	}
	r.Models.Reset()
	if r.builtin != nil {
		r.builtin(r.Models)
	}
	for _, m := range custom {
		r.Models.AddModel(m)
	}
	r.customFirst = nil
	if len(custom) > 0 && custom[0] != nil {
		r.customFirst = custom[0]
	}
	return nil
}

// ResolveModel parses "provider/model[:thinking]" and returns the model.
// A bare model id is searched across providers.
func (r *ModelRuntime) ResolveModel(spec string) (*ai.Model, string, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return r.DefaultModel()
	}
	thinking := ""
	if idx := strings.LastIndex(spec, ":"); idx >= 0 {
		thinking = spec[idx+1:]
		spec = spec[:idx]
	}
	if strings.Contains(spec, "/") {
		parts := strings.SplitN(spec, "/", 2)
		model, ok := r.Models.GetModel(parts[0], parts[1])
		if !ok {
			return nil, "", fmt.Errorf("unknown model %q (provider %q)", parts[1], parts[0])
		}
		return model, thinking, nil
	}
	// Bare id: search all providers.
	for _, m := range r.Models.AllModels() {
		if m.ID == spec {
			return m, thinking, nil
		}
	}
	return nil, "", fmt.Errorf("unknown model %q. Use provider/model syntax (e.g. provider/model)", spec)
}

// DefaultModel returns the default model with a fallback chain: the first
// custom model from models.json (the user's own configuration), then the
// host's UseDefault preference, then the first catalog entry (sorted, so the
// pick is deterministic). Callers wanting the settings default resolve it
// themselves and fall back here when it no longer exists (renamed/deleted
// models.json entry).
func (r *ModelRuntime) DefaultModel() (*ai.Model, string, error) {
	// 快照读，避免与 Reload/UseDefault 竞态
	r.mu.Lock()
	first := r.customFirst
	spec := r.defaultSpec
	r.mu.Unlock()
	if first != nil {
		if m, ok := r.Models.GetModel(first.Provider, first.ID); ok {
			return m, "", nil
		}
	}
	if p, id, ok := splitModelSpec(spec); ok {
		if m, ok := r.Models.GetModel(p, id); ok {
			return m, "", nil
		}
	}
	models := r.Models.AllModels()
	if len(models) == 0 {
		return nil, "", fmt.Errorf("no models available")
	}
	return models[0], "", nil
}

// splitModelSpec 拆 "provider/id"（无斜杠视为非法，跳过该层回退）
func splitModelSpec(spec string) (string, string, bool) {
	p, id, ok := strings.Cut(spec, "/")
	if !ok || p == "" || id == "" {
		return "", "", false
	}
	return p, id, true
}

// ResolveDefaultWithFallback 解析 settings 默认模型；配置指向的模型已不存在
// （改名/删除）时降级到 DefaultModel 并记日志，绝不因配置漂移拒绝启动。
func (r *ModelRuntime) ResolveDefaultWithFallback(defaultProvider, defaultModel string) (*ai.Model, string) {
	if defaultProvider != "" && defaultModel != "" {
		if m, _, err := r.ResolveModel(defaultProvider + "/" + defaultModel); err == nil {
			return m, ""
		}
		r.logger.Warn("runtime 默认模型不存在，回退到可用目录", "provider", defaultProvider, "model", defaultModel)
	}
	m, _, err := r.DefaultModel()
	if err != nil {
		return nil, ""
	}
	return m, ""
}
