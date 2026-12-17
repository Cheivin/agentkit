// Package advisor 顾问模式：主模型干活、顾问模型把关。顾问读转录快照、不带工具、
// 一次性返回短评；请求独立于主循环，不污染主转录、不递归。
package advisor

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync/atomic"
	"time"

	"github.com/Cheivin/agentkit/logging"
	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// DefaultTimeout 单次咨询上限，超时后主模型继续
const DefaultTimeout = 5 * time.Minute

// DefaultReserveTokens 裁剪材料时为顾问输出预留的 token
const DefaultReserveTokens = 16384

// ErrTimeout 顾问审阅超时（可用 errors.Is 判定）
var ErrTimeout = errors.New("advisor timed out")

// ErrCanceled 顾问审阅被取消/打断（可用 errors.Is 判定）
var ErrCanceled = errors.New("advisor canceled")

// interruptPollInterval 轮询新消息的间隔
const interruptPollInterval = 200 * time.Millisecond

type (
	// Options 配置顾问
	Options struct {
		Agent            *agent.Agent   // 主循环实例，用于取转录快照
		Model            *ai.Model      // 顾问模型
		Models           *ai.Models     // 顾问请求走的网关实例（凭据 / HTTP / 日志）
		StreamFn         agent.StreamFn // 完全接管顾问请求（优先于 Models）
		APIKey           string         // 显式 API 密钥（对齐主会话 --api-key 语义；空 = 走存储/环境变量）
		SessionID        string         // 必须与主会话一致，否则前缀缓存全价
		SessionIDFunc    func() string  // 动态取会话 id（切会话时不陈旧，优先于 SessionID）
		Material         Material       // 材料函数；nil 用 DefaultMaterial
		SystemPrompt     string         // 覆盖按需/验收 prompt；空用 PromptOnDemand
		ThinkingLevel    string         // 顾问推理档；空 = 不启用
		MaxTokens        int            // 输出上限；0 = 适配器按窗口推导
		Timeout          time.Duration  // 单次上限；0 = DefaultTimeout
		ReserveTokens    int            // 裁剪预留；0 = DefaultReserveTokens
		Interrupt        func() bool    // 是否有新消息应打断；nil = 看主循环队列
		DisableInterrupt bool           // 关闭新消息打断，只留超时与 ctx 取消
		Logger           *slog.Logger   // 注入日志

		// ③ 可查证形态：Tools 非空时每次咨询由只读 subagent 的 ReAct 循环执行
		// （多轮自查工作区后输出短评），步数 + token 双闸封顶单次成本。
		// nil = 无工具形态（①②，单次请求）
		Tools func() []*agent.AgentTool
		// MaxSteps ③ 形态步数闸；0 = DefaultMaxSteps
		MaxSteps int
		// MaxTotalTokens ③ 形态 token 闸；0 = DefaultVerifiableMaxTokens
		MaxTotalTokens int

		// Form 顾问形态标识（evidence/snapshot/verifiable；仅用于生命周期事件）
		Form string
		// Lifecycle 审阅生命周期回调（全部可选；nil 安全）
		Lifecycle Lifecycle
	}

	// Lifecycle 顾问审阅生命周期回调
	Lifecycle struct {
		OnStart  func(ReviewContext)                 // 审阅开始（不得阻塞）
		OnFinish func(ReviewContext, *Review, error) // 审阅结束（含失败/超时/取消）
	}

	// ReviewContext 一次审阅的上下文（生命周期回调与记录使用）
	ReviewContext struct {
		ID         string
		Reason     string
		Loop       int
		Model      string
		Form       string
		Timeout    time.Duration
		StartedAt  time.Time
		MaxRejects int
	}

	// Concern 顾问结构化意见条目
	Concern struct {
		Title    string `json:"title"`
		Detail   string `json:"detail,omitempty"`
		Severity string `json:"severity,omitempty"`
		File     string `json:"file,omitempty"`
	}

	// Review 一次顾问短评
	Review struct {
		ID            string        // 审阅 id（生命周期与记录关联）
		Text          string        // 短评正文
		Model         string        // 顾问模型 provider/id
		Timestamp     int64         // 审阅发起时间（Unix 毫秒，供按峰谷时段计费回放）
		Duration      time.Duration // 耗时
		Usage         *ai.Usage     // 本次用量
		Notes         []string      // 材料省略标注
		Truncated     bool          // 输出触顶
		Reason        string        // 触发原因：on_demand | manual | periodic | guardrail | final
		Loop          int           // 触发时累计的 loop 序号（按需为 0）
		Silent        bool          // true = NO_CONCERNS（默认沉默/验收通过）
		CircuitBroken bool          // true = 终审触及熔断，未注入主循环，仅作未解决意见留存
		Verdict       string        // pass | concerns | rejected
		Concerns      []Concern     // 结构化意见（无正式条目时为空，正文仍保留）
		RejectIndex   int           // 本次终审否决序号（1 起；非否决为 0）
		MaxRejects    int           // 终审熔断上限
		BackoffLevel  int           // 降频档位（0 = 基础频率）
		NextReviewAt  int64         // 下次计划审阅时间（Unix 毫秒；loop 驱动无定时为 0）
	}

	// Advisor 顾问实例
	Advisor struct {
		opts   Options      // 生效配置
		logger *slog.Logger // 注入日志
		stats  stats        // 用量累加器
	}
)

// New 创建顾问实例
func New(opts Options) (*Advisor, error) {
	if opts.Agent == nil {
		return nil, errors.New("advisor: agent is required")
	}
	if opts.Model == nil {
		return nil, errors.New("advisor: model is required")
	}
	if opts.Timeout <= 0 {
		opts.Timeout = DefaultTimeout
	}
	if opts.ReserveTokens <= 0 {
		opts.ReserveTokens = DefaultReserveTokens
	}
	if opts.Material == nil {
		opts.Material = DefaultMaterial(opts.Model, opts.ReserveTokens)
	}
	if opts.StreamFn == nil {
		if opts.Models != nil {
			opts.StreamFn = opts.Models.Stream
		} else {
			opts.StreamFn = ai.NewModels(nil).Stream
		}
	}
	logger := logging.OrDiscard(opts.Logger)
	if opts.SessionID == "" && opts.SessionIDFunc == nil {
		logger.Warn("advisor session id missing", "effect", "no prompt cache affinity")
	}
	return &Advisor{opts: opts, logger: logger}, nil
}

// Tool 返回按需咨询工具：无参数，顾问请求独立于主循环
func (a *Advisor) Tool() *agent.AgentTool {
	return &agent.AgentTool{
		Name:          ToolName,
		Label:         "Advisor",
		Description:   ToolDescription,
		PromptSnippet: PromptSnippet,
		Parameters: map[string]any{
			"type":                 "object",
			"properties":           map[string]any{},
			"additionalProperties": false,
		},
		Execute: func(toolCallID string, params map[string]any, ctx context.Context, onUpdate agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			review, err := a.Consult(ctx)
			if err != nil {
				a.logger.Warn("advisor consult failed", "err", err)
				// 顾问失败不阻断主模型：作为普通工具结果回报，不自动重试
				return &agent.AgentToolResult{
					Content: []ai.ContentBlock{ai.TextBlock(
						"The advisor did not respond (" + err.Error() + "). Continue on your own; do not retry automatically.")},
					Details: map[string]any{"error": err.Error()},
				}, nil
			}
			// 用量只进顾问自己的统计：放进 AgentToolResult.Usage 会与主模型混算
			return &agent.AgentToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(renderReview(review))},
				Details: review,
			}, nil
		},
	}
}

// Consult 向顾问模型发起一次按需独立请求并返回短评
func (a *Advisor) Consult(ctx context.Context) (*Review, error) {
	return a.ConsultWithReason(ctx, "on_demand")
}

// ConsultWithReason 以指定 reason（on_demand/manual）发起一次独立咨询
func (a *Advisor) ConsultWithReason(ctx context.Context, reason string) (*Review, error) {
	if reason == "" {
		reason = "on_demand"
	}
	rc := a.newReviewContext(reason, 0)
	a.fireStart(rc)
	rev, err := a.runConsult(func() (*Review, error) {
		return a.consultWith(ctx, nil, a.systemPrompt(), nil, nil, nil)
	})
	if err != nil {
		a.fireFinish(rc, nil, err)
		return nil, err
	}
	rev.ID = rc.ID
	rev.Reason = reason
	rev.Loop = 0
	rev.Silent = isNoConcerns(rev.Text)
	rev.Verdict = verdictFor(rev.Silent)
	rev.Concerns = parseConcerns(rev.Text, rev.Silent)
	a.fireFinish(rc, rev, nil)
	return rev, nil
}

// newReviewContext 生成审阅上下文（ID、模型、形态、超时与起始时间）
func (a *Advisor) newReviewContext(reason string, loop int) ReviewContext {
	form := a.opts.Form
	if form == "" {
		if a.opts.Tools != nil {
			form = "verifiable"
		} else {
			form = "snapshot"
		}
	}
	return ReviewContext{
		ID:        newReviewID(),
		Reason:    reason,
		Loop:      loop,
		Model:     modelID(a.opts.Model),
		Form:      form,
		Timeout:   a.opts.Timeout,
		StartedAt: time.Now(),
	}
}

// fireStart 安全触发 OnStart（回调 panic 不影响审阅）
func (a *Advisor) fireStart(rc ReviewContext) {
	if a.opts.Lifecycle.OnStart == nil {
		return
	}
	defer func() {
		if r := recover(); r != nil {
			a.logger.Warn("advisor lifecycle start panic", "panic", r)
		}
	}()
	a.opts.Lifecycle.OnStart(rc)
}

// fireFinish 安全触发 OnFinish（回调 panic 不影响审阅）
func (a *Advisor) fireFinish(rc ReviewContext, rev *Review, err error) {
	if a.opts.Lifecycle.OnFinish == nil {
		return
	}
	defer func() {
		if r := recover(); r != nil {
			a.logger.Warn("advisor lifecycle finish panic", "panic", r)
		}
	}()
	a.opts.Lifecycle.OnFinish(rc, rev, err)
}

// runConsult 执行审阅并把 panic 转为错误，保证 OnFinish 必被调用
func (a *Advisor) runConsult(fn func() (*Review, error)) (rev *Review, err error) {
	defer func() {
		if r := recover(); r != nil {
			rev = nil
			err = fmt.Errorf("advisor panic: %v", r)
		}
	}()
	return fn()
}

// newReviewID 生成短审阅 id
func newReviewID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return "arv_" + hex.EncodeToString(b[:])
}

// verdictFor 根据是否沉默映射 verdict
func verdictFor(silent bool) string {
	if silent {
		return "pass"
	}
	return "concerns"
}

// parseConcerns 从短评正文提取最小结构化意见（仅作展示辅助，正文仍保留）
func parseConcerns(text string, silent bool) []Concern {
	if silent {
		return nil
	}
	lines := strings.Split(strings.TrimSpace(text), "\n")
	var out []Concern
	var cur *Concern
	for _, raw := range lines {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		title := ""
		lower := strings.ToLower(line)
		for _, prefix := range []string{"concern", "finding", "问题", "风险", "建议"} {
			if strings.HasPrefix(lower, prefix) {
				title = strings.TrimSpace(strings.TrimLeft(line[len(prefix):], " :：—-"))
				break
			}
		}
		if title != "" {
			if cur != nil {
				out = append(out, *cur)
			}
			cur = &Concern{Title: title, Severity: "warning"}
			continue
		}
		if cur != nil {
			if cur.Detail != "" {
				cur.Detail += "\n"
			}
			cur.Detail += line
		}
	}
	if cur != nil {
		out = append(out, *cur)
	}
	return out
}

// prepareMaterial 组装送审材料（ac 为 nil 时从主循环取快照）
func (a *Advisor) prepareMaterial(ctx context.Context, ac *agent.AgentContext) ([]*ai.Message, []string) {
	if ac == nil {
		ac = a.snapshot()
	}
	return a.opts.Material(ctx, ac)
}

// consultWith 发起一次独立顾问请求；支持覆写系统提示、追加附注与复用已准备材料。
// ③ 可查证形态（Tools 非空）改走只读 subagent 的 ReAct 循环。
func (a *Advisor) consultWith(ctx context.Context, ac *agent.AgentContext, sysPrompt string, extraNotes []string, prebuiltMsgs []*ai.Message, prebuiltNotes []string) (*Review, error) {
	// 材料先组装（两形态共用），再按形态分派
	var msgs []*ai.Message
	var notes []string
	if prebuiltMsgs == nil {
		msgs, notes = a.prepareMaterial(ctx, ac)
	} else {
		msgs, notes = prebuiltMsgs, prebuiltNotes
	}
	if len(extraNotes) > 0 {
		merged := make([]string, 0, len(notes)+len(extraNotes))
		merged = append(merged, notes...)
		merged = append(merged, extraNotes...)
		notes = merged
	}
	if a.opts.Tools != nil {
		rev, err := a.verifiableConsult(ctx, sysPrompt, msgs, notes, VerifiableOptions{
			Tools:          a.opts.Tools,
			MaxSteps:       a.opts.MaxSteps,
			MaxTotalTokens: a.opts.MaxTotalTokens,
		})
		if err != nil {
			a.stats.recordFailure(0)
			return nil, err
		}
		// ③ 的子 agent 用量同样进顾问独立统计，不与主模型混算
		a.stats.record(rev, a.opts.Model.Cost)
		a.logger.Info("advisor consult done", "form", "verifiable", "model", rev.Model,
			"duration", rev.Duration.Round(time.Millisecond), "truncated", rev.Truncated,
			"usage", usageLog(rev.Usage))
		return rev, nil
	}

	started := time.Now()
	msgs = appendRequestTail(msgs, notes)

	reqCtx, cancel := context.WithTimeout(ctx, a.opts.Timeout)
	defer cancel()

	// 轮询新消息：等待期间用户发消息要能打断
	var interrupted atomic.Bool
	if !a.opts.DisableInterrupt {
		check := a.opts.Interrupt
		if check == nil {
			check = a.opts.Agent.HasQueuedMessages
		}
		stop := make(chan struct{})
		defer close(stop)
		go func() {
			t := time.NewTicker(interruptPollInterval)
			defer t.Stop()
			for {
				select {
				case <-stop:
					return
				case <-reqCtx.Done():
					return
				case <-t.C:
					if check() {
						interrupted.Store(true)
						cancel()
						return
					}
				}
			}
		}()
	}

	sid := a.sessionID()
	a.logger.Info("advisor consult start", "model", modelID(a.opts.Model), "messages", len(msgs), "notes", len(notes))
	// 顾问请求不传 Tools：不污染主转录、不递归
	stream := a.opts.StreamFn(a.opts.Model, &ai.Context{
		SystemPrompt: sysPrompt,
		Messages:     msgs,
	}, &ai.StreamOptions{
		APIKey:    a.opts.APIKey,
		Reasoning: a.opts.ThinkingLevel,
		MaxTokens: a.opts.MaxTokens,
		SessionID: sid,
		Context:   reqCtx,
		Logger:    a.opts.Logger,
	})
	// 必须消费完事件流，否则生产者永久卡在 Push
	if err := stream.Range(func(ai.AssistantMessageEvent) error { return nil }); err != nil {
		stream.Close()
	}
	final, err := stream.Result()
	duration := time.Since(started)
	if err != nil {
		a.stats.recordFailure(duration)
		return nil, fmt.Errorf("advisor request failed: %w", err)
	}
	if final.StopReason == ai.StopReasonError || final.StopReason == ai.StopReasonAborted {
		a.stats.recordFailure(duration)
		return nil, a.terminalError(final, reqCtx, interrupted.Load())
	}
	text := strings.TrimSpace(final.Text())
	if text == "" {
		a.stats.recordFailure(duration)
		return nil, errors.New("advisor returned no content")
	}

	review := &Review{
		Text:      text,
		Model:     modelID(a.opts.Model),
		Timestamp: started.UnixMilli(),
		Duration:  duration,
		Usage:     final.Usage,
		Notes:     notes,
		Truncated: final.StopReason == ai.StopReasonLength,
	}
	a.stats.record(review, a.opts.Model.Cost)
	a.logger.Info("advisor consult done", "model", review.Model,
		"duration", duration.Round(time.Millisecond), "truncated", review.Truncated,
		"usage", usageLog(review.Usage))
	return review, nil
}

// usageLog 渲染一次咨询的用量摘要（缓存命中率观测用；nil 返回空串）
func usageLog(u *ai.Usage) string {
	if u == nil {
		return ""
	}
	fresh := u.Input - u.CacheRead - u.CacheWrite
	if fresh < 0 {
		fresh = 0
	}
	return fmt.Sprintf("in=%d(fresh=%d,cacheRead=%d,cacheWrite=%d) out=%d total=%d",
		u.Input, fresh, u.CacheRead, u.CacheWrite, u.Output, u.TotalTokens)
}

// sessionID 返回当前会话 id（动态回调优先）
func (a *Advisor) sessionID() string {
	if a.opts.SessionIDFunc != nil {
		if id := a.opts.SessionIDFunc(); id != "" {
			return id
		}
	}
	return a.opts.SessionID
}

// isInterrupted 报告当前是否有排队的新用户消息应跳过/打断审阅
func (a *Advisor) isInterrupted() bool {
	if a.opts.DisableInterrupt {
		return false
	}
	if a.opts.Interrupt != nil {
		return a.opts.Interrupt()
	}
	return a.opts.Agent.HasQueuedMessages()
}

// Stats 返回顾问用量快照
func (a *Advisor) Stats() Stats {
	return a.stats.snapshot()
}

// snapshot 取主循环当前转录快照
func (a *Advisor) snapshot() *agent.AgentContext {
	s := a.opts.Agent.State()
	return &agent.AgentContext{SystemPrompt: s.SystemPrompt, Messages: s.Messages, Tools: s.Tools}
}

// systemPrompt 返回顾问系统提示词
func (a *Advisor) systemPrompt() string {
	if a.opts.SystemPrompt != "" {
		return a.opts.SystemPrompt
	}
	return PromptOnDemand
}

// terminalError 把终止态翻译成可读错误，区分打断、超时与供应商失败
func (a *Advisor) terminalError(final *ai.Message, reqCtx context.Context, interrupted bool) error {
	if interrupted {
		return fmt.Errorf("%w: interrupted by a new message", ErrCanceled)
	}
	if errors.Is(reqCtx.Err(), context.DeadlineExceeded) {
		return fmt.Errorf("%w after %s", ErrTimeout, a.opts.Timeout)
	}
	if final.ErrorMessage != "" {
		return errors.New("advisor request failed: " + final.ErrorMessage)
	}
	return errors.New("advisor request failed")
}

// appendRequestTail 在材料末尾追加省略标注与送审说明
func appendRequestTail(msgs []*ai.Message, notes []string) []*ai.Message {
	var b strings.Builder
	if len(notes) > 0 {
		b.WriteString("<material_notes>\n")
		for _, n := range notes {
			b.WriteString("- " + n + "\n")
		}
		b.WriteString("</material_notes>\n\n")
	}
	b.WriteString("Review the material above and reply exactly as your instructions require.")
	out := make([]*ai.Message, 0, len(msgs)+1)
	out = append(out, msgs...)
	return append(out, &ai.Message{
		Role:      ai.RoleUser,
		Content:   []ai.ContentBlock{ai.TextBlock(b.String())},
		Timestamp: time.Now().UnixMilli(),
	})
}

// renderReview 渲染工具结果文本
func renderReview(r *Review) string {
	var b strings.Builder
	b.WriteString("ADVISOR REVIEW (" + r.Model + ", " + r.Duration.Round(time.Millisecond).String() + ")\n")
	b.WriteString(r.Text)
	if r.Truncated {
		b.WriteString("\n\n(The advisor's output hit the token limit; treat it as incomplete.)")
	}
	if len(r.Notes) > 0 {
		b.WriteString("\n\nMaterial notes: " + strings.Join(r.Notes, "; "))
	}
	return b.String()
}

// modelID 渲染模型标识
func modelID(m *ai.Model) string {
	if m == nil {
		return ""
	}
	return m.Provider + "/" + m.ID
}
