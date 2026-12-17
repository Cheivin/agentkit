package advisor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

const (
	// ModeOnDemand 按需模式（默认）：挂载 advisor() 工具，由主模型自决
	ModeOnDemand = "on-demand"
	// ModePeriodic 定期模式：不挂载工具，按 loop 计数周期审阅 + 回复前终审
	ModePeriodic = "periodic"

	// CustomMessageType 顾问短评落盘为 session.EntryCustomMessage 时的 CustomType
	CustomMessageType = "advisor_review"

	// DefaultEveryNLoops 默认每 N 个 loop 触发一次周期评审
	DefaultEveryNLoops = 5
	// DefaultSegmentSize 默认分段值：loop 内加权动作数达此值即硬性 loop+1 并清零
	// （EveryNLoops × SegmentSize = 退化自主运行场景下的实际动作间隔）
	DefaultSegmentSize = 10
	// DefaultMaxFinalRejects 同一用户回合终审累计未通过的熔断上限
	DefaultMaxFinalRejects = 4
	// DefaultCodeWeight code（PTC）工具权重：内部可调任意工具，高于普通变更
	DefaultCodeWeight = 2.0

	// maxPendingSignals 附带进下次送审 notes 的最大护栏信号条数
	maxPendingSignals = 8
)

// Boundary 闭合一个 loop 段的边界类型
type Boundary string

const (
	// BoundaryUser 硬边界：新用户消息 / steering / follow-up 注入
	BoundaryUser Boundary = "user"
	// BoundaryCompaction 硬边界：上下文压缩
	BoundaryCompaction Boundary = "compaction"
	// BoundaryModel 硬边界：模型或思考档变更
	BoundaryModel Boundary = "model"
	// BoundarySoft 软边界：内层循环退出（模型给出不含工具调用的回复）
	BoundarySoft Boundary = "soft"
	// BoundaryReview 硬边界：顾问评审本身（防审完立刻又触发）
	BoundaryReview Boundary = "review"
)

type (
	// Backoff 连续 NO_CONCERNS 时的自适应降频配置
	Backoff struct {
		MaxEveryNLoops int  // 放大 EveryNLoops 的上限；<= 0 时默认为 EveryNLoops * 4
		Disabled       bool // true = 关闭降频，始终保持基础 EveryNLoops
	}

	// Trigger 周期触发条件：按 loop 计数，不设评审次数硬上限（靠 Backoff + guardrails 收口）
	Trigger struct {
		EveryNLoops      int             // 每 N 个 loop 触发一次周期评审；<= 0 取 DefaultEveryNLoops
		SegmentSize      int             // 分段值：loop 内加权动作数达此值硬性 +1 并清零；<= 0 取 DefaultSegmentSize
		ReadWeight       *float64        // 只读类动作权重；nil 时 GuardrailsActive=true 取 0，否则退回 1
		GuardrailsActive bool            // 护栏 §4.2 是否已就绪（决定 ReadWeight 为 nil 时的回退）
		RequireProgress  bool            // 无变更且无新工具错误且无护栏信号则跳过本次周期评审
		Backoff          Backoff         // 连续 NO_CONCERNS 时翻倍放大 EveryNLoops，给出意见即回基础值
		IdempotentTools  map[string]bool // 只读/幂等工具集合；nil 复用 guardrails/默认集合
		MutatingTools    map[string]bool // 变更工具集合；nil 复用默认集合（bash/code 在内，未知按变更计）
		CodeWeight       float64         // code 工具权重；<= 0 取 DefaultCodeWeight
	}

	// PeriodicOptions 定期审阅控制器配置
	PeriodicOptions struct {
		Trigger         Trigger       // 触发与计数策略
		InFlightPrompt  string        // 覆盖运行中周期评审 prompt；空用 PromptInFlight
		FinalPrompt     string        // 覆盖回复前终审 prompt；空用 Options.SystemPrompt 或 PromptOnDemand
		MaxFinalRejects int           // 同一用户回合终审未通过熔断上限；<= 0 取 DefaultMaxFinalRejects (4)
		OnReview        func(*Review) // 每次审阅结束回调（可用于审计与熔断未解决意见落盘）
	}

	// PeriodicState 周期控制器的状态快照（测试与观测用）
	PeriodicState struct {
		TotalLoops            int     // 累计闭合的 loop 数
		LoopsSinceReview      int     // 距上次顾问评审已闭合的 loop 数
		SegmentActions        float64 // 当前段内累计的加权动作数
		EffectiveEveryN       int     // 当前生效的周期触发间隔（含 Backoff）
		EffectiveReadWeight   float64 // 当前生效的只读动作权重
		ConsecutiveNoConcerns int     // 连续 NO_CONCERNS 次数
		FinalRejects          int     // 本用户回合终审未通过次数
		BackoffLevel          int     // 降频档位（0 = 基础频率）
	}

	// Periodic 定期审阅控制器：不挂载 advisor() 工具，以 PrepareNextTurn 做运行中
	// 周期审阅（PromptInFlight）、以 TurnStopping 做回复前终审与双熔断。
	Periodic struct {
		advisor *Advisor

		trigger         Trigger
		baseEveryN      int
		maxEveryN       int
		segmentSize     int
		readWeight      float64
		codeWeight      float64
		idempotentTools map[string]bool
		mutatingTools   map[string]bool
		inFlightPrompt  string
		finalPrompt     string
		maxFinalRejects int
		onReview        func(*Review)

		detached atomic.Bool

		mu                     sync.Mutex
		totalLoops             int
		loopsSinceReview       int
		segmentActions         float64
		hasActivityInSegment   bool
		hasProgressSinceReview bool
		effectiveEveryN        int
		backoffLevel           int
		consecutiveNoConcerns  int
		finalRejects           int
		lastRejectFingerprint  string
		pendingSignals         []agent.Signal
		guardrailAlertPending  bool
	}
)

// Float64 返回指向 v 的指针，便于在 Trigger.ReadWeight 中区分显式 0 与未设置
func Float64(v float64) *float64 { return &v }

// NewPeriodic 为顾问创建定期审阅控制器（不自动挂载，需调用 Install 绑定主循环）
func NewPeriodic(a *Advisor, opts PeriodicOptions) *Periodic {
	trig := opts.Trigger
	baseEveryN := trig.EveryNLoops
	if baseEveryN <= 0 {
		baseEveryN = DefaultEveryNLoops
	}
	segSize := trig.SegmentSize
	if segSize <= 0 {
		segSize = DefaultSegmentSize
	}
	maxEveryN := trig.Backoff.MaxEveryNLoops
	if maxEveryN <= 0 {
		maxEveryN = baseEveryN * 4
	}
	if maxEveryN < baseEveryN {
		maxEveryN = baseEveryN
	}
	codeWeight := trig.CodeWeight
	if codeWeight <= 0 {
		codeWeight = DefaultCodeWeight
	}
	maxRejects := opts.MaxFinalRejects
	if maxRejects <= 0 {
		maxRejects = DefaultMaxFinalRejects
	}

	// 复用 guardrails 已配置的幂等工具集合，不发明第二套
	idempotent := trig.IdempotentTools
	if idempotent == nil && a != nil && a.opts.Agent != nil {
		idempotent = a.opts.Agent.GuardrailsIdempotentTools()
	}
	if idempotent == nil {
		idempotent = agent.DefaultIdempotentTools
	}
	mutating := trig.MutatingTools
	if mutating == nil {
		mutating = agent.DefaultMutatingTools
	}

	// 只读权重：护栏就绪时默认 0（跳过计数），未就绪时退回 1 保守计
	guardrailsReady := trig.GuardrailsActive || (a != nil && a.opts.Agent != nil && a.opts.Agent.GuardrailsEnabled())
	readWeight := 0.0
	if trig.ReadWeight != nil {
		readWeight = *trig.ReadWeight
		if readWeight < 0 {
			readWeight = 0
		}
	} else if !guardrailsReady {
		readWeight = 1.0
	}

	inFlight := opts.InFlightPrompt
	if inFlight == "" {
		inFlight = PromptInFlight
	}
	finalPrompt := opts.FinalPrompt
	if finalPrompt == "" {
		if a != nil && a.opts.SystemPrompt != "" {
			finalPrompt = a.opts.SystemPrompt
		} else {
			finalPrompt = PromptOnDemand
		}
	}

	return &Periodic{
		advisor:         a,
		trigger:         trig,
		baseEveryN:      baseEveryN,
		maxEveryN:       maxEveryN,
		segmentSize:     segSize,
		readWeight:      readWeight,
		codeWeight:      codeWeight,
		idempotentTools: idempotent,
		mutatingTools:   mutating,
		inFlightPrompt:  inFlight,
		finalPrompt:     finalPrompt,
		maxFinalRejects: maxRejects,
		onReview:        opts.OnReview,
		effectiveEveryN: baseEveryN,
	}
}

// Install 把定期审阅控制器挂到主循环：订阅事件、轮后周期审阅、收尾终审、
// 护栏信号订阅；不挂载 advisor() 工具。返回卸载函数（幂等）——卸载时同时
// 移除注册的钩子，反复重绑（切会话）不会在 Agent 上累积死闭包。
func (p *Periodic) Install() func() {
	ag := p.advisor.opts.Agent
	unsub := ag.Subscribe(p.handleEvent)
	rmPrepare := ag.AddPrepareNextTurn(p.PrepareNextTurn)
	rmStopping := ag.AddTurnStopping(p.TurnStopping)
	rmSignal := ag.AddGuardrailSignal(p.OnGuardrailSignal)
	var once sync.Once
	return func() {
		once.Do(func() {
			p.detached.Store(true)
			unsub()
			rmPrepare()
			rmStopping()
			rmSignal()
		})
	}
}

// Advisor 返回底层顾问实例（用于取用量统计等）
func (p *Periodic) Advisor() *Advisor { return p.advisor }

// State 返回当前计数与降频状态快照
func (p *Periodic) State() PeriodicState {
	p.mu.Lock()
	defer p.mu.Unlock()
	return PeriodicState{
		TotalLoops:            p.totalLoops,
		LoopsSinceReview:      p.loopsSinceReview,
		SegmentActions:        p.segmentActions,
		EffectiveEveryN:       p.effectiveEveryN,
		EffectiveReadWeight:   p.readWeight,
		ConsecutiveNoConcerns: p.consecutiveNoConcerns,
		FinalRejects:          p.finalRejects,
		BackoffLevel:          p.backoffLevel,
	}
}

// OnBoundary 通知发生硬/软边界（压缩、模型/思考档变更、用户消息注入等）
func (p *Periodic) OnBoundary(kind Boundary) {
	if p.detached.Load() {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	switch kind {
	case BoundaryUser:
		// 新用户消息开启新回合：清零终审熔断计数；若上一段有活动则闭合一段
		p.finalRejects = 0
		p.lastRejectFingerprint = ""
		if p.hasActivityInSegment || p.segmentActions > 0 {
			p.closeSegmentLocked()
		}
	case BoundaryCompaction, BoundaryModel:
		// 压缩或切模型/思考档：有活动时闭合当前段，避免连续切换空刷计数
		if p.hasActivityInSegment || p.segmentActions > 0 {
			p.closeSegmentLocked()
		}
	case BoundarySoft:
		p.closeSegmentLocked()
	case BoundaryReview:
		p.resetReviewBoundaryLocked()
	}
}

// OnGuardrailSignal 订阅 guardrails 信号：不重复实现空转检测，只复位降频、
// 记录附注并在必要时触发一次运行中审阅
func (p *Periodic) OnGuardrailSignal(sig agent.Signal) {
	if p.detached.Load() {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	// 出现空转/失败信号说明不再平稳：立即回到基础评审频率
	p.consecutiveNoConcerns = 0
	p.effectiveEveryN = p.baseEveryN
	p.backoffLevel = 0
	p.pendingSignals = append(p.pendingSignals, sig)
	if len(p.pendingSignals) > maxPendingSignals {
		p.pendingSignals = p.pendingSignals[len(p.pendingSignals)-maxPendingSignals:]
	}
	// max_turns 马上终止循环，不在轮后重复触发运行中审阅
	if sig.Kind != agent.SignalMaxTurns {
		p.guardrailAlertPending = true
	}
}

// handleEvent 监听主循环事件：自动捕获用户/steering/follow-up 消息硬边界
func (p *Periodic) handleEvent(ev agent.AgentEvent) error {
	if p.detached.Load() {
		return nil
	}
	if ev.Type == agent.EventMessageEnd && ev.Message != nil &&
		ev.Message.Role == ai.RoleUser && !IsReviewMessage(ev.Message) {
		p.OnBoundary(BoundaryUser)
	}
	return nil
}

// PrepareNextTurn 轮后钩子：累加加权动作数、分段值兜底，达到周期或收到护栏告警时
// 发起运行中审阅（PromptInFlight，默认沉默）。无工具调用的收尾轮直接跳过，交给
// 紧随其后的 TurnStopping 做一次终审（重合只审一次）。
func (p *Periodic) PrepareNextTurn(ctx context.Context, tc *agent.TurnContext) (*agent.TurnUpdate, error) {
	if p.detached.Load() || tc == nil {
		return nil, nil
	}
	if len(tc.ToolResults) == 0 {
		// 即将退出内层循环进入 TurnStopping：闭合软边界，不在此时重审
		p.OnBoundary(BoundarySoft)
		return nil, nil
	}

	var (
		shouldReview bool
		reason       string
		loopNum      int
		signals      []agent.Signal
	)
	p.mu.Lock()
	for _, tr := range tc.ToolResults {
		if tr == nil {
			continue
		}
		w := p.actionWeight(tr.ToolName)
		p.segmentActions += w
		if w > 0 {
			p.hasActivityInSegment = true
		}
		if !p.isReadOnly(tr.ToolName) || tr.IsError {
			p.hasProgressSinceReview = true
		}
	}
	// 分段兜底：loop 内加权动作数达到 SegmentSize 即硬性 +1 并清零
	if p.segmentActions >= float64(p.segmentSize) {
		p.closeSegmentLocked()
	}

	dueByLoop := p.loopsSinceReview >= p.effectiveEveryN
	dueByGuardrail := p.guardrailAlertPending
	if dueByLoop || dueByGuardrail {
		if dueByLoop && !dueByGuardrail && p.trigger.RequireProgress && !p.hasProgressSinceReview && len(p.pendingSignals) == 0 {
			// 本段无变更且无新工具错误且无护栏信号：跳过本次审阅
			p.loopsSinceReview = 0
		} else if !p.advisor.isInterrupted() {
			shouldReview = true
			if dueByGuardrail && !dueByLoop {
				reason = "guardrail"
			} else {
				reason = "periodic"
			}
			loopNum = p.totalLoops
			signals = append([]agent.Signal(nil), p.pendingSignals...)
			p.pendingSignals = nil
			p.guardrailAlertPending = false
		}
	}
	p.mu.Unlock()

	if !shouldReview {
		return nil, nil
	}

	extraNotes := formatSignalNotes(signals)
	rc := p.advisor.newReviewContext(reason, loopNum)
	p.advisor.fireStart(rc)
	rev, err := p.advisor.runConsult(func() (*Review, error) {
		return p.advisor.consultWith(ctx, tc.Context, p.inFlightPrompt, extraNotes, nil, nil)
	})

	// 无论成功或失败都闭合审阅边界，避免失败时立刻在下一轮重刷
	p.mu.Lock()
	p.resetReviewBoundaryLocked()
	if err != nil {
		// 顾问失败不丢护栏信号：塞回待办并重新挂起告警，下个周期再送审
		p.pendingSignals = append(signals, p.pendingSignals...)
		if len(p.pendingSignals) > maxPendingSignals {
			p.pendingSignals = p.pendingSignals[len(p.pendingSignals)-maxPendingSignals:]
		}
		p.guardrailAlertPending = true
		p.mu.Unlock()
		p.advisor.fireFinish(rc, nil, err)
		p.advisor.logger.Warn("advisor periodic review failed", "reason", reason, "err", err)
		return nil, nil
	}
	rev.ID = rc.ID
	rev.Reason = reason
	rev.Loop = loopNum
	rev.Silent = isNoConcerns(rev.Text)
	rev.Verdict = verdictFor(rev.Silent)
	rev.Concerns = parseConcerns(rev.Text, rev.Silent)
	p.updateBackoffLocked(rev.Silent)
	rev.BackoffLevel = p.backoffLevel
	p.mu.Unlock()

	p.advisor.fireFinish(rc, rev, nil)
	if p.onReview != nil {
		p.onReview(rev)
	}
	if rev.Silent {
		return nil, nil
	}
	return &agent.TurnUpdate{Messages: []*ai.Message{reviewMessage(rev)}}, nil
}

// TurnStopping 收尾终审钩子：主模型准备回复用户前审一次，有意见则否决停止并注入
// 意见让主模型在同一轮补做；同一用户回合累计 4 次未通过或候选与证据未变仍被否决时
// 熔断放行并留存未解决意见。
func (p *Periodic) TurnStopping(ctx context.Context, sc agent.TurnStoppingContext) (*agent.TurnStoppingDecision, error) {
	if p.detached.Load() || sc.Message == nil {
		return nil, nil
	}
	if sc.Message.StopReason == ai.StopReasonError || sc.Message.StopReason == ai.StopReasonAborted {
		return nil, nil
	}
	if p.advisor.isInterrupted() {
		return nil, nil
	}

	p.mu.Lock()
	if p.finalRejects >= p.maxFinalRejects {
		p.mu.Unlock()
		return nil, nil
	}
	loopNum := p.totalLoops
	signals := append([]agent.Signal(nil), p.pendingSignals...)
	p.pendingSignals = nil
	p.guardrailAlertPending = false
	p.mu.Unlock()

	// 先组装材料并计算候选+证据指纹，复用到本次终审请求避免重复读盘。
	// 指纹只看候选与主转录（排除顾问短评）：宿主证据包派生自转录，转录
	// 不变即证据不变；材料消息是转录的渲染超集，参与哈希会让 veto 注入的
	// 短评改变指纹，导致"候选未变"熔断失效
	msgs, notes := p.advisor.prepareMaterial(ctx, sc.Context)
	fp := candidateEvidenceFingerprint(sc.Message, sc.Context)
	extraNotes := formatSignalNotes(signals)

	rc := p.advisor.newReviewContext("final", loopNum)
	rc.MaxRejects = p.maxFinalRejects
	p.advisor.fireStart(rc)
	rev, err := p.advisor.runConsult(func() (*Review, error) {
		return p.advisor.consultWith(ctx, sc.Context, p.finalPrompt, extraNotes, msgs, notes)
	})

	p.mu.Lock()
	p.resetReviewBoundaryLocked()
	if err != nil {
		// 终审失败同样不丢护栏信号，下个周期再送审
		p.pendingSignals = append(signals, p.pendingSignals...)
		if len(p.pendingSignals) > maxPendingSignals {
			p.pendingSignals = p.pendingSignals[len(p.pendingSignals)-maxPendingSignals:]
		}
		p.guardrailAlertPending = true
		p.mu.Unlock()
		p.advisor.fireFinish(rc, nil, err)
		p.advisor.logger.Warn("advisor final review failed", "err", err)
		return nil, nil
	}
	rev.ID = rc.ID
	rev.Reason = "final"
	rev.Loop = loopNum
	rev.Silent = isNoConcerns(rev.Text)
	rev.Concerns = parseConcerns(rev.Text, rev.Silent)
	if rev.Silent {
		p.updateBackoffLocked(true)
		p.finalRejects = 0
		p.lastRejectFingerprint = ""
		rev.Verdict = "pass"
		rev.MaxRejects = p.maxFinalRejects
		rev.BackoffLevel = p.backoffLevel
		p.mu.Unlock()
		p.advisor.fireFinish(rc, rev, nil)
		if p.onReview != nil {
			p.onReview(rev)
		}
		return nil, nil
	}

	// 未通过终审：复位降频并检查双熔断条件
	rev.Verdict = "rejected"
	p.updateBackoffLocked(false)
	p.finalRejects++
	rev.RejectIndex = p.finalRejects
	rev.MaxRejects = p.maxFinalRejects
	rev.BackoffLevel = p.backoffLevel
	hitMax := p.finalRejects >= p.maxFinalRejects
	unchanged := p.lastRejectFingerprint != "" && fp == p.lastRejectFingerprint
	p.lastRejectFingerprint = fp
	if hitMax || unchanged {
		rev.CircuitBroken = true
		p.mu.Unlock()
		p.advisor.fireFinish(rc, rev, nil)
		p.advisor.logger.Warn("advisor final review circuit broken",
			"rejects", p.finalRejects, "max", p.maxFinalRejects, "unchanged", unchanged)
		if p.onReview != nil {
			p.onReview(rev)
		}
		return nil, nil
	}
	p.mu.Unlock()

	p.advisor.fireFinish(rc, rev, nil)
	if p.onReview != nil {
		p.onReview(rev)
	}
	return &agent.TurnStoppingDecision{
		Continue: true,
		Messages: []*ai.Message{reviewMessage(rev)},
	}, nil
}

// isReadOnly 判断工具是否只读（复用 agent.ClassifyTool）
func (p *Periodic) isReadOnly(toolName string) bool {
	return agent.ClassifyTool(toolName, p.idempotentTools, p.mutatingTools)
}

// actionWeight 返回工具动作权重：code 权重更高，只读按 ReadWeight，其余变更/未知按 1
func (p *Periodic) actionWeight(toolName string) float64 {
	if toolName == "code" {
		return p.codeWeight
	}
	if p.isReadOnly(toolName) {
		return p.readWeight
	}
	return 1.0
}

// closeSegmentLocked 闭合一个 loop 段并清零段内动作计数
func (p *Periodic) closeSegmentLocked() {
	p.totalLoops++
	p.loopsSinceReview++
	p.segmentActions = 0
	p.hasActivityInSegment = false
}

// resetReviewBoundaryLocked 顾问评审本身作为硬边界：清零距上次评审计数与段内计数
func (p *Periodic) resetReviewBoundaryLocked() {
	p.loopsSinceReview = 0
	p.segmentActions = 0
	p.hasActivityInSegment = false
	p.hasProgressSinceReview = false
}

// updateBackoffLocked 连续 NO_CONCERNS 翻倍放大间隔至上限，一旦有意见立刻回基础值
func (p *Periodic) updateBackoffLocked(silent bool) {
	if !silent {
		p.consecutiveNoConcerns = 0
		p.effectiveEveryN = p.baseEveryN
		p.backoffLevel = 0
		return
	}
	p.consecutiveNoConcerns++
	if p.trigger.Backoff.Disabled || p.consecutiveNoConcerns < 2 {
		return
	}
	next := p.effectiveEveryN * 2
	if next > p.maxEveryN {
		next = p.maxEveryN
	}
	p.effectiveEveryN = next
}

// IsReviewMessage 判断一条消息是否为顾问注入的短评（而非普通用户消息）。
// 支持内存态（*Review / Review）与从会话文件重载后的 JSON map 形态。
func IsReviewMessage(m *ai.Message) bool {
	if m == nil {
		return false
	}
	switch d := m.Details.(type) {
	case *Review, Review:
		return true
	case map[string]any:
		if ct, _ := d["customType"].(string); ct == CustomMessageType {
			return true
		}
		// 从 EntryCustomMessage 重载时 Data 直接是 Review 字段的 JSON 对象
		if _, hasModel := d["Model"]; hasModel {
			if _, hasReason := d["Reason"]; hasReason {
				return true
			}
		}
	}
	return strings.HasPrefix(strings.TrimSpace(m.Text()), "<advisor_review")
}

// reviewMessage 构造注入主循环的顾问短评消息：RoleUser 供模型接收，Details 带
// *Review 供宿主落盘为 EntryCustomMessage，不伪装成普通用户消息。
func reviewMessage(r *Review) *ai.Message {
	var b strings.Builder
	fmt.Fprintf(&b, "<advisor_review reason=%q loop=%d model=%q duration=%q>\n",
		r.Reason, r.Loop, r.Model, r.Duration.Round(time.Millisecond).String())
	b.WriteString(r.Text)
	if r.Truncated {
		b.WriteString("\n\n(The advisor's output hit the token limit; treat it as incomplete.)")
	}
	b.WriteString("\n</advisor_review>")
	return &ai.Message{
		Role:      ai.RoleUser,
		Content:   []ai.ContentBlock{ai.TextBlock(b.String())},
		Details:   r,
		Timestamp: time.Now().UnixMilli(),
	}
}

// isNoConcerns 判断顾问回复是否为沉默/验收通过信号 NO_CONCERNS
func isNoConcerns(text string) bool {
	s := strings.TrimSpace(text)
	if s == "" {
		return false
	}
	// 整段就是 NO_CONCERNS（允许末尾句点/感叹号）
	if normToken(s) == "NO_CONCERNS" {
		return true
	}
	// 三段式首行："1. Verdict — NO_CONCERNS" / "Verdict: NO_CONCERNS"
	firstLine := s
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		firstLine = strings.TrimSpace(s[:idx])
	}
	upper := strings.ToUpper(firstLine)
	if strings.Contains(upper, "VERDICT") {
		for _, sep := range []string{"—", "–", ":", "-"} {
			if idx := strings.Index(firstLine, sep); idx >= 0 {
				rhs := normToken(firstLine[idx+len(sep):])
				if rhs == "NO_CONCERNS" {
					return true
				}
			}
		}
	}
	return false
}

// normToken 归一化短口令：去空白、去常见包裹与尾标点并转大写
func normToken(s string) string {
	s = strings.TrimSpace(s)
	s = strings.Trim(s, "`*\"'._!。 ")
	return strings.ToUpper(s)
}

// formatSignalNotes 把 guardrails 信号渲染成送审附注
func formatSignalNotes(signals []agent.Signal) []string {
	if len(signals) == 0 {
		return nil
	}
	out := make([]string, 0, len(signals))
	for _, s := range signals {
		if s.Detail != "" {
			out = append(out, fmt.Sprintf("loop guardrail signal (%s/%s): %s", s.Kind, s.Action, s.Detail))
		} else {
			out = append(out, fmt.Sprintf("loop guardrail signal (%s/%s, tool=%s, count=%d)", s.Kind, s.Action, s.Tool, s.Count))
		}
	}
	return out
}

// candidateEvidenceFingerprint 计算当前候选回复与证据的指纹（忽略顾问短评本身，
// 避免注入顾问意见后破坏"候选与证据未变"的判定）。
func candidateEvidenceFingerprint(candidate *ai.Message, ac *agent.AgentContext) string {
	h := sha256.New()
	write := func(parts ...string) {
		for _, p := range parts {
			_, _ = h.Write([]byte(p))
			_, _ = h.Write([]byte{0})
		}
	}
	if candidate != nil {
		write("candidate", strings.TrimSpace(candidate.Text()))
	}
	if ac != nil {
		for _, m := range ac.Messages {
			if m == nil || IsReviewMessage(m) {
				continue
			}
			switch m.Role {
			case ai.RoleToolResult:
				write("tool_result", m.ToolCallID, m.ToolName, fmt.Sprint(m.IsError), m.Text())
			case ai.RoleAssistant:
				for _, b := range m.Blocks() {
					if b.Type == ai.ContentTypeToolCall {
						args, _ := json.Marshal(b.Arguments)
						write("tool_call", b.ToolCallID, b.ToolName, string(args))
					}
				}
			}
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}
