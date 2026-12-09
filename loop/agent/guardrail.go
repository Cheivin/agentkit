package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"

	"github.com/Cheivin/agentkit/loop/ai"
)

// 防死循环护栏（guardrails）：同参数失败 / 同工具失败 / 幂等空转 / 同调用连击 /
// 全局无产出五轴检测。默认只 warn（往工具结果尾部追加引导），block/halt 熔断
// 需 HardStopEnabled 显式开启。阈值对齐 Hermes tool_guardrails.py 的既有取值，
// 作为内部常量固定，不对外暴露配置。

// 护栏阈值常量
const (
	defaultExactFailureWarn  = 2   // 同参数连续失败的 warn 阈值
	defaultExactFailureBlock = 5   // 同参数连续失败的 block 阈值（需 HardStopEnabled）
	defaultSameToolWarn      = 3   // 同工具连续失败的 warn 阈值
	defaultSameToolHalt      = 8   // 同工具连续失败的 halt 阈值（需 HardStopEnabled）
	defaultNoProgressWarn    = 2   // 幂等工具同调用同结果的 warn 阈值
	defaultNoProgressBlock   = 5   // 同上的 block 阈值（需 HardStopEnabled）
	defaultIdenticalNotice   = 3   // 连续同调用同结果连击的提醒阈值
	defaultNoOutputStreak    = 3   // 连续无实质产出的轮数阈值
	defaultNoOutputMinTokens = 100 // 单轮文本产出低于该 token 数视为无实质产出
)

// DefaultIdempotentTools 只读工具默认集合（幂等，走空转检测）
var DefaultIdempotentTools = map[string]bool{
	"read": true, "grep": true, "find": true, "ls": true,
}

// DefaultMutatingTools 变更类工具默认集合。bash 一律按变更计（只看首 verb 的
// 命令级判定会把 echo x > file 误判只读），code 内部可调任意工具且权重更高。
var DefaultMutatingTools = map[string]bool{
	"write": true, "edit": true, "bash": true, "code": true,
}

// pollingToolSuffixes 轮询类工具后缀豁免：合法轮询同参数同结果是预期行为，不记空转
var pollingToolSuffixes = []string{"_get_result", "_poll", "_status", "_wait"}

// GuardrailsOptions 护栏配置；AgentOptions.Guardrails 为 nil = 不启用（零成本）。
// 启用后默认只 warn 不阻断。
type GuardrailsOptions struct {
	// MaxTurns 单次运行工具轮次上限；0 = 不限制
	MaxTurns int
	// IdempotentTools 幂等（只读）工具名集合；nil 用 DefaultIdempotentTools
	IdempotentTools map[string]bool
	// MutatingTools 变更类工具名集合；nil 用 DefaultMutatingTools。
	// 两个集合都不含的工具按变更计（保守）
	MutatingTools map[string]bool
	// RepeatableTools 豁免空转检测的轮询类工具名集合（与后缀豁免叠加）
	RepeatableTools map[string]bool
	// DisableWarnings 关闭 warn 注入（默认开启：往工具结果尾部追加引导文本）
	DisableWarnings bool
	// HardStopEnabled 显式开启 block/halt 熔断（默认关闭：只引导不阻断）
	HardStopEnabled bool
	// OnSignal 护栏信号回调（供宿主与顾问订阅；在循环协程同步调用，不得阻塞）。
	// nil = 只落日志
	OnSignal func(Signal)
}

// SignalKind 护栏信号类别
type SignalKind string

// 护栏信号类别
const (
	SignalExactFailure    SignalKind = "exact_failure"     // 同工具同参数连续失败
	SignalSameToolFailure SignalKind = "same_tool_failure" // 同工具任意参数连续失败
	SignalNoProgress      SignalKind = "no_progress"       // 幂等工具同调用同结果重复
	SignalIdenticalStreak SignalKind = "identical_streak"  // 连续同调用同结果连击
	SignalNoOutput        SignalKind = "no_output"         // 全局无实质产出
	SignalMaxTurns        SignalKind = "max_turns"         // 达到最大工具轮次上限
)

// Signal 护栏触发的信号：检测到了什么、采取了什么动作。advisor 订阅它做观测，
// 不重复实现检测。
type Signal struct {
	Kind   SignalKind // 信号类别
	Tool   string     // 涉及的工具（全局无产出为空）
	Count  int        // 触发时的连续计数
	Action string     // 实际采取的动作：warn / block / halt / notice
	Detail string     // 人类可读说明
}

// warnPrefix 工具结果尾部引导文本的前缀
const warnPrefix = "[loop notice: "

// streakEntry 幂等空转的单键状态
type streakEntry struct {
	hash  string // 最近一次同参数调用的结果指纹
	count int    // 连续相同结果计数
}

// guardrailController 护栏控制器；状态 run 级（随 loopConfig 创建、run 结束销毁），
// 仅在循环协程访问，无锁。
type guardrailController struct {
	maxTurns   int             // 单次运行工具轮次上限；0 = 不限制
	idempotent map[string]bool // 幂等工具集合（已解析默认值）
	mutating   map[string]bool // 变更工具集合（优先于 idempotent）
	repeatable map[string]bool // 豁免空转检测的轮询类工具集合
	warnings   bool            // 是否注入 warn 引导
	hardStop   bool            // 是否允许 block/halt
	onSignal   func(Signal)    // 信号回调
	logger     *slog.Logger    // 注入日志

	turnCount       int                     // 本次运行已执行的工具轮次数
	exactFailure    map[string]int          // 调用键 → 连续失败数
	sameToolFailure map[string]int          // 工具名 → 连续失败数
	noProgress      map[string]*streakEntry // 调用键 → 幂等空转状态
	streakKey       string                  // 连击的当前指纹（工具+参数+结果）
	streakCount     int                     // 连击计数
	noOutputStreak  int                     // 连续无实质产出轮数
	noOutputHalted  bool                    // 全局无产出已硬停过一次，再次无产出直接终止
	maxTurnsFired   bool                    // maxTurns 信号只发一次
	notices         []string                // 待注入下一请求的全局提醒
}

// newGuardrailController 创建控制器；opts 为 nil 返回 nil（不启用）
func newGuardrailController(opts *GuardrailsOptions, logger *slog.Logger) *guardrailController {
	if opts == nil {
		return nil
	}
	idempotent := opts.IdempotentTools
	if idempotent == nil {
		idempotent = DefaultIdempotentTools
	}
	mutating := opts.MutatingTools
	if mutating == nil {
		mutating = DefaultMutatingTools
	}
	return &guardrailController{
		maxTurns:        opts.MaxTurns,
		idempotent:      idempotent,
		mutating:        mutating,
		repeatable:      opts.RepeatableTools,
		warnings:        !opts.DisableWarnings,
		hardStop:        opts.HardStopEnabled,
		onSignal:        opts.OnSignal,
		logger:          logger,
		exactFailure:    map[string]int{},
		sameToolFailure: map[string]int{},
		noProgress:      map[string]*streakEntry{},
	}
}

// checkMaxTurns 工具批次执行前检查是否超过工具轮次上限；超限返回原因文本
func (g *guardrailController) checkMaxTurns() string {
	if g == nil || g.maxTurns <= 0 || g.turnCount < g.maxTurns {
		return ""
	}
	if !g.maxTurnsFired {
		g.maxTurnsFired = true
		g.emit(Signal{
			Kind:   SignalMaxTurns,
			Count:  g.turnCount,
			Action: "halt",
			Detail: fmt.Sprintf("reached max tool turns limit (%d)", g.maxTurns),
		})
	}
	return fmt.Sprintf("stopped by loop guardrails: reached the maximum of %d tool turns for this run. Summarize what has been completed and stop.", g.maxTurns)
}

// recordToolTurn 记录完成一轮工具调用（并行多工具仍算 1 轮）
func (g *guardrailController) recordToolTurn() {
	if g == nil {
		return
	}
	g.turnCount++
}

// isIdempotent 报告工具是否为幂等（只读）；mutating 显式优先生效
func (g *guardrailController) isIdempotent(name string) bool {
	return g.idempotent[name] && !g.mutating[name]
}

// isRepeatable 报告是否豁免空转检测（显式集合或轮询后缀）
func (g *guardrailController) isRepeatable(name string) bool {
	return g.repeatable[name] || isPollingTool(name)
}

// beforeTool 工具执行前的熔断预检：同参数失败、同工具失败、幂等空转达到阈值
// 且 HardStopEnabled 时拦截本次调用。返回非空 reason 即拦截。
func (g *guardrailController) beforeTool(name string, args map[string]any) string {
	if g == nil || !g.hardStop {
		return ""
	}
	key := callKey(name, args)
	if n := g.sameToolFailure[name]; n >= defaultSameToolHalt {
		g.emit(Signal{
			Kind: SignalSameToolFailure, Tool: name, Count: n, Action: "halt",
			Detail: fmt.Sprintf("%s halted after %d consecutive failures", name, n),
		})
		return fmt.Sprintf("blocked by loop guardrails: %s has failed %d times in a row; change the strategy instead of retrying", name, n)
	}
	if n := g.exactFailure[key]; n >= defaultExactFailureBlock {
		g.emit(Signal{
			Kind: SignalExactFailure, Tool: name, Count: n, Action: "block",
			Detail: fmt.Sprintf("%s blocked after %d identical failures", name, n),
		})
		return fmt.Sprintf("blocked by loop guardrails: %s has failed %d times in a row with identical arguments; change the approach instead of retrying", name, n)
	}
	if g.isIdempotent(name) && !g.isRepeatable(name) {
		if e := g.noProgress[key]; e != nil && e.count >= defaultNoProgressBlock {
			g.emit(Signal{
				Kind: SignalNoProgress, Tool: name, Count: e.count, Action: "block",
				Detail: fmt.Sprintf("%s blocked after %d identical no-progress calls", name, e.count),
			})
			return fmt.Sprintf("blocked by loop guardrails: %s returned the same result for %d identical calls in a row; do something different", name, e.count)
		}
	}
	return ""
}

// observe 工具执行后的计数与引导：更新检测计数，按需在结果副本尾部追加 warn 文本。
// 拦截统一走 beforeTool 预检（下一次同调用会被拦），这里只计数与引导。
func (g *guardrailController) observe(f finalizedToolCall) finalizedToolCall {
	if g == nil {
		return f
	}
	name := f.toolCall.ToolName
	key := callKey(name, f.resultArgs())
	resultText := resultTextOf(f.result)
	resultHash := fingerprint(resultText)

	if f.isError {
		g.exactFailure[key]++
		g.sameToolFailure[name]++
		if n := g.exactFailure[key]; n >= defaultExactFailureWarn {
			f = g.appendWarn(f, Signal{
				Kind: SignalExactFailure, Tool: name, Count: n, Action: g.warnAction(defaultExactFailureBlock, n),
				Detail: fmt.Sprintf("%s failed %d times in a row with identical arguments", name, n),
			}, fmt.Sprintf("%s has failed %d times in a row with identical arguments; stop retrying the same call and change the approach or report the blocker.", name, n))
		}
		if n := g.sameToolFailure[name]; n >= defaultSameToolWarn {
			f = g.appendWarn(f, Signal{
				Kind: SignalSameToolFailure, Tool: name, Count: n, Action: g.warnAction(defaultSameToolHalt, n),
				Detail: fmt.Sprintf("%s failed %d times in a row", name, n),
			}, fmt.Sprintf("%s has failed %d times in a row. Reflect on the failures and change strategy instead of retrying.", name, n))
		}
		return f
	}

	// 成功：重置失败计数
	g.exactFailure[key] = 0
	g.sameToolFailure[name] = 0

	// 幂等空转：幂等工具同调用同结果；轮询类豁免
	if g.isIdempotent(name) && !g.isRepeatable(name) {
		e := g.noProgress[key]
		if e != nil && e.hash == resultHash {
			e.count++
		} else {
			g.noProgress[key] = &streakEntry{hash: resultHash, count: 1}
			e = g.noProgress[key]
		}
		if n := e.count; n >= defaultNoProgressWarn {
			f = g.appendWarn(f, Signal{
				Kind: SignalNoProgress, Tool: name, Count: n, Action: g.warnAction(defaultNoProgressBlock, n),
				Detail: fmt.Sprintf("%s returned the same result for %d identical calls", name, n),
			}, fmt.Sprintf("%s returned the same result for the %dth identical call; repeating it is not making progress, do something different.", name, n))
		}
	}

	// 同调用连击：任意非轮询工具，同参数同结果连续出现（抓变更类工具的空转）
	if !g.isRepeatable(name) {
		streak := key + "|" + resultHash
		if g.streakKey == streak {
			g.streakCount++
		} else {
			g.streakKey = streak
			g.streakCount = 1
		}
		if g.streakCount >= defaultIdenticalNotice {
			n := g.streakCount
			g.streakCount = 0 // 重新武装：再连击 defaultIdenticalNotice 次才再次提醒
			f = g.appendWarn(f, Signal{
				Kind: SignalIdenticalStreak, Tool: name, Count: n, Action: "notice",
				Detail: fmt.Sprintf("%d consecutive calls repeated the same tool, arguments and result", n),
			}, fmt.Sprintf("the last %d calls repeated the same tool with the same arguments and the same result. Break the loop: change the approach, or summarize what you have and stop.", n))
		}
	}
	return f
}

// afterAssistant 每轮采样结束后统计实质产出（只在模型继续调工具时计空转）：
// 连续低文本产出轮触发全局无产出检测。返回 (haltReason, terminate)：
// HardStopEnabled 时返回非空 haltReason 以阻断本轮工具调用，连续两次硬停则 terminate=true。
func (g *guardrailController) afterAssistant(m *ai.Message, hasToolCalls bool) (string, bool) {
	if g == nil || m == nil || m.StopReason == ai.StopReasonError || m.StopReason == ai.StopReasonAborted {
		return "", false
	}
	if !hasToolCalls {
		g.noOutputStreak = 0
		g.noOutputHalted = false
		return "", false
	}
	tokens := ai.EstimateTextTokens(m.Text())
	if tokens >= defaultNoOutputMinTokens {
		g.noOutputStreak = 0
		g.noOutputHalted = false
		return "", false
	}
	g.noOutputStreak++
	if g.noOutputStreak < defaultNoOutputStreak {
		return "", false
	}
	n := g.noOutputStreak
	g.noOutputStreak = 0 // 重新武装
	if g.hardStop {
		g.emit(Signal{
			Kind: SignalNoOutput, Count: n, Action: "halt",
			Detail: fmt.Sprintf("%d consecutive tool turns carried almost no substantive output", n),
		})
		terminate := g.noOutputHalted
		g.noOutputHalted = true
		return fmt.Sprintf("stopped by loop guardrails: the last %d tool turns carried almost no substantive output. Reassess the plan, change tools, or summarize your findings and stop.", n), terminate
	}
	g.emit(Signal{
		Kind: SignalNoOutput, Count: n, Action: "notice",
		Detail: fmt.Sprintf("%d consecutive tool turns carried almost no substantive output", n),
	})
	if g.warnings {
		g.notices = append(g.notices, fmt.Sprintf(
			"the last %d tool turns carried almost no substantive output. If you are stuck, reassess the plan; if the task is done, report the result instead of continuing.", n))
	}
	return "", false
}

// takeNotices 取走待注入的全局提醒（追加在请求末尾，不写回转录、不 emit）
func (g *guardrailController) takeNotices() []*ai.Message {
	if g == nil || len(g.notices) == 0 {
		return nil
	}
	out := make([]*ai.Message, 0, len(g.notices))
	for _, n := range g.notices {
		out = append(out, ai.NewUserTextMessage(warnPrefix+n+"]"))
	}
	g.notices = nil
	return out
}

// appendWarn 在工具结果副本尾部追加引导文本并发射信号；warnings 关闭时只发信号。
// 拷贝 AgentToolResult 与 Content 切片，避免与并发读事件监听者发生数据竞争。
func (g *guardrailController) appendWarn(f finalizedToolCall, sig Signal, text string) finalizedToolCall {
	g.emit(sig)
	if !g.warnings {
		return f
	}
	var res AgentToolResult
	if f.result != nil {
		res = *f.result
	}
	content := make([]ai.ContentBlock, len(res.Content)+1)
	copy(content, res.Content)
	content[len(res.Content)] = ai.TextBlock(warnPrefix + text + "]")
	res.Content = content
	f.result = &res
	return f
}

// warnAction 根据是否允许熔断与当前计数返回实际动作描述
func (g *guardrailController) warnAction(blockAt, count int) string {
	if g.hardStop && count >= blockAt {
		return "block"
	}
	if g.warnings {
		return "warn"
	}
	return "observe"
}

// emit 发射信号并落日志
func (g *guardrailController) emit(sig Signal) {
	g.logger.Warn("agent guardrail signal", "kind", sig.Kind, "tool", sig.Tool, "count", sig.Count, "action", sig.Action)
	if g.onSignal != nil {
		g.onSignal(sig)
	}
}

// isPollingTool 报告是否轮询类工具（后缀豁免）
func isPollingTool(name string) bool {
	for _, s := range pollingToolSuffixes {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}

// callKey 生成调用的规范键（工具名 + 排序后的参数 JSON）
func callKey(name string, args map[string]any) string {
	data, err := json.Marshal(args)
	if err != nil {
		data = []byte(fmt.Sprintf("%v", args))
	}
	return name + "\x00" + string(data)
}

// resultArgs 从 finalized 调用还原规范化参数；非法参数按原始串参与指纹
func (f finalizedToolCall) resultArgs() map[string]any {
	if f.toolCall.Arguments != nil {
		return f.toolCall.Arguments
	}
	return map[string]any{"raw": f.toolCall.RawArgs}
}

// resultTextOf 渲染工具结果的文本用于指纹
func resultTextOf(r *AgentToolResult) string {
	if r == nil {
		return ""
	}
	var b strings.Builder
	for _, c := range r.Content {
		if c.Type == ai.ContentTypeText {
			b.WriteString(c.Text)
		}
	}
	return b.String()
}

// fingerprint 结果文本指纹（截断到 16 个十六进制字符足够区分）
func fingerprint(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])[:16]
}

// ClassifyTool 返回工具是否只读（幂等）：幂等集合命中且不在变更集合 = 只读，
// 其余（含未知工具）= 变更。guardrails 与 advisor 共用这一份分类，不各自发明。
func ClassifyTool(name string, idempotent, mutating map[string]bool) bool {
	if idempotent == nil {
		idempotent = DefaultIdempotentTools
	}
	if mutating == nil {
		mutating = DefaultMutatingTools
	}
	return idempotent[name] && !mutating[name]
}
