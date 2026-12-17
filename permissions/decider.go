package permissions

import (
	"encoding/json"
	"github.com/Cheivin/agentkit/logging"
	"log/slog"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// CheckContext describes the tool call being checked.
type CheckContext struct {
	ToolName string
	// Args are the validated tool arguments.
	Args map[string]any
	// Cwd is the session working directory (for path guards).
	Cwd string
}

// AskRequest describes a permission prompt for the user.
type AskRequest struct {
	Kind     string `json:"kind"`     // "tool" or "bash"
	ToolName string `json:"toolName"` // tool name (for "tool" and "bash" kinds)
	Command  string `json:"command"`  // normalized command (kind "bash")
	Path     string `json:"path"`     // target path (path guard)
	Reason   string `json:"reason"`   // human-readable rule description
	Cwd      string `json:"cwd"`      // session working directory (context for approvers)

	// 可选成员上下文（团队子成员审批时由宿主填充；零值兼容旧客户端）
	MemberID        string `json:"memberId,omitempty"`        // 发起询问的成员 id
	SessionID       string `json:"sessionId,omitempty"`       // 发起询问的会话 id
	Source          string `json:"source,omitempty"`          // 来源（team:<memberId> 等）
	RiskLevel       string `json:"riskLevel,omitempty"`       // 风险级别（readOnly/projectLocal/system/network/unknown）
	SideEffectScope string `json:"sideEffectScope,omitempty"` // 副作用范围（shell/workspace/tool）
	RuleID          string `json:"ruleId,omitempty"`          // 命中的规则标识
}

// AskResponse is the user's answer to an AskRequest.
type AskResponse struct {
	AllowOnce   bool `json:"allowOnce"`   // allow this single call
	AllowAlways bool `json:"allowAlways"` // allow for the rest of the session
	Deny        bool `json:"deny"`
}

// AskHandler resolves "ask" decisions. The interactive TUI implements it
// with a confirmation prompt; headless modes may deny unconditionally.
type AskHandler interface {
	Ask(req AskRequest) (AskResponse, error)
}

// Approver evaluates a command's risk in unattended mode. It is typically
// implemented by an LLM-based gate; nil means no approval available.
type Approver interface {
	// Approve returns whether the command may run and a reason.
	Approve(req AskRequest) (bool, string, error)
}

// Decider evaluates tool calls against a policy. Decisions are cached for
// "allow always" answers within a session.
type Decider struct {
	policyPtr atomic.Pointer[Policy]
	cwd       string
	logger    *slog.Logger

	mu            sync.RWMutex
	ask           AskHandler
	approver      Approver
	allowedAlways map[string]bool
}

// NewDecider builds a decider. ask may be nil: ask decisions then default
// to deny. SetAskHandler can install a handler later (e.g. once the TUI
// is running).
func NewDecider(policy *Policy, cwd string, ask AskHandler, loggers ...*slog.Logger) *Decider {
	if policy == nil {
		policy = &Policy{}
	}
	var logger *slog.Logger
	if len(loggers) > 0 {
		logger = loggers[0]
	}
	d := &Decider{cwd: cwd, ask: ask, allowedAlways: map[string]bool{}, logger: logging.OrDiscard(logger)}
	d.policyPtr.Store(policy)
	return d
}

// SetPolicy swaps the policy in place (e.g. after reloading permission.json).
// Decide 在入口取一次策略快照：单次判定内自洽；跨判定可能混用新旧策略，
// 需要严格一致语义的宿主应在判定间隙完成热换。
func (d *Decider) SetPolicy(policy *Policy) {
	if policy == nil {
		policy = &Policy{}
	}
	d.policyPtr.Store(policy)
}

// policy returns the current policy.
func (d *Decider) policy() *Policy {
	return d.policyPtr.Load()
}

// SetAskHandler installs or replaces the ask handler (thread-safe).
func (d *Decider) SetAskHandler(ask AskHandler) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.ask = ask
}

// SetCwd rebinds the working directory used by the path guard (e.g. after a
// session switch to a different working directory).
func (d *Decider) SetCwd(cwd string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.cwd = cwd
}

// cwdSnapshot 读取当前工作目录，与 SetCwd 互斥
func (d *Decider) cwdSnapshot() string {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.cwd
}

// SetAskHandler installs or replaces the interactive ask handler; a nil
// handler keeps decisions unattended (risk-classified autoDecide).

// AskHandlerInstalled reports whether an interactive ask handler is set —
// unattended sessions (e.g. remote-task forks) must have none, or their asks
// would block on a human who is only observing.
func (d *Decider) AskHandlerInstalled() bool {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.ask != nil
}

// SetApprover installs or replaces the unattended LLM approver.
func (d *Decider) SetApprover(a Approver) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.approver = a
}

// Decide returns the decision for a tool call plus a human-readable reason.
// 策略在入口取一次快照：判定期间 SetPolicy 热换不影响本次判定的自洽。
func (d *Decider) Decide(ctx CheckContext) (Decision, string) {
	p := d.policy()
	// Bash commands are matched against the bash rule set (and the
	// built-in high-risk library).
	if ctx.ToolName == "bash" {
		return d.decideBash(p, commandArg(ctx.Args))
	}

	// Path guard: read/write/edit-family tools targeting outside cwd.
	if dd := d.decidePathGuard(p, ctx); dd != Allow {
		return dd, "target outside working directory"
	}

	// Tool rules by name. Path-scoped rules ("write:/home/alice/project/*")
	// match the RESOLVED target path — the same resolution the path guard
	// and the executor apply — so raw relative input or ".." traversal
	// cannot dodge a deny rule that matches the real location. Only a
	// matched rule decides here; an unmatched pass-through falls to the
	// default-policy fallback below.
	target := pathArg(ctx.Args)
	if target != "" {
		resolved, err := resolvePath(d.cwdSnapshot(), target)
		if err != nil {
			return Deny, "invalid target path"
		}
		target = resolved
	}
	if dd, reason, matched := d.decideTool(p, ctx.ToolName, target); matched {
		return dd, reason
	}

	// No rule hit: the tools fallback from the default policy decides
	// (empty means allow, so policy files without the setting are
	// unaffected).
	return defaultDecision(p.DefaultPolicy.Tools), ""
}

// decideBash evaluates a normalized shell command.
func (d *Decider) decideBash(p *Policy, cmd string) (Decision, string) {
	cmd = normalizeCommand(cmd)
	if cmd == "" {
		return Deny, "empty command"
	}

	// Whole-command builtins first: `curl * | sh` is dangerous as a unit
	// even though its two sides are individually safe. 前缀执行器剥离后的
	// 等效命令一并参与匹配，env/nohup 包装不能绕过硬拒与软内建。
	stripped := stripPrefixRunners(cmd)
	for _, r := range builtinRules {
		if MatchPattern(r.pattern, cmd) || (stripped != cmd && MatchPattern(r.pattern, stripped)) {
			if r.hard {
				return Deny, "high-risk command: " + r.pattern
			}
			// Soft builtins may be overridden by an explicit user rule on
			// the whole command (checked next).
			return d.applySoftBuiltin(p, cmd, r.pattern)
		}
	}

	// Semantic rm detection on the whole command: a hard deny that no
	// user rule can override. 剥离后的命令同样过语义检测。
	if destructiveRm(cmd) || (stripped != cmd && destructiveRm(stripped)) {
		return Deny, "high-risk command: destructive recursive delete"
	}

	// Whole-command user rules keep their pattern semantics.
	if dd, rule := matchBashRules(p.Bash, cmd); dd != "" {
		return dd, "bash rule: " + rule
	}

	// Split into logical segments so `ls ; rm -rf /` and `a && b | c`
	// cannot smuggle a high-risk command past the rules: every segment is
	// evaluated independently and the strictest outcome wins.
	segments := splitSegments(cmd)
	if len(segments) > 1 {
		strictest := Allow
		reason := ""
		for _, seg := range segments {
			dd, why := d.evaluateSegment(p, seg, 0)
			if moreRestrictive(dd, strictest) {
				strictest = dd
				reason = why
			}
			if strictest == Deny {
				return Deny, reason
			}
		}
		return strictest, reason
	}
	return d.evaluateSegment(p, cmd, 0)
}

// applySoftBuiltin denies a whole-command soft builtin match unless a
// global-tier user rule allows the command; project-tier rules may only
// tighten a global rule, never the built-in deny baseline itself.
func (d *Decider) applySoftBuiltin(p *Policy, cmd, pattern string) (Decision, string) {
	gDec, gPat := matchBashRules(bashRulesOfTier(p.Bash, tierGlobal), cmd)
	if gDec == "" {
		// 项目层规则不得放宽软内建基线
		return Deny, "high-risk command: " + pattern
	}
	if pDec, pPat := matchBashRules(bashRulesOfTier(p.Bash, tierProject), cmd); pDec != "" && moreRestrictive(pDec, gDec) {
		return pDec, "bash rule: " + pPat
	}
	return gDec, "bash rule: " + gPat
}

// bashRulesOfTier 过滤出指定来源层级的 bash 规则；非全局层级一律按项目层归组
func bashRulesOfTier(rules []BashRule, tier int) []BashRule {
	out := make([]BashRule, 0, len(rules))
	for _, r := range rules {
		rt := r.Tier
		if rt != tierGlobal {
			rt = tierProject
		}
		if rt == tier {
			out = append(out, r)
		}
	}
	return out
}

// evaluateSegment applies the rule chain to one command segment, unwrapping
// shell wrappers (sh -c, eval, …) recursively up to a depth limit.
func (d *Decider) evaluateSegment(p *Policy, cmd string, depth int) (Decision, string) {
	if depth >= 4 {
		return Deny, "shell wrapper nesting too deep"
	}
	// Semantic rm detection: denies destructive recursive deletes
	// regardless of flag/path spelling, for every segment.
	if destructiveRm(cmd) {
		return Deny, "high-risk command: destructive recursive delete"
	}
	// Unwrap shell wrappers so sh -c "rm -rf /" is checked as rm -rf /.
	if inner, ok := unwrapShell(cmd); ok {
		return d.evaluateSegment(p, normalizeCommand(inner), depth+1)
	}

	// 剥离前缀执行器：env/nohup/timeout 等包装下的命令继续走完整判定链
	if inner, ok := unwrapPrefixRunner(cmd); ok {
		return d.evaluateSegment(p, normalizeCommand(inner), depth+1)
	}

	// Hard-deny builtins can never be overridden.
	for _, r := range builtinRules {
		if r.hard && MatchPattern(r.pattern, cmd) {
			return Deny, "high-risk command: " + r.pattern
		}
	}

	// User rules, most specific first. A match wins regardless of the
	// built-in soft rules, so the user can explicitly allow e.g. a
	// specific curl|sh command.
	if dd, rule := matchBashRules(p.Bash, cmd); dd != "" {
		return dd, "bash rule: " + rule
	}

	// Soft builtins deny by default (segment level).
	for _, r := range builtinRules {
		if !r.hard && MatchPattern(r.pattern, cmd) {
			return Deny, "high-risk command: " + r.pattern
		}
	}

	// Home-subdirectory recursive deletes (rm -rf ~/x) are destructive but
	// user-scoped: ask for confirmation rather than silently denying. When
	// no one is around, autoDecide falls back to denying them.
	if destructiveRmAsk(cmd) {
		return Ask, "recursive delete in home directory"
	}

	return defaultDecision(p.DefaultPolicy.Bash), ""
}

// moreRestrictive orders decisions: deny is strictest, then ask, then
// allow.
func moreRestrictive(a, b Decision) bool {
	rank := func(d Decision) int {
		switch d {
		case Deny:
			return 2
		case Ask:
			return 1
		}
		return 0
	}
	return rank(a) > rank(b)
}

// matchBashRules finds the strictest matching rule: the longest pattern
// wins within each source tier (ties keep configuration order), then the
// strictest decision wins across tiers (deny > ask > allow), so project
// rules can tighten but never loosen global ones. An empty decision is
// treated as no match.
func matchBashRules(rules []BashRule, cmd string) (Decision, string) {
	bestPat := [2]string{}
	bestDec := [2]Decision{}
	for _, r := range rules {
		if r.Decision == "" || !MatchPattern(r.Pattern, cmd) {
			continue
		}
		tier := r.Tier
		if tier != tierGlobal {
			tier = tierProject // 非法层级一律按项目层归组
		}
		if bestPat[tier] == "" || len(r.Pattern) > len(bestPat[tier]) {
			bestPat[tier] = r.Pattern
			bestDec[tier] = Decision(r.Decision)
		}
	}
	dec, pat := Decision(""), ""
	for i, d := range bestDec {
		if d == "" {
			continue
		}
		if dec == "" || moreRestrictive(d, dec) {
			dec, pat = d, bestPat[i]
		}
	}
	return dec, pat
}

// decideTool checks tool-name rules. Path-scoped tool rules
// ("write:/home/alice/project/*") match the tool's RESOLVED target path
// (the caller resolves it against the session cwd, same as the path guard),
// not the session cwd and not the raw argument string. The bool result
// tells a matched rule from a pass-through, so the caller can fall back to
// the default policy only on the latter.
func (d *Decider) decideTool(p *Policy, toolName string, targetPath string) (Decision, string, bool) {
	if p.Tools == nil {
		return Allow, "", false
	}
	if v, ok := p.Tools[toolName]; ok {
		return Decision(v), "tool rule: " + toolName, true
	}
	// Deterministic ordering: keys sorted so identical matches are stable.
	keys := make([]string, 0, len(p.Tools))
	for k := range p.Tools {
		if idx := strings.IndexByte(k, ':'); idx > 0 && k[:idx] == toolName {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	for _, k := range keys {
		idx := strings.IndexByte(k, ':')
		if targetPath != "" && MatchPattern(k[idx+1:], targetPath) {
			return Decision(p.Tools[k]), "tool rule: " + k, true
		}
	}
	return Allow, "", false
}

// decidePathGuard applies the external-directory guard for path tools.
// 无人值守策略（UnattendedPolicy）可带 allowlist： uploads 暂存区这类
// 指定目录在 deny 之下仍可访问（远端任务下发的文件落在这里）。
func (d *Decider) decidePathGuard(p *Policy, ctx CheckContext) Decision {
	if p.Special.ExternalDirectory == "" {
		return Allow
	}
	if !pathTool(ctx.ToolName) {
		return Allow
	}
	path := pathArg(ctx.Args)
	if path == "" {
		return Allow
	}
	// 两次读 cwd 必须同值：中途 SetCwd 会让路径判定自相矛盾
	cwd := d.cwdSnapshot()
	abs, err := resolvePath(cwd, path)
	if err != nil {
		return Deny
	}
	if withinDir(cwd, abs) {
		return Allow
	}
	decision := Decision(p.Special.ExternalDirectory)
	if decision != Deny {
		return decision
	}
	for _, dir := range p.UnattendedAllowDirs {
		if withinDir(dir, abs) {
			return Allow
		}
	}
	return Deny
}

// pathTool reports whether the tool takes a file path argument.
func pathTool(toolName string) bool {
	switch toolName {
	case "read", "write", "edit", "grep", "find", "ls":
		return true
	}
	return false
}

// pathArg extracts the primary path argument. "pattern" is excluded: it
// is a regex for grep, not a filesystem path.
func pathArg(args map[string]any) string {
	for _, key := range []string{"path", "dir"} {
		if v, ok := args[key].(string); ok && v != "" {
			return v
		}
	}
	return ""
}

// resolvePath makes target absolute relative to cwd and cleans it, so
// "../.." traversal and "src/x.go" are judged against the real location.
func resolvePath(cwd, target string) (string, error) {
	if !filepath.IsAbs(target) {
		target = filepath.Join(cwd, target)
	}
	return filepath.Abs(target)
}

// withinDir reports whether target is inside dir. Both are absolute and
// cleaned by callers, so "../" traversal cannot pass the prefix check.
func withinDir(dir, target string) bool {
	dir = strings.TrimSuffix(dir, "/")
	target = strings.TrimSuffix(target, "/")
	if target == dir {
		return true
	}
	return strings.HasPrefix(target, dir+"/")
}

// commandArg extracts the bash command from tool arguments.
func commandArg(args map[string]any) string {
	if v, ok := args["command"].(string); ok {
		return v
	}
	return ""
}

// defaultDecision resolves an empty default to allow.
func defaultDecision(v string) Decision {
	if v == "" || v == string(Allow) {
		return Allow
	}
	return Decision(v)
}

// resolveAsk handles an "ask" decision via the AskHandler. Without a
// handler (headless) the call is denied. 第三个返回值表示用户选择了
// "本次会话总是允许"，由调用方以含具体目标的缓存键记录（见 allowAlwaysKey）。
func (d *Decider) resolveAsk(req AskRequest) (Decision, string, bool) {
	d.mu.RLock()
	ask := d.ask
	d.mu.RUnlock()
	if ask == nil {
		// Unattended mode: risk-classified automatic decision (with LLM
		// approval for high-risk commands when configured).
		allowed, reason := d.autoDecide(req)
		if allowed {
			d.logger.Info("perm ask auto-allowed (unattended)", "subject", askSubject(req))
		} else {
			d.logger.Info("perm ask auto-denied (unattended)", "subject", askSubject(req), "reason", reason)
		}
		if allowed {
			return Allow, "", false
		}
		return Deny, reason, false
	}
	d.logger.Info("perm ask waiting", "subject", askSubject(req))
	resp, err := ask.Ask(req)
	if err != nil {
		d.logger.Warn("perm ask prompt failed", "subject", askSubject(req), "err", err)
		return Deny, "permission prompt failed: " + err.Error(), false
	}
	if resp.Deny {
		d.logger.Info("perm ask denied by user", "subject", askSubject(req))
		return Deny, "denied by user", false
	}
	d.logger.Info("perm ask allowed by user", "subject", askSubject(req), "always", resp.AllowAlways)
	return Allow, "", resp.AllowAlways
}

// askSubject renders the checked command/tool for one log line, bounded so a
// huge command cannot flood the log.
func askSubject(req AskRequest) string {
	subject := req.ToolName
	switch {
	case req.Command != "":
		subject += " " + req.Command
	case req.Path != "":
		subject += " " + req.Path
	}
	if len(subject) > 120 {
		subject = subject[:120] + "…"
	}
	return subject
}

// Check evaluates a tool call and resolves ask decisions to a final
// allow/deny, returning the block reason for denials.
func (d *Decider) Check(ctx CheckContext) (allowed bool, reason string) {
	decision, why := d.Decide(ctx)
	switch decision {
	case Allow:
		d.logger.Debug("perm allow", "tool", ctx.ToolName, "subject", askSubject(AskRequest{ToolName: ctx.ToolName, Command: commandArg(ctx.Args), Path: pathArg(ctx.Args)}), "args", shortArgs(ctx.Args))
		return true, ""
	case Deny:
		d.logger.Warn("perm deny", "tool", ctx.ToolName, "subject", askSubject(AskRequest{ToolName: ctx.ToolName, Command: commandArg(ctx.Args), Path: pathArg(ctx.Args)}), "reason", why)
		return false, why
	case Ask:
		return d.resolveAskResult(ctx, why)
	}
	return false, "unknown decision"
}

// allowAlwaysKey 生成 allow-always 缓存键。同一个判定原因可能覆盖多个具体
// 目标（如"目标在工作目录之外"对应任意路径、"高风险命令"对应任意命令），
// 键必须含具体命令/路径，否则对一个目标的放行会静默放行之后的所有目标。
func (d *Decider) allowAlwaysKey(ctx CheckContext, why string) string {
	if ctx.ToolName == "bash" {
		return "bash|" + normalizeCommand(commandArg(ctx.Args)) + "|" + why
	}
	if p := pathArg(ctx.Args); p != "" {
		return ctx.ToolName + "|" + p + "|" + why
	}
	return ctx.ToolName + "|" + why
}

func (d *Decider) resolveAskResult(ctx CheckContext, why string) (bool, string) {
	// allow-always cache（键含具体命令/路径，见 allowAlwaysKey）。
	key := d.allowAlwaysKey(ctx, why)
	d.mu.RLock()
	always := d.allowedAlways[key]
	d.mu.RUnlock()
	if always {
		return true, ""
	}
	req := AskRequest{Reason: why, ToolName: ctx.ToolName, Cwd: ctx.Cwd}
	if ctx.ToolName == "bash" {
		req.Kind = "bash"
		req.Command = normalizeCommand(commandArg(ctx.Args))
		req.RiskLevel = classifyRisk(stripPrefixRunners(req.Command)).String()
		req.SideEffectScope = "shell"
	} else {
		req.Kind = "tool"
		req.Path = pathArg(ctx.Args)
		req.RiskLevel = RiskReadOnly.String()
		req.SideEffectScope = sideEffectScopeOf(ctx.ToolName)
	}
	if strings.HasPrefix(why, "bash rule:") {
		req.RuleID = strings.TrimSpace(strings.TrimPrefix(why, "bash rule:"))
	}
	decision, reason, alwaysNew := d.resolveAsk(req)
	if decision == Allow {
		if alwaysNew {
			d.mu.Lock()
			d.allowedAlways[key] = true
			d.mu.Unlock()
		}
		return true, ""
	}
	return false, reason
}

// autoDecide handles an ask decision when no human is available
// (headless mode): risk-classified automatic decisions, with optional LLM
// approval for high-risk commands. Extremely high-risk commands
// (built-in hard denies and humanOnly patterns) never reach this path.
func (d *Decider) autoDecide(req AskRequest) (bool, string) {
	if req.Kind != "bash" {
		// Tool-level ask: only the external-directory guard produces asks
		// here; default to deny in unattended mode unless the policy says
		// otherwise.
		if d.policy().Special.ExternalDirectory == "allow" {
			return true, ""
		}
		return false, "permission denied (unattended mode)"
	}
	cmd := req.Command
	stripped := stripPrefixRunners(cmd)
	// 风险分级看穿透前缀执行器后的真实命令，env curl 不再判为只读
	level := classifyRisk(stripped)

	// humanOnly patterns always require a human; denied unattended.
	// 包装前后的命令形态都参与匹配，humanOnly 不能被 env/nohup 绕过。
	for _, pattern := range d.policy().HumanOnly {
		if MatchPattern(pattern, cmd) || (stripped != cmd && MatchPattern(pattern, stripped)) {
			return false, "requires human approval: " + pattern
		}
	}

	switch level {
	case RiskReadOnly:
		return autoDecideLevel(d.policy().AutoDecide.ReadOnly, true), ""
	case RiskProjectLocal:
		return autoDecideLevel(d.policy().AutoDecide.ProjectLocal, false), ""
	case RiskSystem, RiskNetwork, RiskUnknown:
		// The system/network/unknown autoDecide values are honored here
		// too: "allow"/"deny" decide directly, anything else ("", "llm")
		// falls through to LLM approval when enabled (denied otherwise).
		switch cfg := autoDecideForLevel(d.policy(), level); cfg {
		case "allow":
			return true, ""
		case "deny":
			return false, "high-risk command denied by autoDecide policy (" + riskLevelName(level) + ")"
		}
		return d.approveHighRisk(req, level)
	}
	return false, "permission denied (unattended mode)"
}

// autoDecideForLevel returns the configured autoDecide value for a risk
// level.
func autoDecideForLevel(p *Policy, level RiskLevel) string {
	switch level {
	case RiskSystem:
		return p.AutoDecide.System
	case RiskNetwork:
		return p.AutoDecide.Network
	default: // RiskUnknown and anything else
		return p.AutoDecide.Unknown
	}
}

// riskLevelName returns the config key name for a risk level.
func riskLevelName(level RiskLevel) string {
	switch level {
	case RiskSystem:
		return "system"
	case RiskNetwork:
		return "network"
	case RiskUnknown:
		return "unknown"
	}
	return "unknown"
}

// autoDecideLevel resolves a configured level decision; readOnly defaults
// to allow, everything else to deny.
func autoDecideLevel(cfg string, readOnlyDefault bool) bool {
	switch cfg {
	case "allow":
		return true
	case "deny":
		return false
	case "llm":
		return true // handled before this helper for high-risk levels
	}
	return readOnlyDefault
}

// approveHighRisk sends system/network/unknown commands to the LLM
// approver when enabled; otherwise denies.
func (d *Decider) approveHighRisk(req AskRequest, level RiskLevel) (bool, string) {
	if !d.policy().LLMApproval.Enabled {
		return false, "permission denied (unattended; enable llmApproval for high-risk commands)"
	}
	d.mu.RLock()
	approver := d.approver
	d.mu.RUnlock()
	if approver == nil {
		return false, "LLM approval enabled but no approver configured"
	}
	req.Reason = "high-risk command (" + level.String() + ")"
	allowed, reason, err := approver.Approve(req)
	if err != nil {
		return false, "LLM approval failed: " + err.Error()
	}
	if !allowed {
		return false, "LLM approval denied: " + reason
	}
	return true, ""
}

// sideEffectScopeOf 工具名映射副作用范围
func sideEffectScopeOf(toolName string) string {
	switch toolName {
	case "write", "edit", "code":
		return "workspace"
	}
	return "tool"
}

// shortArgs bounds a permission log's argument dump.
func shortArgs(args map[string]any) string {
	if len(args) == 0 {
		return ""
	}
	data, _ := json.Marshal(args)
	if len(data) > 160 {
		return string(data[:160]) + "…"
	}
	return string(data)
}
