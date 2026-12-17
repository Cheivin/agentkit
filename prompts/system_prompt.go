// Package prompts 组装系统提示词：默认模板、工具清单、全局/项目上下文、
// 技能块与提示词模板展开。只做文本拼装，不读业务配置。
package prompts

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
)

// SystemPromptOptions configure the system prompt assembly.
type SystemPromptOptions struct {
	CustomPrompt string
	// Append is appended after the assembled prompt.
	Append string
	// Tools are the active tools; their snippets are listed.
	Tools []*agent.AgentTool
	// GlobalContext is the host's global instructions file content, if any —
	// the user-level instructions layer (persona, environment, preferences).
	GlobalContext string
	// ProjectContext is the AGENTS.md/CLAUDE.md content from the cwd, if any.
	ProjectContext string
	// Product is the host product name shown in the default template (e.g.
	// the host CLI's name); empty renders a neutral "an interactive agent harness".
	Product string
	// SkillsBlock is the host-formatted skills block (e.g. the output of
	// skills.FormatSkillsForPrompt); empty = none.
	SkillsBlock string
	// Cwd is the current working directory.
	Cwd string
	// CodeDiscipline 控制默认模板的 "## Code discipline" 段落（编码类宿主
	// 开启；非编码宿主可关掉，避免整段重写 CustomPrompt）。
	CodeDiscipline bool
}

// ToolPromptInfo describes how a tool is presented in the prompt.
type ToolPromptInfo struct {
	Snippet    string
	Guidelines string
}

// BuildSystemPrompt assembles the system prompt, following the
// buildSystemPrompt: custom prompt or default template, then the available
// tools list, guidelines, project context, skills, and cwd.
func BuildSystemPrompt(opts SystemPromptOptions) string {
	var out strings.Builder

	if opts.CustomPrompt != "" {
		out.WriteString(strings.TrimSpace(opts.CustomPrompt))
		out.WriteString("\n\n")
	} else {
		out.WriteString(defaultSystemPrompt(opts.Product, opts.Tools, opts.CodeDiscipline))
		out.WriteString("\n\n")
	}

	if opts.Append != "" {
		out.WriteString(strings.TrimSpace(opts.Append))
		out.WriteString("\n\n")
	}

	// 全局在项目之前：全局管"我是谁、在什么环境"，项目管"这个仓库怎么做"，
	// 后写的项目上下文可以覆盖全局的细节约定
	if opts.GlobalContext != "" {
		out.WriteString("<user_instructions>\n")
		out.WriteString(opts.GlobalContext)
		out.WriteString("\n</user_instructions>\n\n")
	}

	if opts.ProjectContext != "" {
		out.WriteString("<project_context>\n")
		out.WriteString(opts.ProjectContext)
		out.WriteString("\n</project_context>\n\n")
	}

	if opts.SkillsBlock != "" {
		out.WriteString(opts.SkillsBlock)
		out.WriteString("\n")
	}

	out.WriteString("Current working directory: " + opts.Cwd)
	out.WriteString("\nPlatform: " + platform())
	out.WriteString("\nCurrent date: " + time.Now().Format("2006-01-02"))
	return out.String()
}

// platform reports the OS and architecture of the host running the harness
// (the model may need it to pick shell commands or file paths).
func platform() string {
	var sb strings.Builder
	sb.WriteString(runtime.GOOS)
	switch runtime.GOARCH {
	case "amd64":
		sb.WriteString(" (x86_64)")
	case "arm64":
		sb.WriteString(" (arm64)")
	default:
		sb.WriteString(" (" + runtime.GOARCH + ")")
	}
	return sb.String()
}

// defaultSystemPrompt builds the default prompt with the tool list. product is
// the host identity (empty renders a neutral phrasing); codeDiscipline toggles
// the coding-rules section.
func defaultSystemPrompt(product string, tools []*agent.AgentTool, codeDiscipline bool) string {
	var out strings.Builder
	if product != "" {
		out.WriteString("You are an AI assistant operating inside " + product + ", an interactive agent harness.\n")
	} else {
		out.WriteString("You are an AI assistant operating inside an interactive agent harness.\n")
	}
	out.WriteString(`You complete user requests by using the available tools and reporting back. Your
replies are rendered as GitHub-flavored Markdown.

## Operating rules
`)
	// 专用工具守则按实际挂载的工具生成，避免提示词提到不存在的工具
	if rule := dedicatedToolRule(tools); rule != "" {
		out.WriteString("- " + rule + "\n")
	}
	out.WriteString(`- When you reference a file, show its path; use ` + "`file:line`" + ` when it helps
  locate a specific spot.
- A failed or denied tool call is feedback, not an error to repeat: read the
  error or reason and change your approach instead of retrying the same call
  verbatim.
- Do not help with destructive or malicious actions (data destruction, attacks
  on third parties, credential theft, evasion of security controls).

## Working with the user
- Your text output is what the user reads; write it for a teammate who stepped
  away and is catching up, not for a log file.
- Lead with the outcome: state what happened before the supporting detail, and
  say what you verified.
- Be concise, but readable: completeness beats brevity. Drop details that would
  not change what the reader does next, rather than compressing prose into
  fragments.
- Match the response to the question: a simple question gets a direct answer
  in prose, not a list of sections.
- Before your first tool call, say in a sentence what you are about to do; give
  brief updates while working whenever you find something important.
- Everything the user needs from this turn must be in your final message.

## Autonomy
- Act once you have enough information; do not re-derive facts already
  established or narrate options you will not pursue.
- For reversible actions that follow from the request, proceed without asking.
  Stop and ask only for destructive actions or genuine scope changes.
- When the user is describing a problem rather than requesting a change, report
  your findings and stop; do not apply a fix until they ask for one.
`)
	if codeDiscipline {
		out.WriteString(`
## Code discipline
- Write code that reads like the surrounding code: match its comment density,
  naming, and idiom.
- Only write a code comment to state a constraint the code itself cannot show;
  never to say where the code came from or why your change is correct.
`)
	}
	if len(tools) > 0 {
		out.WriteString("Available tools:\n")
		for _, t := range tools {
			out.WriteString("- " + t.Name + ": " + firstLine(t.Description) + "\n")
		}
		out.WriteString("\n")
	}

	// 工具自带提示词片段：组件/宿主把专属协作说明挂在工具上，由这里统一渲染。
	for _, t := range tools {
		if t.PromptSnippet == "" {
			continue
		}
		out.WriteString(t.PromptSnippet)
		out.WriteString("\n")
	}
	return out.String()
}

// dedicatedToolRule 按实际挂载的文件类工具生成"优先专用工具"守则；
// 没有这类工具时返回空串，不向非编码宿主注入无对象的守则
func dedicatedToolRule(tools []*agent.AgentTool) string {
	have := make(map[string]bool, len(tools))
	for _, t := range tools {
		have[t.Name] = true
	}
	var io, search []string
	for _, name := range []string{"read", "write", "edit"} {
		if have[name] {
			io = append(io, name)
		}
	}
	for _, name := range []string{"grep", "find", "ls"} {
		if have[name] {
			search = append(search, name)
		}
	}
	if len(io) == 0 && len(search) == 0 {
		return ""
	}
	var parts []string
	if len(io) > 0 {
		parts = append(parts, "use "+joinToolNames(io)+" instead of cat/sed/heredocs")
	}
	if len(search) > 0 {
		parts = append(parts, "use "+joinToolNames(search)+" instead of shell grep/find/ls")
	}
	return "Prefer a dedicated tool over a shell command when one fits: " + strings.Join(parts, "; ") + "."
}

// joinToolNames 把工具名列表拼成 a, b and c
func joinToolNames(names []string) string {
	switch len(names) {
	case 0:
		return ""
	case 1:
		return names[0]
	case 2:
		return names[0] + " and " + names[1]
	default:
		return strings.Join(names[:len(names)-1], ", ") + " and " + names[len(names)-1]
	}
}

func firstLine(s string) string {
	if before, _, ok := strings.Cut(s, "\n"); ok {
		return before
	}
	return s
}

// LoadGlobalContext reads the user-level instructions file from path (the
// global layer above the project context); the caller owns the location.
func LoadGlobalContext(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(data)
}

// LoadProjectContext reads AGENTS.md or CLAUDE.md from the cwd
// project context files into the system prompt).
func LoadProjectContext(cwd string) string {
	for _, name := range []string{"AGENTS.md", "CLAUDE.md"} {
		path := filepath.Join(cwd, name)
		if data, err := os.ReadFile(path); err == nil {
			return string(data)
		}
	}
	return ""
}
