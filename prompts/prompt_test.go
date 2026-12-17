package prompts

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/Cheivin/agentkit/loop/agent"
)

func TestBuildSystemPrompt(t *testing.T) {
	projectCtx := "# AGENTS\nAlways use tabs.\n"

	prompt := BuildSystemPrompt(SystemPromptOptions{
		Tools: []*agent.AgentTool{{
			Name: "read", Label: "Read", Description: "Read a file",
		}},
		ProjectContext: projectCtx,
		Cwd:            "/tmp/proj",
	})
	if !strings.Contains(prompt, "agent harness") {
		t.Errorf("missing default template: %q", prompt)
	}
	if !strings.Contains(prompt, "Operating rules") || !strings.Contains(prompt, "Lead with the outcome") {
		t.Errorf("missing harness operating guide: %q", prompt)
	}
	if !strings.Contains(prompt, "Available tools:") || !strings.Contains(prompt, "- read:") {
		t.Errorf("missing tools list: %q", prompt)
	}
	if !strings.Contains(prompt, "<project_context>") || !strings.Contains(prompt, "Always use tabs") {
		t.Errorf("missing project context: %q", prompt)
	}
	if !strings.Contains(prompt, "Current working directory: /tmp/proj") {
		t.Errorf("missing cwd: %q", prompt)
	}
	if !strings.Contains(prompt, "Platform:") {
		t.Errorf("missing platform line: %q", prompt)
	}
	if !strings.Contains(prompt, "Current date: ") {
		t.Errorf("missing current date: %q", prompt)
	}
}

// TestProductName 产品名进默认模板；缺省为中性文案。
func TestProductName(t *testing.T) {
	with := BuildSystemPrompt(SystemPromptOptions{Product: "doge", Cwd: "/tmp"})
	if !strings.Contains(with, "operating inside doge") {
		t.Fatalf("product name missing: %q", with[:200])
	}
	neutral := BuildSystemPrompt(SystemPromptOptions{Cwd: "/tmp"})
	if strings.Contains(neutral, "doge") {
		t.Fatalf("neutral prompt should not name a product: %q", neutral[:200])
	}
}

func TestCustomSystemPrompt(t *testing.T) {
	prompt := BuildSystemPrompt(SystemPromptOptions{
		CustomPrompt: "You are my private assistant.",
		Cwd:          "/tmp",
	})
	if !strings.Contains(prompt, "private assistant") {
		t.Errorf("custom prompt missing: %q", prompt)
	}
	if strings.Contains(prompt, "Available tools:") {
		t.Errorf("default tool list should be omitted for custom prompts: %q", prompt)
	}
}

func TestLoadProjectContext(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte("project rules"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := LoadProjectContext(dir); !strings.Contains(got, "project rules") {
		t.Errorf("project context = %q", got)
	}
	if got := LoadProjectContext(t.TempDir()); got != "" {
		t.Errorf("empty dir context = %q", got)
	}
}

func TestExpandPromptTemplate(t *testing.T) {
	tmpl := PromptTemplate{Content: "Fix $1 with $@ and ${2:-default} and ${@:2}"}
	got := ExpandPromptTemplate(tmpl, "alpha beta gamma")
	if got != "Fix alpha with alpha beta gamma and beta and beta gamma" {
		t.Errorf("expand = %q", got)
	}
	got = ExpandPromptTemplate(PromptTemplate{Content: "no args: ${1:-fallback}"}, "")
	if got != "no args: fallback" {
		t.Errorf("default arg = %q", got)
	}
}

// TestBuildSystemPromptConcurrentLabel 并发组装读取共享工具即可：不得原地
// 改写传入的 AgentTool.Label（否则对宿主共享对象构成 data race）。
func TestBuildSystemPromptConcurrentLabel(t *testing.T) {
	tool := &agent.AgentTool{Name: "read", Description: "Read a file"}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			BuildSystemPrompt(SystemPromptOptions{
				Tools: []*agent.AgentTool{tool},
				Cwd:   "/tmp",
			})
		}()
	}
	wg.Wait()
	if tool.Label != "" {
		t.Fatalf("BuildSystemPrompt mutated tool label: %q", tool.Label)
	}
}

// TestGlobalContextLayering 全局指令块存在且排在项目上下文之前（全局管
// "我是谁、在什么环境"，项目可覆盖细节约定）
func TestGlobalContextLayering(t *testing.T) {
	prompt := BuildSystemPrompt(SystemPromptOptions{
		GlobalContext:  "# 全局人设\n中文回复，谨慎删除。",
		ProjectContext: "# 项目约定\n用 tab 缩进。",
		Cwd:            "/tmp/proj",
	})
	if !strings.Contains(prompt, "<user_instructions>") || !strings.Contains(prompt, "全局人设") {
		t.Errorf("missing global context: %q", prompt)
	}
	if strings.Index(prompt, "<user_instructions>") > strings.Index(prompt, "<project_context>") {
		t.Errorf("global context must precede project context")
	}
}

// TestBuildSystemPromptCodingToggles 验证文件工具提示只在挂了文件工具时
// 注入，且 CodeDiscipline 默认关闭、显式开启才输出代码纪律段。
func TestBuildSystemPromptCodingToggles(t *testing.T) {
	customOnly := []*agent.AgentTool{{Name: "weather", Description: "Check weather"}}
	p1 := BuildSystemPrompt(SystemPromptOptions{Tools: customOnly, Cwd: "/tmp"})
	if strings.Contains(p1, "Prefer a dedicated tool") {
		t.Fatalf("non-file tools should not inject file-tool rule: %q", p1)
	}
	if strings.Contains(p1, "## Code discipline") {
		t.Fatalf("CodeDiscipline=false should omit code discipline section: %q", p1)
	}

	fileTools := []*agent.AgentTool{{Name: "read", Description: "Read a file"}}
	p2 := BuildSystemPrompt(SystemPromptOptions{Tools: fileTools, Cwd: "/tmp", CodeDiscipline: true})
	if !strings.Contains(p2, "Prefer a dedicated tool") {
		t.Fatalf("file tools should inject file-tool rule: %q", p2)
	}
	if !strings.Contains(p2, "## Code discipline") {
		t.Fatalf("CodeDiscipline=true should include code discipline section: %q", p2)
	}
}

// TestDedicatedToolRuleOnlyNamesMountedTools 守则只提实际挂载的工具，不点名缺失的搜索工具
func TestDedicatedToolRuleOnlyNamesMountedTools(t *testing.T) {
	p := BuildSystemPrompt(SystemPromptOptions{
		Tools: []*agent.AgentTool{
			{Name: "read", Description: "Read a file"},
			{Name: "write", Description: "Write a file"},
			{Name: "edit", Description: "Edit a file"},
		},
		Cwd: "/tmp",
	})
	if !strings.Contains(p, "use read, write and edit instead of cat/sed/heredocs") {
		t.Fatalf("missing mounted file tool rule: %q", p)
	}
	_, rule, ok := strings.Cut(p, "Prefer a dedicated tool")
	if !ok {
		t.Fatalf("missing dedicated tool rule: %q", p)
	}
	rule, _, _ = strings.Cut(rule, "\n")
	if strings.Contains(rule, "grep") || strings.Contains(rule, "find") || strings.Contains(rule, " ls ") {
		t.Fatalf("rule names unmounted tools: %q", rule)
	}
}

// TestLoadPromptTemplatesBareFrontmatter 内容恰为 --- 时不得越界
func TestLoadPromptTemplatesBareFrontmatter(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "demo.md"), []byte("---"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := LoadPromptTemplates(dir)
	if len(got) != 1 || got[0].Content != "---" {
		t.Fatalf("templates = %+v", got)
	}
}
