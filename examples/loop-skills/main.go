// 循环 + skills + prompts：加载技能、挂 skill 工具、组装带技能块的系统提示词。
package main

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/Cheivin/agentkit/examples/internal/fake"
	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
	"github.com/Cheivin/agentkit/prompts"
	"github.com/Cheivin/agentkit/skills"
)

func main() {
	dir, err := os.MkdirTemp("", "loop-skills-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	skillDir := filepath.Join(dir, "hello")
	if err := os.MkdirAll(skillDir, 0o755); err != nil {
		panic(err)
	}
	body := "---\nname: hello\ndescription: greet the user\n---\nSay hello warmly.\n"
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte(body), 0o644); err != nil {
		panic(err)
	}

	loaded := skills.LoadSkills(dir)
	tools := []*agent.AgentTool{skills.Tool(loaded)}
	a := agent.NewAgent(agent.AgentOptions{
		Model:        &ai.Model{ID: "fake", API: ai.APIOpenAICompletions, Provider: "demo"},
		StreamFn:     fake.Stream("loop-skills: composed with skills"),
		Tools:        tools,
		SystemPrompt: prompts.BuildSystemPrompt(prompts.SystemPromptOptions{Tools: tools, SkillsBlock: skills.FormatSkillsForPrompt(loaded), Cwd: dir}),
	})
	if err := a.Prompt("hi"); err != nil {
		panic(err)
	}
	a.WaitForIdle()
	fmt.Println("skills:", len(loaded), "tools:", len(tools))
	fmt.Println("prompt has skills block:", contains(a.State().SystemPrompt, "<available_skills>"))
	fmt.Println("reply:", fake.LastAssistantText(a.State().Messages))
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
