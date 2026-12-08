package skills

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testSkillDir(t *testing.T) (string, []Skill) {
	t.Helper()
	dir := t.TempDir()
	root := filepath.Join(dir, ".doge", "skills")
	os.MkdirAll(filepath.Join(root, "demo"), 0o755)
	os.WriteFile(filepath.Join(root, "demo", "SKILL.md"),
		[]byte("---\nname: demo\ndescription: A demo skill\n---\n# Demo\nDo the thing.\n"), 0o644)
	os.MkdirAll(filepath.Join(root, "secret"), 0o755)
	os.WriteFile(filepath.Join(root, "secret", "SKILL.md"),
		[]byte("---\nname: secret\ndescription: User-only skill\ndisable-model-invocation: true\n---\n# Secret\nUser only.\n"), 0o644)
	return dir, LoadSkills(root)
}

func TestResolveSkillBlocks(t *testing.T) {
	_, loaded := testSkillDir(t)
	byName := map[string]Skill{}
	for _, s := range loaded {
		byName[s.Name] = s
	}
	demo := byName["demo"]

	text := `I'll use the skill now: <skill name="demo" location="/whatever"/> ok?`
	got := ResolveSkillBlocks(text, loaded)
	if len(got) != 1 {
		t.Fatalf("resolved = %d blocks, want 1", len(got))
	}
	if !strings.Contains(got[0], "Do the thing.") {
		t.Errorf("block content missing skill body: %q", got[0])
	}
	if strings.Contains(got[0], "<skill name=") {
		t.Errorf("model-emitted form should not carry a re-triggering marker: %q", got[0])
	}

	// Duplicate blocks resolve once.
	dup := `<skill name="demo" location="a"/> then <skill name="demo" location="b"/>`
	if got := ResolveSkillBlocks(dup, loaded); len(got) != 1 {
		t.Errorf("dup blocks = %d, want 1", len(got))
	}

	// Unknown and disabled skills are skipped.
	mixed := `<skill name="nope" location="x"/> <skill name="secret" location="y"/>`
	if got := ResolveSkillBlocks(mixed, loaded); len(got) != 0 {
		t.Errorf("skipped blocks should resolve to none, got %d", len(got))
	}

	_ = demo // keep reference; ensures demo is loaded above
}

func TestSkillTool(t *testing.T) {
	_, loaded := testSkillDir(t)
	tool := Tool(loaded)

	res, err := tool.Execute("id", map[string]any{"name": "demo"}, nil, nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	text := res.Content[0].Text
	if !strings.Contains(text, "Do the thing.") || !strings.Contains(text, "Location: ") {
		t.Errorf("skill tool content = %q", text)
	}

	// Unknown skill.
	res, _ = tool.Execute("id", map[string]any{"name": "nope"}, nil, nil)
	if !strings.Contains(res.Content[0].Text, "Available skills") {
		t.Errorf("unknown skill error = %q", res.Content[0].Text)
	}

	// Disabled skills are not model-invocable.
	res, _ = tool.Execute("id", map[string]any{"name": "secret"}, nil, nil)
	if !strings.Contains(res.Content[0].Text, "not invocable by the model") {
		t.Errorf("disabled skill error = %q", res.Content[0].Text)
	}
}

// TestParseSkillBareFrontmatter 内容恰为 --- 时不得越界，按无 frontmatter 处理
func TestParseSkillBareFrontmatter(t *testing.T) {
	if _, ok := parseSkill("demo.md", []byte("---")); ok {
		t.Fatal("bare frontmatter should not parse as a skill")
	}
}

func TestFormatSkillsForPromptInstructions(t *testing.T) {
	_, loaded := testSkillDir(t)
	formatted := FormatSkillsForPrompt(loaded)
	if !strings.Contains(formatted, `call the "skill" tool`) {
		t.Errorf("prompt missing invocation instruction: %q", formatted)
	}
	if strings.Contains(formatted, "secret") {
		t.Errorf("disabled skill should not be advertised: %q", formatted)
	}
}

func TestExpandSkillCommandEmbedsContent(t *testing.T) {
	_, loaded := testSkillDir(t)
	expanded := ExpandSkillCommand(loaded, "/skill:demo make it pop")
	if !strings.Contains(expanded, `<skill name="demo"`) {
		t.Errorf("marker missing: %q", expanded)
	}
	if !strings.Contains(expanded, "Do the thing.") {
		t.Errorf("skill body missing: %q", expanded)
	}
	if !strings.Contains(expanded, "make it pop") {
		t.Errorf("args missing: %q", expanded)
	}
}

// TestAgentSessionSkillBlockInjection drives a full session where the model
// emits a <skill name location/> block; the harness must load the skill and
// deliver the content as a follow-up user message for the next turn.

func TestLoadSkills(t *testing.T) {
	dir := t.TempDir()
	os.MkdirAll(filepath.Join(dir, "my-skill"), 0o755)
	content := "---\nname: my-skill\ndescription: Does things\n---\n# Skill instructions\nDo X.\n"
	if err := os.WriteFile(filepath.Join(dir, "my-skill", "SKILL.md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	// A plain .md in the root is also a skill.
	os.WriteFile(filepath.Join(dir, "other.md"), []byte("---\ndescription: Another\n---\nDo Y.\n"), 0o644)
	// Invalid skill (no description) is dropped.
	os.WriteFile(filepath.Join(dir, "bad.md"), []byte("no frontmatter\n"), 0o644)

	loaded := LoadSkills(dir)
	if len(loaded) != 2 {
		t.Fatalf("skills = %d, want 2", len(loaded))
	}
	byName := map[string]Skill{}
	for _, s := range loaded {
		byName[s.Name] = s
	}
	if s, ok := byName["my-skill"]; !ok || !strings.Contains(s.Content, "Do X") || s.Description != "Does things" {
		t.Errorf("my-skill = %+v", byName["my-skill"])
	}
	if _, ok := byName["other"]; !ok {
		t.Errorf("other.md skill missing: %v", byName)
	}
	if _, ok := byName["bad"]; ok {
		t.Error("invalid skill should be dropped")
	}

	// Model-visible formatting.
	formatted := FormatSkillsForPrompt(loaded)
	if !strings.Contains(formatted, "<available_skills>") || !strings.Contains(formatted, "<skill><name>my-skill</name>") {
		t.Errorf("format = %q", formatted)
	}

	// Skill command expansion.
	expanded := ExpandSkillCommand(loaded, "/skill:my-skill do it now")
	if !strings.Contains(expanded, `<skill name="my-skill"`) || !strings.Contains(expanded, "do it now") {
		t.Errorf("expand = %q", expanded)
	}
	if got := ExpandSkillCommand(loaded, "/skill:nope x"); got != "/skill:nope x" {
		t.Errorf("unknown skill should pass through: %q", got)
	}
}

// TestLoadGlobalContext 全局指令文件读取（DOGE_CODING_AGENT_DIR 隔离），
