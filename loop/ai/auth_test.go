package ai

import (
	"strings"
	"testing"
)

func TestEnvKeysForAliases(t *testing.T) {
	cases := map[string][]string{
		"doubao":  {"DOUBAO_API_KEY", "ARK_API_KEY"},
		"gemini":  {"GEMINI_API_KEY", "GOOGLE_API_KEY"},
		"minimax": {"MINIMAX_API_KEY"},
		"openai":  {"OPENAI_API_KEY"},
	}
	for id, want := range cases {
		got := EnvKeysFor(id)
		if len(got) != len(want) {
			t.Fatalf("%s env keys = %v, want %v", id, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s env keys = %v, want %v", id, got, want)
			}
		}
	}
	// 返回副本：改快照不影响解析用的内部表
	keys := EnvKeysFor("doubao")
	keys[0] = "MUTATED"
	if got := EnvKeysFor("doubao"); got[0] != "DOUBAO_API_KEY" {
		t.Fatalf("EnvKeysFor leaked internal slice: %v", got)
	}
}

func TestResolveAPIKeyAliases(t *testing.T) {
	t.Setenv("ARK_API_KEY", "ark-key")
	t.Setenv("DOUBAO_API_KEY", "")
	t.Setenv("GOOGLE_API_KEY", "google-key")
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("MINIMAX_API_KEY", "mm-key")

	for provider, want := range map[string]string{
		"doubao":  "ark-key",
		"gemini":  "google-key",
		"minimax": "mm-key",
	} {
		model := &Model{Provider: provider}
		if got := ResolveAPIKey(model, nil, nil); got != want {
			t.Fatalf("ResolveAPIKey(%s) = %q, want %q", provider, got, want)
		}
	}
}

func TestMissingAPIKeyErrorIncludesAliases(t *testing.T) {
	err := MissingAPIKeyError(&Model{Provider: "doubao"})
	msg := err.Error()
	if !strings.Contains(msg, "DOUBAO_API_KEY") || !strings.Contains(msg, "ARK_API_KEY") {
		t.Fatalf("missing env guidance: %q", msg)
	}
	if !strings.HasSuffix(msg, ".") {
		t.Fatalf("message should end with a sentence period: %q", msg)
	}
}
