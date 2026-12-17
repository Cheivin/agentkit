package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuthStoreSnapshotAndAtomicWrite(t *testing.T) {
	path := filepath.Join(t.TempDir(), "agent", "auth.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"p1":{"type":"api_key","key":"k1"},"p2":{"type":"api_key","key":"k2"}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	s := LoadAuthStore(path)
	keys := s.Keys()
	if len(keys) != 2 || keys["p1"] != "k1" || keys["p2"] != "k2" {
		t.Fatalf("Keys snapshot = %v", keys)
	}
	// 快照是副本：改它不影响存储
	keys["p1"] = "changed"
	if k, _ := s.GetAPIKey("p1"); k != "k1" {
		t.Fatalf("Keys leaked internal map: %q", k)
	}

	if err := s.SetAPIKey("p3", "k3"); err != nil {
		t.Fatal(err)
	}
	assertPermAndNoTemp(t, path, 0o600)
	reloaded := LoadAuthStore(path)
	if got := reloaded.Keys(); len(got) != 3 || got["p3"] != "k3" || got["p1"] != "k1" {
		t.Fatalf("reloaded keys = %v", got)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]struct {
		Type string `json:"type"`
		Key  string `json:"key"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("auth.json invalid: %v", err)
	}
	if raw["p3"].Type != "api_key" || raw["p3"].Key != "k3" {
		t.Fatalf("persisted p3 = %+v", raw["p3"])
	}

	if err := reloaded.DeleteAPIKey("p1"); err != nil {
		t.Fatal(err)
	}
	assertPermAndNoTemp(t, path, 0o600)
	if _, ok := LoadAuthStore(path).GetAPIKey("p1"); ok {
		t.Fatal("p1 still present after delete")
	}
}

func assertPermAndNoTemp(t *testing.T, path string, want os.FileMode) {
	t.Helper()
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode().Perm() != want {
		t.Fatalf("%s perm = %o, want %o", filepath.Base(path), st.Mode().Perm(), want)
	}
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".agentkit-") {
			t.Fatalf("leftover temp file %s", e.Name())
		}
	}
}
