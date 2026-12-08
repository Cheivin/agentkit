package permissions

import (
	"strings"

	"github.com/Cheivin/agentkit/internal/pattern"
)

// MatchPattern reports whether the glob pattern matches s. `*` matches any
// run sequence (including slashes and spaces), `?` matches a single rune.
// Exported for callers that share the permission wildcard semantics.
func MatchPattern(patternStr, s string) bool {
	return pattern.Match(patternStr, s)
}

// normalizeCommand strips leading/trailing whitespace, collapses runs of
// whitespace, and normalizes newlines so rule patterns see a single-line
// command.
func normalizeCommand(cmd string) string {
	return strings.Join(strings.Fields(cmd), " ")
}
