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
// command. 换行被改写成命令分隔符：`echo hi\nrm -rf /` 折叠成单行后会伪装成
// 只读 echo 的参数，按分段符切开才能让后半段独立过完整判定链。
// 尾部换行产生的悬挂分隔符会被去掉。
func normalizeCommand(cmd string) string {
	if strings.ContainsAny(cmd, "\n\r") {
		cmd = strings.ReplaceAll(cmd, "\r\n", "\n")
		cmd = strings.ReplaceAll(cmd, "\r", "\n")
		cmd = strings.ReplaceAll(cmd, "\n", " ; ")
	}
	out := strings.Join(strings.Fields(cmd), " ")
	return strings.Trim(out, " ;")
}
