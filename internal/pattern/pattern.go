// Package pattern 提供简单的 glob 匹配（`*` 任意序列、`?` 单字符），供权限与
// MCP 审批共用；两个可选组件因此互不依赖。
package pattern

// Match reports whether the glob pattern matches s. `*` matches any run
// sequence (including slashes and spaces), `?` matches a single rune.
func Match(pattern, s string) bool {
	return matchAt(pattern, s, 0, 0)
}

func matchAt(p, s string, pIdx, si int) bool {
	for pIdx < len(p) {
		switch p[pIdx] {
		case '*':
			// Collapse consecutive stars, then try consuming 0..n runes.
			for pIdx < len(p) && p[pIdx] == '*' {
				pIdx++
			}
			if pIdx == len(p) {
				return true
			}
			for i := si; i <= len(s); i++ {
				if matchAt(p, s, pIdx, i) {
					return true
				}
			}
			return false
		case '?':
			if si >= len(s) {
				return false
			}
			pIdx++
			si++
		default:
			if si >= len(s) || p[pIdx] != s[si] {
				return false
			}
			pIdx++
			si++
		}
	}
	return si == len(s)
}
