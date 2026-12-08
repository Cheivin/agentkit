// Package logging 统一 slog 的默认值：库组件在未注入 logger 时丢弃日志，
// 宿主通过选项传入自己的 *slog.Logger（如 logx.Default()）。
package logging

import (
	"log/slog"
)

// OrDiscard 返回 logger；nil 时返回丢弃全部日志的 logger。
func OrDiscard(l *slog.Logger) *slog.Logger {
	if l == nil {
		return slog.New(slog.DiscardHandler)
	}
	return l
}
