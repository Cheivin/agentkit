// Package fake 提供离线的 StreamFn：不访问网络，直接返回一段文本。
package fake

import (
	"strings"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// Stream 返回一个总是回复 reply 的假流函数。
func Stream(reply string) agent.StreamFn {
	return func(model *ai.Model, ctx *ai.Context, opts *ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			m := ai.NewAssistantMessage(model.API, model.Provider, model.ID)
			m.StopReason = ai.StopReasonStop
			m.Content = []ai.ContentBlock{ai.TextBlock(reply)}
			s.End(m)
		}()
		return s
	}
}

// LastAssistantText 返回对话里最后一条助手文本（示例输出用）。
func LastAssistantText(msgs []*ai.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			return strings.TrimSpace(msgs[i].Text())
		}
	}
	return ""
}
