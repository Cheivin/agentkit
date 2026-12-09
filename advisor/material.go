package advisor

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// Material 组装送审材料；宿主在此注入地面真值（改动台账、命令输出）。
type Material func(ctx context.Context, ac *agent.AgentContext) (msgs []*ai.Message, notes []string)

const (
	// maxToolResultChars 单条工具结果送审的字符上限
	maxToolResultChars = 4000
	// maxMaterialImages 单次送审附带的图片上限
	maxMaterialImages = 8
	// minMaterialBudget 窗口过小时的兜底预算，避免材料被裁成空
	minMaterialBudget = 4000
	// imageTokenEstimate 单张图片的 token 估算，与 ai 的启发式一致
	imageTokenEstimate = 1200
	// charsPerToken 与 ai 的估算口径一致
	charsPerToken = 4
)

// segment 渲染后的一条转录片段
type segment struct {
	text   string            // 渲染文本
	tokens int               // 估算 token
	images []ai.ContentBlock // 附带的图片块
}

// DefaultMaterial 返回按顾问窗口裁剪的默认材料：主系统提示 + 转录逐条消息。
// 材料是**多条消息**——每条转录片段一条消息，片段文本是纯渲染函数，同一条
// 转录消息在不同咨询里逐字节一致，供应商的前缀缓存因此可以复用历史部分
// （实测单次评审内多轮请求即可命中；省略信息只进 notes，不进消息序列，
// 避免省略边界随转录增长移动而打断前缀）。被省略的部分必须出现在 notes
// 里，避免顾问把"没看到"误判成"没做"。
func DefaultMaterial(model *ai.Model, reserveTokens int) Material {
	supportsImages := model != nil && model.SupportsImages()
	budget := 0 // 0 表示不裁剪
	if model != nil && model.ContextWindow > 0 {
		budget = model.ContextWindow - reserveTokens
		if budget < minMaterialBudget {
			budget = minMaterialBudget
		}
	}
	return func(_ context.Context, ac *agent.AgentContext) ([]*ai.Message, []string) {
		if ac == nil {
			return nil, nil
		}
		notes := []string{"the working model's private reasoning is not included"}

		sysPrompt := ac.SystemPrompt
		if budget > 0 && ai.EstimateTextTokens(sysPrompt) > budget/2 {
			sysPrompt = truncateToTokens(sysPrompt, budget/2)
			notes = append(notes, "the main system prompt was truncated to fit the advisor window")
		}

		segs := renderSegments(ac.Messages, supportsImages)
		kept, omitted, omittedTokens := selectSegments(segs, budget)
		if omitted > 0 {
			notes = append(notes, fmt.Sprintf(
				"%d earlier messages (~%d tokens) were omitted to fit the advisor window; the first message and the most recent ones are kept in full",
				omitted, omittedTokens))
		}
		// 首段（初始请求）保持原样保留，超预算时不截断但必须让顾问知道
		if budget > 0 && len(kept) > 0 && kept[0].tokens > budget {
			notes = append(notes, fmt.Sprintf(
				"the first message alone is ~%d tokens and exceeds the advisor window budget (%d); it was kept whole, so the material may be over budget",
				kept[0].tokens, budget))
		}

		// 多消息装配：系统提示一条 + 每个转录片段一条（RoleUser，渲染文本）。
		// 图片随各自消息走，全局上限（collectImages 已计）内的保留。
		var out []*ai.Message
		if sysPrompt != "" {
			out = append(out, userMaterialMsg("<main_system_prompt>\n"+sysPrompt+"\n</main_system_prompt>"))
		}
		quota := maxMaterialImages
		for _, s := range kept {
			blocks := []ai.ContentBlock{ai.TextBlock(s.text)}
			for len(s.images) > 0 && quota > 0 {
				blocks = append(blocks, s.images[0])
				s.images = s.images[1:]
				quota--
			}
			dropped := len(s.images)
			if dropped > 0 {
				notes = append(notes, fmt.Sprintf("%d images were omitted", dropped))
			}
			out = append(out, &ai.Message{Role: ai.RoleUser, Content: blocks})
		}
		return out, notes
	}
}

// userMaterialMsg 构造一条材料消息（时间戳不取当前时间：材料消息的内容必须
// 只依赖其对应的转录片段，跨咨询逐字节一致才有前缀缓存）
func userMaterialMsg(text string) *ai.Message {
	return &ai.Message{Role: ai.RoleUser, Content: []ai.ContentBlock{ai.TextBlock(text)}}
}

// renderSegments 把转录渲染成文本片段：工具结果截断，思考块不送审，
// 图片只在顾问模型支持时附带。渲染成文本而非原样转发消息，是因为顾问请求
// 不带工具定义，供应商会拒绝或误读裸露的 toolCall / toolResult 块。
func renderSegments(messages []*ai.Message, withImages bool) []segment {
	out := make([]segment, 0, len(messages))
	for _, m := range messages {
		if m == nil {
			continue
		}
		var lines []string
		switch m.Role {
		case ai.RoleUser:
			if IsReviewMessage(m) {
				lines = append(lines, "ADVISOR REVIEW: "+m.Text())
			} else {
				lines = append(lines, "USER: "+m.Text())
			}
		case ai.RoleAssistant:
			if t := m.Text(); t != "" {
				lines = append(lines, "ASSISTANT: "+t)
			}
			for _, c := range m.Blocks() {
				if c.Type == ai.ContentTypeToolCall {
					lines = append(lines, "TOOL CALL: "+c.ToolName+" "+marshalArgs(c.Arguments))
				}
			}
		case ai.RoleToolResult:
			t := m.Text()
			if len(t) > maxToolResultChars {
				t = t[:maxToolResultChars] + "…(truncated)"
			}
			if m.IsError {
				lines = append(lines, "TOOL RESULT (error): "+t)
			} else {
				lines = append(lines, "TOOL RESULT: "+t)
			}
		default:
			continue
		}
		var images []ai.ContentBlock
		if withImages {
			for _, c := range m.Blocks() {
				if c.Type == ai.ContentTypeImage {
					images = append(images, c)
				}
			}
		}
		text := strings.Join(lines, "\n")
		if strings.TrimSpace(text) == "" && len(images) == 0 {
			continue
		}
		out = append(out, segment{
			text:   text,
			tokens: ai.EstimateTextTokens(text) + len(images)*imageTokenEstimate,
			images: images,
		})
	}
	return out
}

// selectSegments 缓存友好的裁剪：预算内全部保留（前缀完美复用）；超预算时
// 首条锚定（用户原始请求）+ 尾部窗口累积至多 2/3 预算（至少 1 条无条件保留），
// 中间整段省略。极端超预算时与"首尾保留"等价；省略信息只进 notes。
func selectSegments(segs []segment, budget int) (kept []segment, omitted int, omittedTokens int) {
	if len(segs) == 0 {
		return nil, 0, 0
	}
	if budget <= 0 {
		return segs, 0, 0
	}
	total := 0
	for _, s := range segs {
		total += s.tokens
	}
	if total <= budget {
		return segs, 0, 0
	}
	tailBudget := budget * 2 / 3
	tailStart := len(segs) - 1
	used := 0
	for i := len(segs) - 1; i >= 1; i-- {
		// 最后一条无条件保留；其余按窗口预算回收
		if used > 0 && used+segs[i].tokens > tailBudget {
			break
		}
		used += segs[i].tokens
		tailStart = i
	}
	kept = append(kept, segs[0])
	kept = append(kept, segs[tailStart:]...)
	for _, s := range segs[1:tailStart] {
		omitted++
		omittedTokens += s.tokens
	}
	return kept, omitted, omittedTokens
}

// truncateToTokens 按估算口径把文本截断到 token 上限
func truncateToTokens(s string, maxTokens int) string {
	if maxTokens <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= maxTokens*charsPerToken {
		return s
	}
	return string(r[:maxTokens*charsPerToken]) + "…(truncated)"
}

// marshalArgs 渲染工具调用参数
func marshalArgs(args map[string]any) string {
	data, err := json.Marshal(args)
	if err != nil {
		return "{}"
	}
	return string(data)
}
