package advisor

import (
	"sync"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

// CostEntry 单次成功审阅的基础费用（未乘币种/峰谷倍率），带审阅时间供宿主回放
type CostEntry struct {
	Timestamp int64   `json:"timestamp"` // 审阅发起时间（Unix 毫秒）
	Cost      float64 `json:"cost"`      // 按模型基础单价计算的费用
}

// Stats 顾问用量独立统计，不与主模型混算。字段显式 camelCase tag：该结构可经
// /api/status 下发给 UI，默认 PascalCase 会让前端读不到值
type Stats struct {
	Calls       int         `json:"calls"`       // 咨询次数（含失败）
	Failures    int         `json:"failures"`    // 失败次数（含超时与打断）
	InputFresh  int         `json:"inputFresh"`  // 不含缓存的输入 token
	Output      int         `json:"output"`      // 输出 token
	CacheRead   int         `json:"cacheRead"`   // 缓存命中 token
	CacheWrite  int         `json:"cacheWrite"`  // 缓存写入 token
	TotalTokens int         `json:"totalTokens"` // 总 token
	Cost        float64     `json:"cost"`        // 按顾问模型基础单价累计的费用
	DurationMs  int64       `json:"durationMs"`  // 累计耗时（毫秒）
	Costs       []CostEntry `json:"-"`           // 逐次审阅计费记录（供宿主按币种/峰谷倍率回放）
}

// stats 顾问用量累加器
type stats struct {
	mu       sync.Mutex
	s        Stats
	duration time.Duration
}

// record 记一次成功咨询
func (c *stats) record(r *Review, cost ai.ModelCost) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.s.Calls++
	c.duration += r.Duration
	if r.Usage == nil {
		return
	}
	u := *r.Usage
	c.s.InputFresh += freshInput(u)
	c.s.Output += u.Output
	c.s.CacheRead += u.CacheRead
	c.s.CacheWrite += u.CacheWrite
	c.s.TotalTokens += u.TotalTokens
	base := ai.CalculateCost(u, cost).Total
	c.s.Cost += base
	ts := r.Timestamp
	if ts == 0 {
		ts = time.Now().UnixMilli()
	}
	c.s.Costs = append(c.s.Costs, CostEntry{Timestamp: ts, Cost: base})
}

// recordFailure 记一次失败咨询
func (c *stats) recordFailure(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.s.Calls++
	c.s.Failures++
	c.duration += d
}

// snapshot 返回统计快照
func (c *stats) snapshot() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := c.s
	out.DurationMs = c.duration.Milliseconds()
	if len(c.s.Costs) > 0 {
		out.Costs = append([]CostEntry(nil), c.s.Costs...)
	}
	return out
}

// freshInput 扣除缓存命中与缓存写入后的输入 token
func freshInput(u ai.Usage) int {
	fresh := u.Input - u.CacheRead - u.CacheWrite
	if fresh < 0 {
		return 0
	}
	return fresh
}
