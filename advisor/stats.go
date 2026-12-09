package advisor

import (
	"sync"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

// Stats 顾问用量独立统计，不与主模型混算。字段显式 camelCase tag：该结构经
// /api/status 直接下发给 Web/桌面 UI，默认 PascalCase 会让前端读不到值
type Stats struct {
	Calls       int           `json:"calls"`       // 咨询次数（含失败）
	Failures    int           `json:"failures"`    // 失败次数（含超时与打断）
	InputFresh  int           `json:"inputFresh"`  // 不含缓存的输入 token
	Output      int           `json:"output"`      // 输出 token
	CacheRead   int           `json:"cacheRead"`   // 缓存命中 token
	CacheWrite  int           `json:"cacheWrite"`  // 缓存写入 token
	TotalTokens int           `json:"totalTokens"` // 总 token
	Cost        float64       `json:"cost"`        // 按顾问模型价目累计的费用
	Duration    time.Duration `json:"duration"`    // 累计耗时
}

// stats 顾问用量累加器
type stats struct {
	mu sync.Mutex
	s  Stats
}

// record 记一次成功咨询
func (c *stats) record(r *Review, cost ai.ModelCost) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.s.Calls++
	c.s.Duration += r.Duration
	if r.Usage == nil {
		return
	}
	u := *r.Usage
	c.s.InputFresh += freshInput(u)
	c.s.Output += u.Output
	c.s.CacheRead += u.CacheRead
	c.s.CacheWrite += u.CacheWrite
	c.s.TotalTokens += u.TotalTokens
	c.s.Cost += ai.CalculateCost(u, cost).Total
}

// recordFailure 记一次失败咨询
func (c *stats) recordFailure(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.s.Calls++
	c.s.Failures++
	c.s.Duration += d
}

// snapshot 返回统计快照
func (c *stats) snapshot() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.s
}

// freshInput 扣除缓存命中与缓存写入后的输入 token
func freshInput(u ai.Usage) int {
	fresh := u.Input - u.CacheRead - u.CacheWrite
	if fresh < 0 {
		return 0
	}
	return fresh
}
