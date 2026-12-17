package advisor

import (
	"testing"
	"time"

	"github.com/Cheivin/agentkit/loop/ai"
)

func TestStatsRecordKeepsTimestampCostAndDurationMs(t *testing.T) {
	var acc stats
	cost := ai.ModelCost{Input: 2, Output: 8}
	acc.record(&Review{
		Timestamp: 1700000000123,
		Duration:  300 * time.Millisecond,
		Usage:     &ai.Usage{Input: 1_000_000, Output: 1_000_000, TotalTokens: 2_000_000},
	}, cost)
	acc.recordFailure(700 * time.Millisecond)

	s := acc.snapshot()
	if s.Calls != 2 || s.Failures != 1 {
		t.Fatalf("calls/failures = %+v", s)
	}
	if s.DurationMs != 1000 {
		t.Fatalf("durationMs = %d, want 1000", s.DurationMs)
	}
	if s.Cost != 10 || len(s.Costs) != 1 {
		t.Fatalf("cost/costs = %v/%+v", s.Cost, s.Costs)
	}
	e := s.Costs[0]
	if e.Timestamp != 1700000000123 || e.Cost != 10 {
		t.Fatalf("cost entry = %+v", e)
	}
	// 快照的 Costs 是独立副本
	s.Costs[0].Cost = 999
	if got := acc.snapshot().Costs[0].Cost; got != 10 {
		t.Fatalf("snapshot leaked Costs slice: %v", got)
	}
	// 缺失时间戳时兜底为当前时间，不倒挂 0
	acc.record(&Review{Duration: time.Millisecond, Usage: &ai.Usage{}}, cost)
	last := acc.snapshot().Costs[1]
	if last.Timestamp <= 0 {
		t.Fatalf("zero timestamp not filled: %+v", last)
	}
}
