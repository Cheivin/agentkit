package tools

import (
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestReadToolWaitsForPathWriteLock（P1-9 回归）：read 与 write/edit 持同一把
// 同路径锁——并发读写不再可能读到半截文件。撤掉 ReadTool 的 withPathLock，
// 本测试必失败（read 立即返回，不等待持锁方释放）。
func TestReadToolWaitsForPathWriteLock(t *testing.T) {
	dir := tmpDir(t)
	path := filepath.Join(dir, "f.txt")
	writeFile(t, path, "hello")
	ops := LocalOperations()

	// 后台先持锁 60ms 模拟一次写入；read 必须等它释放后才能返回
	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		_ = ops.withPathLock(path, func() error {
			time.Sleep(60 * time.Millisecond)
			return nil
		})
	}()
	time.Sleep(20 * time.Millisecond) // 确认后台已持锁

	start := time.Now()
	res := runTool(t, ReadTool(ops), map[string]any{"path": path})
	waited := time.Since(start)
	<-holderDone

	if strings.Contains(res.Content[0].Text, "read:") {
		t.Fatalf("read failed while waiting for the lock: %s", res.Content[0].Text)
	}
	if !strings.Contains(res.Content[0].Text, "hello") {
		t.Fatalf("unexpected content: %q", res.Content[0].Text)
	}
	if waited < 20*time.Millisecond {
		t.Fatalf("read did not wait for the per-path lock (waited %s)", waited)
	}
}
