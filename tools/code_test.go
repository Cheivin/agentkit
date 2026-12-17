package tools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeCaller implements the tool bridge without permissions.
func fakeCaller(name string, args map[string]any) (string, bool, error) {
	switch name {
	case "bash":
		cmd, _ := args["command"].(string)
		if strings.Contains(cmd, "rm -rf /") {
			return "Permission denied: high-risk command", true, nil
		}
		return "bash-ok: " + cmd, false, nil
	case "read":
		p, _ := args["path"].(string)
		return "read-ok: " + p, false, nil
	case "write":
		content, _ := args["content"].(string)
		return fmt.Sprintf("write-ok: %d", len(content)), false, nil
	}
	return "unknown tool: " + name, true, nil
}

func TestCodeToolJS(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t1", map[string]any{
		"language": "js",
		"script": `
const tools = require('./doge_tools');
(async () => {
  const r1 = await tools.bash({command: 'ls'});
  const r2 = await tools.read({path: '/tmp/x'});
  console.log('RESULT:' + r1.output + '|' + r2.output);
})().catch(e => { console.error('ERR:' + e.message); process.exit(1); });
`,
		"timeout": float64(30),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	text := result.Content[0].Text
	if !strings.Contains(text, "RESULT:bash-ok: ls|read-ok: /tmp/x") {
		t.Errorf("js output = %q", text)
	}
}

func TestCodeToolPython(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t2", map[string]any{
		"language": "python",
		"script": `
import doge_tools
r1 = doge_tools.bash({'command': 'ls'})
r2 = doge_tools.read({'path': '/tmp/x'})
print('RESULT:' + r1['output'] + '|' + r2['output'])
`,
		"timeout": float64(30),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	text := result.Content[0].Text
	if !strings.Contains(text, "RESULT:bash-ok: ls|read-ok: /tmp/x") {
		t.Errorf("python output = %q", text)
	}
}

func TestCodeToolPermissionPassthrough(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t3", map[string]any{
		"language": "js",
		"script": `
const tools = require('./doge_tools');
(async () => {
  const r = await tools.bash({command: 'rm -rf /'});
  console.log('OUT:' + r.output + ' isError=' + r.isError);
})();
`,
		"timeout": float64(30),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	text := result.Content[0].Text
	if !strings.Contains(text, "Permission denied") || !strings.Contains(text, "isError=true") {
		t.Errorf("permission passthrough output = %q", text)
	}
}

func TestCodeToolTimeout(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}

	start := time.Now()
	tool := CodeTool(ops)
	result, err := tool.Execute("t4", map[string]any{
		"language": "js",
		"script":   `setTimeout(() => {}, 60000);`,
		"timeout":  float64(2),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Errorf("timeout took too long: %v", elapsed)
	}
	if !strings.Contains(result.Content[0].Text, "timed out") {
		t.Errorf("timeout message = %q", result.Content[0].Text)
	}
}

// TestCodeToolTimeoutWithLeakedChild 脚本留下的后台进程继承 stdout 管道：
// 超时必须杀掉整个进程组，否则 Wait 会一直等管道 EOF
func TestCodeToolTimeoutWithLeakedChild(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}

	start := time.Now()
	tool := CodeTool(ops)
	result, err := tool.Execute("t6", map[string]any{
		"language": "python",
		"script": `
import subprocess
subprocess.Popen(["sleep", "30"])
print("spawned")
`,
		"timeout": float64(2),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Fatalf("timeout took %v, want prompt return", elapsed)
	}
	if !strings.Contains(result.Content[0].Text, "timed out") {
		t.Fatalf("timeout message = %q", result.Content[0].Text)
	}
}

func TestCodeToolMissingRuntime(t *testing.T) {
	// Force a bogus runtime to verify the probe error path.
	t.Setenv("DOGE_CODE_RUNTIME", "definitely-not-a-runtime")
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t5", map[string]any{
		"language": "js",
		"script":   `console.log('x');`,
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if !strings.Contains(result.Content[0].Text, "DOGE_CODE_RUNTIME") {
		t.Errorf("missing runtime message = %q", result.Content[0].Text)
	}
}

func TestCodeToolWorkingDir(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "data.txt"), []byte("cwd-ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	ops := &Operations{
		CodeCaller: fakeCaller,
		EnvPrefix:  "DOGE",
		Abs: func(p string) (string, error) {
			if filepath.IsAbs(p) {
				return p, nil
			}
			return filepath.Join(dir, p), nil
		},
	}
	tool := CodeTool(ops)
	result, err := tool.Execute("t-cwd", map[string]any{
		"language": "js",
		"script":   `const fs = require('fs'); console.log(fs.readFileSync('data.txt', 'utf8'));`,
		"timeout":  float64(15),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got := strings.TrimSpace(result.Content[0].Text); got != "cwd-ok" {
		t.Fatalf("cwd output = %q, want cwd-ok", got)
	}
}

func TestCodeToolPythonKwargsAndAttributes(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t-kwargs", map[string]any{
		"language": "python",
		"script": "import doge_tools\n" +
			"r = doge_tools.read(path='/tmp/x')\n" +
			"print(r.output + '|' + r['output'] + '|' + str(r.isError))\n",
		"timeout": float64(15),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got := strings.TrimSpace(result.Content[0].Text); got != "read-ok: /tmp/x|read-ok: /tmp/x|False" {
		t.Fatalf("python kwargs output = %q", got)
	}
}

func TestCodeToolLargeArgument(t *testing.T) {
	ops := &Operations{CodeCaller: fakeCaller, EnvPrefix: "DOGE"}
	tool := CodeTool(ops)
	result, err := tool.Execute("t-big", map[string]any{
		"language": "js",
		"script": `const tools = require('./doge_tools');
(async () => {
  const r = await tools.write({path: '/tmp/big.txt', content: 'x'.repeat(100 * 1024)});
  console.log(r.output);
})().catch(e => { console.error(e.message); process.exit(1); });
`,
		"timeout": float64(8),
	}, context.Background(), nil)
	if err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got := strings.TrimSpace(result.Content[0].Text); got != "write-ok: 102400" {
		t.Fatalf("large arg output = %q", got)
	}
}

// TestSyncWriterConcurrent os/exec 用两条 goroutine 分别拷贝 stdout/stderr，
// cmd.Stdout/cmd.Stderr 指向同一 writer 时必须自行加锁（-race 下验证）
func TestSyncWriterConcurrent(t *testing.T) {
	var w syncWriter
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				if _, err := w.Write([]byte("x")); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	if got := w.String(); len(got) != 400 {
		t.Fatalf("len = %d, want 400", len(got))
	}
}
