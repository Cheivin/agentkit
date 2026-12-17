package tools

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/Cheivin/agentkit/loop/agent"
	"github.com/Cheivin/agentkit/loop/ai"
)

// CodeCaller executes a tool call made from inside a code script. It is
// registered by the coding layer, which applies the permission policy and
// runs the real tool implementation. It lives on the session's Operations so
// concurrent sessions never route script calls across each other's policies.
type CodeCaller func(name string, args map[string]any) (output string, isError bool, err error)

// CodeTool returns the PTC-style code execution tool: the model writes a
// script (JS or Python) that orchestrates tool calls through a generated
// tools module (named after the host's EnvPrefix, e.g. APP → app_tools). Each script-side call is routed back to the host over
// fd3 (JSON-RPC), where it goes through the permission policy and the real
// tool implementation. The caller is taken from ops.CodeCaller (per-session).
//
// 能力边界：脚本本体具有完整执行能力——它对文件系统的直接 IO 不经过权限
// 层，只有经 fd3 回调的宿主工具才逐次过权限。把 code 当作被路径拦截完整
// 约束的工具是错误假设；无人值守的强隔离场景需宿主禁用 code 或引入 Sandbox。
func CodeTool(ops *Operations) *agent.AgentTool {
	module := codeModuleName(ops.EnvPrefix)
	return &agent.AgentTool{
		Name: "code",
		Description: `Execute a script (JavaScript or Python) that orchestrates tool calls programmatically.` + "\n" +
			`The script runs in the session working directory; its stdout is what the model sees. ` +
			`Use it for batch operations, loops, or data aggregation where one script replaces many separate tool calls and keeps the context small. ` +
			`In the script, import the generated ` + module + ` module: JavaScript: const tools = require('./` + module + `'); ` +
			`Python: import ` + module + `. Callable functions (executed one at a time, in order): read({path}), write({path, content}), ` +
			`edit({path, edits}), bash({command, timeout}); grep({pattern, path}), find({path, pattern}) and ls({path}) ` +
			`only work when those tools are mounted in the session (the base tool set mounts read, bash, edit, write). ` +
			`Each returns {output, isError}; check isError and continue when a call fails. ` +
			`Python functions accept a dict or keyword arguments and return a dict whose fields are also readable as attributes ` +
			`(e.g. print(` + module + `.bash(command='ls').output)). JavaScript example: ` +
			`(async () => { const tools = require('./` + module + `'); const r = await tools.bash({command: 'ls'}); console.log(r.output); })() ` +
			`Process and aggregate in the script, then print only the conclusion.`,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"language": map[string]any{
					"type":        "string",
					"enum":        []string{"js", "python"},
					"description": "Script language: js (node) or python (python3)",
				},
				"script": map[string]any{
					"type":        "string",
					"description": "The script source. Use tools.read/bash/etc. from " + module + " and print the result.",
				},
				"timeout": map[string]any{
					"type":        "number",
					"description": "Execution timeout in seconds (default 120)",
				},
			},
			"required": []string{"language", "script"},
		},
		ExecutionMode: agent.ToolExecutionSequential,
		Execute: func(toolCallID string, params map[string]any, ctx context.Context, _ agent.AgentToolUpdateCallback) (*agent.AgentToolResult, error) {
			language, _ := params["language"].(string)
			script, _ := params["script"].(string)
			if language == "" || script == "" {
				return ToolError("code: language and script are required"), nil
			}
			timeout := intParam(params, "timeout", 120)
			if timeout <= 0 {
				timeout = 120
			}
			workDir := ""
			if ops.Abs != nil {
				if abs, absErr := ops.Abs("."); absErr == nil {
					workDir = abs
				}
			}
			out, err := runCodeScript(ctx, ops.CodeCaller, language, script, timeout, ops.EnvPrefix, workDir)
			if err != nil {
				return ToolError(err.Error()), nil
			}
			return &agent.AgentToolResult{Content: []ai.ContentBlock{ai.TextBlock(out)}}, nil
		},
	}
}

// codeEnvName 返回带前缀的环境变量名（前缀为空 → 空名，表示不读覆盖）
func codeEnvName(prefix, suffix string) string {
	if prefix == "" {
		return ""
	}
	return prefix + "_" + suffix
}

// codeModuleName 返回脚本侧工具模块名：<前缀小写>_tools（无前缀 → agent_tools）
func codeModuleName(prefix string) string {
	if prefix == "" {
		return "agent_tools"
	}
	return strings.ToLower(prefix) + "_tools"
}

// probeRuntime resolves the interpreter for a language, honoring the
// <PREFIX>_CODE_RUNTIME override ("node" or "python3").
func probeRuntime(language, prefix string) (string, error) {
	want := "node"
	if language == "python" {
		want = "python3"
	}
	env := codeEnvName(prefix, "CODE_RUNTIME")
	if env != "" {
		if forced := os.Getenv(env); forced != "" {
			switch forced {
			case "node", "python3", "python":
				if forced == "python" {
					forced = "python3"
				}
				if _, err := exec.LookPath(forced); err != nil {
					return "", fmt.Errorf("%s=%s is unavailable: %v", env, forced, err)
				}
				return forced, nil
			default:
				return "", fmt.Errorf("%s only supports node or python3, got %q", env, forced)
			}
		}
	}
	path, err := exec.LookPath(want)
	if err != nil {
		hint := ""
		if env != "" {
			hint = " (set " + env + " to override)"
		}
		return "", fmt.Errorf("%s not found: the code tool requires node or python3 to be installed%s", want, hint)
	}
	return path, nil
}

// maxRPCLineBytes fd3 JSON-RPC 单行上限：覆盖大文件写入与工具输出
const maxRPCLineBytes = 8 << 20

// runCodeScript executes a script with the generated tools module on fd3 and
// returns the captured stdout (truncated). workDir is the session working
// directory; empty falls back to the script's temporary directory.
func runCodeScript(ctx context.Context, caller CodeCaller, language, script string, timeout int, prefix, workDir string) (string, error) {
	runtime, err := probeRuntime(language, prefix)
	if err != nil {
		return "", err
	}

	dir, err := os.MkdirTemp("", "agent-code-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	var scriptPath, modulePath string
	if language == "python" {
		modulePath = filepath.Join(dir, codeModuleName(prefix)+".py")
		scriptPath = filepath.Join(dir, "main.py")
		if err := os.WriteFile(modulePath, []byte(pythonToolsModule), 0o644); err != nil {
			return "", err
		}
		if err := os.WriteFile(scriptPath, []byte(script), 0o644); err != nil {
			return "", err
		}
	} else {
		modulePath = filepath.Join(dir, codeModuleName(prefix)+".js")
		scriptPath = filepath.Join(dir, "main.js")
		if err := os.WriteFile(modulePath, []byte(jsToolsModule), 0o644); err != nil {
			return "", err
		}
		if err := os.WriteFile(scriptPath, []byte(script), 0o644); err != nil {
			return "", err
		}
	}

	runCtx, cancel := context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	defer cancel()

	// fd 3 in the child is a bidirectional socketpair carrying the RPC
	// channel (a plain pipe is one-directional).
	fds, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM, 0)
	if err != nil {
		return "", fmt.Errorf("socketpair: %v", err)
	}
	// The host end must be non-blocking: os.File.Close cannot interrupt a
	// blocking read from another goroutine, which would leak the RPC
	// goroutine forever. Non-blocking + netpoller lets Close wake it up.
	if err := syscall.SetNonblock(fds[0], true); err != nil {
		return "", fmt.Errorf("set nonblock: %v", err)
	}
	hostEnd := os.NewFile(uintptr(fds[0]), "rpc-host")
	childEnd := os.NewFile(uintptr(fds[1]), "rpc-child")
	defer hostEnd.Close()
	defer childEnd.Close()

	cmd := exec.Command(runtime, scriptPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Dir = dir
	if workDir != "" {
		cmd.Dir = workDir
	}
	// fd 3 in the child is the RPC channel.
	cmd.ExtraFiles = []*os.File{childEnd}

	// os/exec 用两个 goroutine 分别拷贝 stdout/stderr，共享 writer 必须加锁
	var output syncWriter
	cmd.Stdout = &output
	cmd.Stderr = &output

	if caller == nil {
		return "", fmt.Errorf("code tool bridge not initialized")
	}

	// RPC server: read JSON-RPC lines from the child and answer tool
	// calls through the registered caller.
	rpcDone := make(chan struct{})
	go func() {
		defer close(rpcDone)
		scanner := bufio.NewScanner(hostEnd)
		scanner.Buffer(make([]byte, 64<<10), maxRPCLineBytes)
		for scanner.Scan() {
			if env := codeEnvName(prefix, "CODE_DEBUG"); env != "" && os.Getenv(env) != "" {
				fmt.Fprintf(os.Stderr, "[code-rpc] recv: %s\n", scanner.Text())
			}
			var req struct {
				ID     int    `json:"id"`
				Method string `json:"method"`
				Params struct {
					Name string         `json:"name"`
					Args map[string]any `json:"args"`
				} `json:"params"`
			}
			if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
				continue
			}
			resp := map[string]any{"id": req.ID}
			if req.Method != "call_tool" {
				resp["error"] = map[string]any{"message": "unknown method: " + req.Method}
			} else {
				out, isErr, err := caller(req.Params.Name, req.Params.Args)
				if err != nil {
					resp["error"] = map[string]any{"message": err.Error()}
				} else {
					resp["result"] = map[string]any{"output": out, "isError": isErr}
				}
			}
			data, _ := json.Marshal(resp)
			if env := codeEnvName(prefix, "CODE_DEBUG"); env != "" && os.Getenv(env) != "" {
				fmt.Fprintf(os.Stderr, "[code-rpc] send: %s\n", string(data))
			}
			if _, err := hostEnd.Write(append(data, '\n')); err != nil {
				return
			}
		}
	}()

	if err := cmd.Start(); err != nil {
		return "", err
	}
	// 到期即杀整个进程组：脚本留下的后台进程可能继承 stdout 管道，
	// 等 Wait 返回再杀就晚了（Wait 会一直等管道 EOF）
	watchDone := make(chan struct{})
	watchExited := make(chan struct{})
	go func() {
		defer close(watchExited)
		select {
		case <-runCtx.Done():
			killProcessGroup(cmd)
		case <-watchDone:
		}
	}()
	err = cmd.Wait()
	// 回收后再放行看门狗，避免延迟的 kill 打到被复用的 pid
	close(watchDone)
	<-watchExited
	// The child is gone: close the host end so the RPC reader sees EOF
	// and the server goroutine exits.
	hostEnd.Close()
	<-rpcDone
	if runCtx.Err() == context.DeadlineExceeded {
		return "", fmt.Errorf("code script timed out after %ds", timeout)
	}
	if err != nil {
		// Include the interpreter's stderr for syntax/runtime errors.
		return "", fmt.Errorf("code script failed: %v\n%s", err, truncateOutput(output.String()))
	}

	result := truncateOutput(output.String())
	return result, nil
}

func killProcessGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}

// syncWriter 互斥保护的字节累积器：cmd.Stdout/cmd.Stderr 指向同一 writer 时，
// os/exec 的两条拷贝 goroutine 会并发 Write
type syncWriter struct {
	mu  sync.Mutex
	buf strings.Builder
}

func (w *syncWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buf.Write(p)
}

func (w *syncWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buf.String()
}

// jsToolsModule is injected into the script's directory; the model's script
// requires it and calls the exported functions.
const jsToolsModule = `// Generated by the agent harness. Tool calls are routed to the host and
// checked by its permission layer.
'use strict';
const fs = require('fs');

// fd 3 is a pipe to the agent host. net.Socket cannot wrap pipe fds, so we
// use synchronous fd reads/writes with a line-buffered protocol.
let rpcBuf = Buffer.alloc(0);
function rpcRead() {
  const chunk = Buffer.alloc(65536);
  let n;
  try {
    n = fs.readSync(3, chunk, 0, chunk.length);
  } catch (e) {
    if (e.code === 'EOF' || e.code === 'ENOTCONN') return null;
    throw e;
  }
  if (n === 0) return null;
  return chunk.slice(0, n);
}
function rpcWriteLine(data) {
  const buf = Buffer.from(data + '\n');
  let off = 0;
  while (off < buf.length) {
    off += fs.writeSync(3, buf, off, buf.length - off);
  }
}
let nextId = 1;
const pending = new Map();
function pump() {
  const chunk = rpcRead();
  if (chunk === null) return false;
  rpcBuf = Buffer.concat([rpcBuf, chunk]);
  let idx;
  while ((idx = rpcBuf.indexOf(10)) >= 0) {
    const line = rpcBuf.slice(0, idx).toString('utf8');
    rpcBuf = rpcBuf.slice(idx + 1);
    if (!line) continue;
    let msg;
    try { msg = JSON.parse(line); } catch (e) { continue; }
    const p = pending.get(msg.id);
    if (!p) continue;
    pending.delete(msg.id);
    if (msg.error) p.reject(new Error(msg.error.message));
    else p.resolve(msg.result);
  }
  return true;
}
function call(name, args) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    rpcWriteLine(JSON.stringify({ id, method: 'call_tool', params: { name, args: args || {} } }));
    while (pending.has(id)) {
      if (!pump()) {
        pending.delete(id);
        reject(new Error('agent host closed the RPC channel'));
        return;
      }
    }
  });
}
const tools = {};
for (const n of ['read', 'write', 'edit', 'bash', 'grep', 'find', 'ls']) {
  tools[n] = (args) => call(n, args);
}
module.exports = tools;
`

// pythonToolsModule is the Python counterpart of jsToolsModule.
const pythonToolsModule = `# Generated by the agent harness. Tool calls are routed to the host and
# checked by its permission layer.
import json
import os
import threading

_rpc = os.fdopen(3, 'rb+', buffering=0)
_next_id = [0]
_pending = {}
_lock = threading.Lock()


class _Result(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


def _reader():
    while True:
        line = _rpc.readline()
        if not line:
            with _lock:
                for entry in _pending.values():
                    entry['error'] = 'agent host closed the RPC channel'
                    entry['event'].set()
                _pending.clear()
            break
        try:
            msg = json.loads(line.decode('utf-8'))
        except Exception:
            continue
        mid = msg.get('id')
        with _lock:
            entry = _pending.pop(mid, None)
        if entry:
            if msg.get('error'):
                entry['error'] = msg['error']['message']
            else:
                entry['result'] = msg['result']
            entry['event'].set()


threading.Thread(target=_reader, daemon=True).start()


def _call(name, args=None, **kwargs):
    if kwargs:
        args = {**(args or {}), **kwargs}
    with _lock:
        _next_id[0] += 1
        mid = _next_id[0]
        entry = {'event': threading.Event(), 'result': None, 'error': None}
        _pending[mid] = entry
        payload = json.dumps({'id': mid, 'method': 'call_tool',
                              'params': {'name': name, 'args': args or {}}}) + '\n'
        _rpc.write(payload.encode('utf-8'))
    entry['event'].wait()
    if entry['error']:
        raise RuntimeError(entry['error'])
    return _Result(entry['result'] or {})


def read(args=None, **kwargs):
    return _call('read', args, **kwargs)


def write(args=None, **kwargs):
    return _call('write', args, **kwargs)


def edit(args=None, **kwargs):
    return _call('edit', args, **kwargs)


def bash(args=None, **kwargs):
    return _call('bash', args, **kwargs)


def grep(args=None, **kwargs):
    return _call('grep', args, **kwargs)


def find(args=None, **kwargs):
    return _call('find', args, **kwargs)


def ls(args=None, **kwargs):
    return _call('ls', args, **kwargs)
`
