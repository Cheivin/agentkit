package session

import (
	"bufio"
	"encoding/json"
	"fmt"
	"github.com/Cheivin/agentkit/logging"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// SessionSummary is the lightweight metadata used for session listing.
type SessionSummary struct {
	ID           string
	FilePath     string
	Cwd          string
	Timestamp    time.Time
	Name         string
	MessageCount int
	// Kind 是宿主自定义分类（底层包不解释取值），UIs 据此分组展示。
	Kind string
	// Meta 是宿主自定义元数据（来自会话头，UIs 用它标注派发来源等）。
	Meta map[string]string
	// FirstMessage is a truncated preview of the first user message, used to
	// tell sessions apart in lists.
	FirstMessage string
}

// SessionManager owns the session directory and session lifecycle.
type SessionManager struct {
	dir    string
	logger *slog.Logger
	mu     sync.Mutex

	// sumCache caches per-file session summaries keyed by file path,
	// invalidated when the file's size or mtime changes. Summaries read every
	// byte of a session file (message count + first-message preview), and the
	// UIs re-list sessions on every switch/reset — without the cache a switch
	// re-reads the whole session tree each time.
	sumMu    sync.Mutex
	sumCache map[string]sumCacheEntry

	// activeMu 保护 active：宿主登记的活跃句柄（如正在运行的 AgentSession），
	// 键为会话文件路径。会话存储层不解释句柄类型——登记与查询由上层包装成
	// 带类型的 API（见 harness 的 RegisterActiveSession/ActiveSession）。
	activeMu sync.Mutex
	active   map[string]any
}

// sumCacheEntry is a cached summary plus the file identity it was built from.
type sumCacheEntry struct {
	size    int64
	modTime time.Time
	sum     SessionSummary
}

// NewSessionManager creates a manager rooted at dir (the host's session store).
func NewSessionManager(dir string, loggers ...*slog.Logger) *SessionManager {
	var logger *slog.Logger
	if len(loggers) > 0 {
		logger = loggers[0]
	}
	return &SessionManager{dir: dir, logger: logging.OrDiscard(logger)}
}

// RegisterActive 登记宿主侧的活跃句柄（键为会话文件路径）；同键覆盖
func (m *SessionManager) RegisterActive(filePath string, handle any) {
	m.activeMu.Lock()
	if m.active == nil {
		m.active = map[string]any{}
	}
	m.active[filePath] = handle
	m.activeMu.Unlock()
}

// UnregisterActive 移除活跃句柄
func (m *SessionManager) UnregisterActive(filePath string) {
	m.activeMu.Lock()
	delete(m.active, filePath)
	m.activeMu.Unlock()
}

// ActiveFor 返回登记的活跃句柄（nil 表示无）
func (m *SessionManager) ActiveFor(filePath string) any {
	m.activeMu.Lock()
	defer m.activeMu.Unlock()
	return m.active[filePath]
}

// ActiveHandles 返回全部活跃句柄的快照（当前窗口、调度器 fork、远端任务 fork）
func (m *SessionManager) ActiveHandles() []any {
	m.activeMu.Lock()
	defer m.activeMu.Unlock()
	out := make([]any, 0, len(m.active))
	for _, h := range m.active {
		out = append(out, h)
	}
	return out
}

// Dir returns the session root directory.
func (m *SessionManager) Dir() string {
	return m.dir
}

// CreateSession creates a new in-memory session for cwd. Nothing touches
// disk — neither the per-cwd directory nor the session file — until the
// first assistant message is persisted (lazy creation in ensureFileLocked).
func (m *SessionManager) CreateSession(cwd string) (*Session, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := time.Now()
	id := newSessionID()
	dir := filepath.Join(m.dir, EncodeCwd(cwd))
	s := &Session{
		Header: SessionHeader{
			Type:      "session",
			Version:   sessionVersion,
			ID:        id,
			Timestamp: now.UnixMilli(),
			Cwd:       cwd,
		},
		FilePath: filepath.Join(dir, SessionFileName(now, id)),
		idIndex:  make(map[string]*SessionEntry),
		manager:  m,
	}
	return s, nil
}

// LoadSession loads a session from a session file path.
func (m *SessionManager) LoadSession(path string) (*Session, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	s := &Session{FilePath: path, created: true, manager: m, idIndex: make(map[string]*SessionEntry)}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 16<<20)

	// off 已扫描字节偏移：残缺尾行按它截断，追加才能落在合法末条之后
	// （否则 O_APPEND 会拼在残行上，文件永远修不回合法 JSONL）
	off := int64(0)
	line := 0
	for scanner.Scan() {
		data := scanner.Bytes()
		off += int64(len(data)) + 1
		if len(strings.TrimSpace(string(data))) == 0 {
			continue
		}
		if line == 0 {
			if err := json.Unmarshal(data, &s.Header); err != nil {
				return nil, fmt.Errorf("invalid session header: %w", err)
			}
			if s.Header.Type != "session" {
				return nil, fmt.Errorf("not a session file: %s", path)
			}
			line++
			continue
		}
		var entry SessionEntry
		if err := json.Unmarshal(data, &entry); err != nil {
			// 后面还有行 → 中间行损坏，仍是致命错误
			if scanner.Scan() {
				return nil, fmt.Errorf("invalid session entry at line %d: %w", line+1, err)
			}
			if serr := scanner.Err(); serr != nil {
				return nil, serr
			}
			// 末行残缺可容忍：崩溃打断 append 的典型痕迹，丢弃并截掉，
			// 从上一合法条目续写
			m.logger.Warn("session 尾行残缺已丢弃", "path", path, "line", line+1, "err", err)
			off -= int64(len(data)) + 1
			if terr := os.Truncate(path, off); terr != nil {
				m.logger.Warn("session 尾行截断失败", "path", path, "err", terr)
			}
			break
		}
		s.Entries = append(s.Entries, &entry)
		s.idIndex[entry.ID] = &entry
		if entry.Type == EntryBranch && entry.TargetID != "" {
			// 分支选择落盘（branch entry）：重载把 leaf 恢复到分支点，而不是
			// 顺序回退到文件末条。branch 条目本身不作为 leaf 呈现。
			s.LeafID = entry.TargetID
		} else {
			s.LeafID = entry.ID
		}
		if entry.Message != nil && entry.Message.Role == "assistant" {
			s.HasAssistant = true
		}
		line++
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if s.Header.ID == "" {
		return nil, fmt.Errorf("empty session file: %s", path)
	}
	return s, nil
}

// ListSessions scans the session directory and returns session summaries
// sorted by timestamp descending (newest first). Per-file summaries are cached
// on (size, mtime), so repeated listings only stat the files.
func (m *SessionManager) ListSessions() ([]SessionSummary, error) {
	var summaries []SessionSummary
	err := filepath.WalkDir(m.dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() || !strings.HasSuffix(path, ".jsonl") {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return nil
		}
		if sum, ok := m.summaryFor(path, info); ok {
			summaries = append(summaries, sum)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(summaries, func(i, j int) bool {
		return summaries[i].Timestamp.After(summaries[j].Timestamp)
	})
	return summaries, nil
}

// summaryFor returns the summary for one session file, served from the cache
// when the file is unchanged since it was built. Files without a valid session
// header are skipped (ok=false) and never cached.
func (m *SessionManager) summaryFor(path string, info os.FileInfo) (SessionSummary, bool) {
	m.sumMu.Lock()
	if e, ok := m.sumCache[path]; ok && e.size == info.Size() && e.modTime.Equal(info.ModTime()) {
		m.sumMu.Unlock()
		return e.sum, true
	}
	m.sumMu.Unlock()

	hdr, ok, err := readSessionHeader(path)
	if err != nil || !ok {
		return SessionSummary{}, false
	}
	sum := SessionSummary{
		ID:           hdr.ID,
		FilePath:     path,
		Cwd:          hdr.Cwd,
		Timestamp:    time.UnixMilli(hdr.Timestamp),
		Name:         sessionDisplayName(path),
		MessageCount: countMessageLines(path),
		Kind:         hdr.Kind,
		Meta:         hdr.Meta,
		FirstMessage: firstUserMessageText(path),
	}
	m.sumMu.Lock()
	if m.sumCache == nil {
		m.sumCache = map[string]sumCacheEntry{}
	}
	m.sumCache[path] = sumCacheEntry{size: info.Size(), modTime: info.ModTime(), sum: sum}
	m.sumMu.Unlock()
	return sum, true
}

// FindSessionFile resolves a session id (or file basename) to its file path
// without scanning file contents: session files are named "<ts>_<id>.jsonl",
// so directory names are matched by id suffix / basename and confirmed by
// header. Returns "" when no session file matches.
func (m *SessionManager) FindSessionFile(idOrBasename string) string {
	idOrBasename = strings.TrimSpace(idOrBasename)
	if idOrBasename == "" || strings.Contains(idOrBasename, string(os.PathSeparator)) {
		return ""
	}
	wantFile := strings.HasSuffix(idOrBasename, ".jsonl")
	idSuffix := "_" + idOrBasename + ".jsonl"
	var match string
	filepath.WalkDir(m.dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if match != "" {
			return filepath.SkipAll
		}
		if d.IsDir() {
			return nil
		}
		base := filepath.Base(path)
		if base != idOrBasename && !(!wantFile && strings.HasSuffix(base, idSuffix)) {
			return nil
		}
		// The header is authoritative: a file named after another session's
		// id must not resolve.
		if hdr, ok, err := readSessionHeader(path); err == nil && ok && hdr.ID != "" {
			if hdr.ID == idOrBasename || base == idOrBasename {
				match = path
				return filepath.SkipAll
			}
		}
		return nil
	})
	return match
}

// readSessionHeader reads only the first line of a session file (bounded).
func readSessionHeader(path string) (SessionHeader, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return SessionHeader{}, false, err
	}
	defer f.Close()
	br := bufio.NewReader(f)
	line, err := br.ReadBytes('\n')
	if err != nil && len(line) == 0 {
		return SessionHeader{}, false, err
	}
	var hdr SessionHeader
	if err := json.Unmarshal(line, &hdr); err != nil {
		return SessionHeader{}, false, nil
	}
	return hdr, hdr.Type == "session", nil
}

// countMessageLines counts message entries without loading the whole file.
func countMessageLines(path string) int {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	count := 0
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 16<<20)
	first := true
	for scanner.Scan() {
		if first {
			first = false
			continue
		}
		line := strings.TrimSpace(scanner.Text())
		if strings.Contains(line, `"type":"message"`) || strings.Contains(line, `"type": "message"`) {
			count++
		}
	}
	return count
}

// sessionDisplayName derives a display name from the file name:
// "<timestamp>_<id>.jsonl" → "<timestamp>".
func sessionDisplayName(path string) string {
	base := filepath.Base(path)
	base = strings.TrimSuffix(base, ".jsonl")
	if idx := strings.LastIndex(base, "_"); idx > 0 {
		ts := strings.ReplaceAll(base[:idx], "T", " ")
		// 外部工具落盘的文件名未必守约定，截断前先判长度
		if len(ts) > 19 {
			return ts[:19]
		}
		return ts
	}
	return base
}

// firstMessagePreviewLen bounds the first-message preview (in runes).
const firstMessagePreviewLen = 80

// firstUserMessageText scans a session file from the top and returns a
// truncated preview of the first user message ("" when absent). The first
// user message is normally among the first lines, so the scan exits early.
func firstUserMessageText(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 16<<20)
	first := true
	for scanner.Scan() {
		if first { // skip the session header line
			first = false
			continue
		}
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var entry struct {
			Type    string `json:"type"`
			Message *struct {
				Role    string          `json:"role"`
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		}
		if err := json.Unmarshal(line, &entry); err != nil {
			continue
		}
		if entry.Type != "message" || entry.Message == nil || entry.Message.Role != "user" {
			continue
		}
		text := userContentText(entry.Message.Content)
		return truncateRunes(text, firstMessagePreviewLen)
	}
	return ""
}

// userContentText extracts text from a user message content field, which
// serializes either as a plain string or an array of content blocks.
func userContentText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	if raw[0] == '"' {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return s
		}
		return ""
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &blocks) != nil {
		return ""
	}
	var sb strings.Builder
	for _, b := range blocks {
		if b.Type == "text" {
			sb.WriteString(b.Text)
		}
	}
	return sb.String()
}

// truncateRunes shortens s to at most n runes with an ellipsis.
func truncateRunes(s string, n int) string {
	s = strings.TrimSpace(s)
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	runes := []rune(s)
	return strings.TrimSpace(string(runes[:n])) + "…"
}

// DeleteSession removes a session file from disk (and prunes its cwd
// directory when it becomes empty). Deleting a session that is active
// anywhere must be prevented by the caller.
func (m *SessionManager) DeleteSession(path string) error {
	if err := os.Remove(path); err != nil {
		return err
	}
	// Best-effort cleanup of the now-empty per-cwd directory.
	_ = os.Remove(filepath.Dir(path))
	return nil
}
