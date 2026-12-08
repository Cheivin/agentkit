package ai

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/Cheivin/agentkit/logging"
)

// defaultStreamIdleTimeout 未配置时的停滞预算：足够容纳慢供应商的长思考停顿，
// 又能让死连接及时释放 agent run。
const defaultStreamIdleTimeout = 2 * time.Minute

// maxErrorBody limits how much of an error response body is read.
const maxErrorBody = 64 << 10

// defaultUserAgent 返回库默认 User-Agent；宿主通过 Options.UserAgent 覆盖。
func defaultUserAgent() string {
	return "agentkit (" + runtime.GOOS + "/" + runtime.GOARCH + ")"
}

// transportConfig 是一次请求实际生效的传输配置（请求级覆盖已合并）。
type transportConfig struct {
	client    *http.Client // nil：按 idle 构造流式客户端
	userAgent string
	idle      time.Duration // 0 = 禁用停滞看门狗
	logger    *slog.Logger
}

// transportConfigFor 合并请求级覆盖与默认值。
func transportConfigFor(opts *StreamOptions) transportConfig {
	cfg := transportConfig{userAgent: defaultUserAgent(), idle: defaultStreamIdleTimeout, logger: logging.OrDiscard(nil)}
	if opts == nil {
		return cfg
	}
	cfg.logger = logging.OrDiscard(opts.Logger)
	if opts.Client != nil {
		cfg.client = opts.Client
	}
	if opts.UserAgent != "" {
		cfg.userAgent = opts.UserAgent
	}
	if opts.StreamIdleTimeout != nil {
		cfg.idle = *opts.StreamIdleTimeout
	}
	return cfg
}

// streamingTransport 构造流式 HTTP transport。DisableKeepAlives 是取消语义的
// 前提：否则 context 取消后 net/http 会挂住等待一个永不到达的响应，服务端永远
// 看不到断连。ResponseHeaderTimeout 与停滞预算同值，避免"接受连接但不回响应头"
// 把 run 挂死在首个 Do 调用里。
func streamingTransport(idle time.Duration) *http.Transport {
	return &http.Transport{
		DisableKeepAlives:     true,
		ResponseHeaderTimeout: idle,
	}
}

// httpClient 返回本次请求使用的客户端；未显式提供时按停滞预算新建（连接本就
// 不复用，无需共享实例）。
func (c transportConfig) httpClient() *http.Client {
	if c.client != nil {
		return c.client
	}
	return &http.Client{Transport: streamingTransport(c.idle)}
}

// do 执行一次期望 SSE 响应的 POST；headers 在默认值之后合并（空值抑制默认头）。
func (c transportConfig) do(ctx context.Context, url string, headers map[string]string, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	// Defaults are set first, then caller headers override them. An empty
	// caller value suppresses the header, including these defaults: it is set
	// to "" explicitly so the transport does not backfill its own default
	// (e.g. Go-http-client/1.1).
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", c.userAgent)
	req.Header.Set("Accept", "text/event-stream")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	return c.httpClient().Do(req)
}

// retryableStatus reports whether a transient gateway failure is worth
// retrying. Aggregator gateways intermittently return 429 or 5xx for
// routing/rate reasons (e.g. "Router.Unavailable"); a bounded retry
// absorbs those without masking real errors.
func retryableStatus(code int) bool {
	switch code {
	case http.StatusTooManyRequests,
		http.StatusInternalServerError,
		http.StatusBadGateway,
		http.StatusServiceUnavailable,
		http.StatusGatewayTimeout:
		return true
	}
	return false
}

// upstreamTransient400 reports whether a 400 response is a transient
// upstream error rather than a client error. Some gateways pass through
// their provider's internal failures as 400 (e.g. SenseTime's
// "InternalError.Algo…"); those are worth a bounded retry even though 400
// normally is not. The body is buffered so the caller can still surface
// the error when retries are exhausted.
func upstreamTransient400(resp *http.Response) bool {
	if resp.StatusCode != http.StatusBadRequest {
		return false
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(body))
	return bytes.Contains(body, []byte("InternalError.Algo"))
}

// retry 以有界重试执行请求：网络错误、429、5xx、上游临时 400 都会重试。
// 请求体每次尝试通过 buildBody 重建；请求 context 的截止时间约束总耗时。
// 不可重试状态（或最后一次尝试的状态）原样返回，由适配器透出网关错误。
func (c transportConfig) retry(ctx context.Context, url string, headers map[string]string, buildBody func() ([]byte, error)) (*http.Response, error) {
	const maxAttempts = 3
	var lastErr error
	for attempt := 0; attempt < maxAttempts; attempt++ {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		body, err := buildBody()
		if err != nil {
			return nil, err
		}
		c.logger.Debug("ai request body", "bytes", len(body), "body", truncateForLog(string(body), 4000))
		started := time.Now()
		resp, err := c.do(ctx, url, headers, body)
		if err != nil {
			c.logger.Warn("ai request failed", "url", url, "attempt", attempt+1, "duration", time.Since(started).Round(time.Millisecond), "err", err)
			// A timeout means the provider did not answer within the stall
			// budget (ResponseHeaderTimeout): retrying just multiplies the
			// wait, so fail fast.
			if os.IsTimeout(err) {
				return nil, err
			}
			lastErr = err
			if attempt == maxAttempts-1 {
				return nil, err
			}
		} else {
			c.logger.Info("ai request", "url", url, "status", resp.StatusCode, "duration", time.Since(started).Round(time.Millisecond), "attempt", attempt+1)
			retry := retryableStatus(resp.StatusCode) || upstreamTransient400(resp)
			if !retry || attempt == maxAttempts-1 {
				return resp, nil
			}
			c.logger.Warn("ai retryable status", "status", resp.StatusCode)
			resp.Body.Close()
		}
		// Exponential backoff bounded by the request deadline. Rate-limit
		// responses back off harder: rpm windows are typically 60s, so give
		// a short burst of attempts (500ms/1s/2s) a chance to pass.
		delay := time.Duration(500*(1<<attempt)) * time.Millisecond
		if resp != nil && resp.StatusCode == http.StatusTooManyRequests {
			delay *= 2
		}
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return nil, lastErr
}

// stall 用停滞看门狗包装 SSE 响应体；idle<=0 表示禁用看门狗。
func (c transportConfig) stall(r io.Reader, cancel context.CancelFunc) io.Reader {
	if c.idle <= 0 {
		return r
	}
	return &stallReader{r: r, timeout: c.idle, cancel: cancel, logger: c.logger}
}

// stallMessage renders the user-facing message for a stalled provider.
func stallMessage(idle time.Duration) string {
	return fmt.Sprintf("provider stalled: no data for %s", idle)
}

// formatHTTPError renders a non-2xx response as a readable error string.
func formatHTTPError(status int, body []byte) string {
	msg := strings.TrimSpace(string(body))
	if len(msg) > 500 {
		msg = msg[:500] + "…"
	}
	if msg == "" {
		return fmt.Sprintf("HTTP %d", status)
	}
	return fmt.Sprintf("HTTP %d: %s", status, msg)
}

// readErrorBody reads a bounded error response body.
func readErrorBody(resp *http.Response) string {
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	if err != nil {
		return ""
	}
	return string(body)
}

// makeErrorMessage creates the final assistant message encoding a failure.
// Failures are communicated to the agent loop via StopReason, never via Go
// errors, following the contract.
func makeErrorMessage(model *Model, stopReason, message string) *Message {
	return &Message{
		Role:         RoleAssistant,
		API:          model.API,
		Provider:     model.Provider,
		Model:        model.ID,
		StopReason:   stopReason,
		ErrorMessage: message,
		Timestamp:    time.Now().UnixMilli(),
	}
}

// makeAbortedMessage creates the final message for a canceled request.
func makeAbortedMessage(model *Model) *Message {
	return makeErrorMessage(model, StopReasonAborted, "aborted")
}

// truncateForLog bounds a debug-log payload so huge request bodies cannot
// flood the diagnostic log.
func truncateForLog(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
