// Package trantorclient is the stdlib-only Go SDK for /v1/trantor/* (with /v1/trantor/* fallback).
package trantorclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const maxResponseBytes = 8 << 20

const (
	HeaderPrincipal        = "X-Trantor-Principal"
	HeaderTaskID           = "X-Trantor-Task-Id"
	HeaderParentTaskID     = "X-Trantor-Parent-Task-Id"
	HeaderTaskDeadlineMs   = "X-Trantor-Task-Deadline-Ms"
	CompatHeaderPrincipal  = "X-Trantor-Principal"
	CompatHeaderTaskID     = "X-Trantor-Task-Id"
	CompatHeaderParentTask = "X-Trantor-Parent-Task-Id"
	CompatHeaderDeadlineMs = "X-Trantor-Task-Deadline-Ms"
)

const (
	trantorPrefix = "/v1/trantor/"
	fakPrefix     = "/v1/trantor/"
)

type Client struct {
	baseURL       string
	httpClient    *http.Client
	apiKey        string
	principal     string
	taskID        string
	parentTaskID  string
	taskDeadline  time.Duration
	disableCompat bool
}

type Option func(*Client)

var defaultHTTPClient = &http.Client{Timeout: 30 * time.Second}

func WithHTTPClient(h *http.Client) Option {
	return func(c *Client) {
		if h != nil {
			c.httpClient = h
		}
	}
}

func WithAPIKey(key string) Option {
	return func(c *Client) { c.apiKey = key }
}

func WithPrincipal(p string) Option {
	return func(c *Client) { c.principal = strings.TrimSpace(p) }
}

func WithTask(taskID, parentTaskID string) Option {
	return func(c *Client) {
		c.taskID = strings.TrimSpace(taskID)
		c.parentTaskID = strings.TrimSpace(parentTaskID)
	}
}

func WithTaskDeadline(d time.Duration) Option {
	return func(c *Client) {
		if d > 0 {
			c.taskDeadline = d
		}
	}
}

func WithDisableFakFallback() Option {
	return func(c *Client) { c.disableCompat = true }
}

func New(baseURL string, opts ...Option) *Client {
	c := &Client{
		baseURL:    strings.TrimRight(baseURL, "/"),
		httpClient: defaultHTTPClient,
	}
	for _, o := range opts {
		o(c)
	}
	return c
}

type Verdict struct {
	Kind        string            `json:"kind"`
	Reason      string            `json:"reason,omitempty"`
	By          string            `json:"by,omitempty"`
	Disposition string            `json:"disposition,omitempty"`
	Detail      map[string]string `json:"detail,omitempty"`
}

func (v Verdict) Allowed() bool { return v.Kind == "ALLOW" }

type Preference struct {
	RequireWitness     bool   `json:"require_witness"`
	WitnessRoute       string `json:"witness_route,omitempty"`
	WaitMode           string `json:"wait_mode,omitempty"`
	TransformMode      string `json:"transform_mode,omitempty"`
	Disclosure         string `json:"disclosure,omitempty"`
	Timeout            string `json:"timeout,omitempty"`
	ResumeNotification string `json:"resume_notification,omitempty"`
}

type SyscallRequest struct {
	Tool        string          `json:"tool"`
	Arguments   json.RawMessage `json:"arguments,omitempty"`
	ReadOnly    bool            `json:"read_only,omitempty"`
	Witness     string          `json:"witness,omitempty"`
	TraceID     string          `json:"trace_id,omitempty"`
	Principal   string          `json:"principal,omitempty"`
	Preferences Preference      `json:"preferences,omitempty"`
}

type AdmitRequest struct {
	Tool    string          `json:"tool"`
	Result  json.RawMessage `json:"result,omitempty"`
	Witness string          `json:"witness,omitempty"`
	TraceID string          `json:"trace_id,omitempty"`
}

type ResultEnvelope struct {
	Status  string            `json:"status"`
	Content string            `json:"content"`
	Meta    map[string]string `json:"meta,omitempty"`
}

type SyscallResponse struct {
	Verdict           Verdict         `json:"verdict"`
	Result            *ResultEnvelope `json:"result,omitempty"`
	RepairedArguments json.RawMessage `json:"repaired_arguments,omitempty"`
	TraceID           string          `json:"trace_id,omitempty"`
}

type ChangeEvent struct {
	Kind       string   `json:"kind"`
	Seq        uint64   `json:"seq"`
	Tool       string   `json:"tool,omitempty"`
	Tags       []string `json:"tags,omitempty"`
	Witness    string   `json:"witness,omitempty"`
	Evicted    int      `json:"evicted,omitempty"`
	WorldVer   uint64   `json:"world_ver"`
	TrustEpoch uint64   `json:"trust_epoch"`
}

type ChangesResponse struct {
	Events []ChangeEvent `json:"events"`
	Cursor uint64        `json:"cursor"`
}

type RevokeResponse struct {
	Witness    string `json:"witness"`
	Evicted    int    `json:"evicted"`
	TrustEpoch uint64 `json:"trust_epoch"`
}

type Model struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	OwnedBy string `json:"owned_by"`
}

type ModelsResponse struct {
	Object string  `json:"object"`
	Data   []Model `json:"data"`
}

type APIError struct {
	StatusCode int
	Type       string
	Message    string
	Code       string
	Param      string
}

func (e *APIError) Error() string {
	if e.Type != "" {
		return fmt.Sprintf("trantor: %d %s: %s", e.StatusCode, e.Type, e.Message)
	}
	return fmt.Sprintf("trantor: %d: %s", e.StatusCode, e.Message)
}

type errorEnvelope struct {
	Error struct {
		Message string  `json:"message"`
		Type    string  `json:"type"`
		Code    *string `json:"code"`
		Param   *string `json:"param"`
	} `json:"error"`
}

func parseAPIError(status int, body []byte) *APIError {
	e := &APIError{StatusCode: status, Message: strings.TrimSpace(string(body))}
	var env errorEnvelope
	if err := json.Unmarshal(body, &env); err == nil && env.Error.Message != "" {
		e.Message = env.Error.Message
		e.Type = env.Error.Type
		if env.Error.Code != nil {
			e.Code = *env.Error.Code
		}
		if env.Error.Param != nil {
			e.Param = *env.Error.Param
		}
	}
	return e
}

func (c *Client) Adjudicate(ctx context.Context, req SyscallRequest) (*SyscallResponse, error) {
	return c.postSyscall(ctx, trantorPrefix+"adjudicate", req)
}

func (c *Client) Syscall(ctx context.Context, req SyscallRequest) (*SyscallResponse, error) {
	return c.postSyscall(ctx, trantorPrefix+"syscall", req)
}

func (c *Client) Admit(ctx context.Context, req AdmitRequest) (*SyscallResponse, error) {
	return c.postSyscall(ctx, trantorPrefix+"admit", req)
}

func (c *Client) postSyscall(ctx context.Context, path string, req any) (*SyscallResponse, error) {
	var resp SyscallResponse
	if err := c.doWithFallback(ctx, http.MethodPost, path, req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

func (c *Client) Changes(ctx context.Context, since uint64) (*ChangesResponse, error) {
	path := trantorPrefix + "changes"
	if since > 0 {
		path += "?since=" + strconv.FormatUint(since, 10)
	}
	var resp ChangesResponse
	if err := c.doWithFallback(ctx, http.MethodGet, path, nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

func (c *Client) Revoke(ctx context.Context, witness string) (*RevokeResponse, error) {
	var resp RevokeResponse
	body := map[string]string{"witness": witness}
	if err := c.doWithFallback(ctx, http.MethodPost, trantorPrefix+"revoke", body, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

func (c *Client) Models(ctx context.Context) (*ModelsResponse, error) {
	var resp ModelsResponse
	if err := c.do(ctx, http.MethodGet, "/v1/models", nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

func (c *Client) Health(ctx context.Context) error {
	return c.do(ctx, http.MethodGet, "/healthz", nil, nil)
}

func (c *Client) doWithFallback(ctx context.Context, method, path string, body, out any) error {
	err := c.do(ctx, method, path, body, out)
	if err == nil || c.disableCompat || !strings.HasPrefix(path, trantorPrefix) {
		return err
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusNotFound {
		return err
	}
	fallbackPath := fakPrefix + strings.TrimPrefix(path, trantorPrefix)
	return c.do(ctx, method, fallbackPath, body, out)
}

func (c *Client) do(ctx context.Context, method, path string, body, out any) error {
	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("trantor: marshal request: %w", err)
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, rdr)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	if c.principal != "" {
		req.Header.Set(HeaderPrincipal, c.principal)
		if !c.disableCompat {
			req.Header.Set(CompatHeaderPrincipal, c.principal)
		}
	}
	if c.taskID != "" {
		req.Header.Set(HeaderTaskID, c.taskID)
		if !c.disableCompat {
			req.Header.Set(CompatHeaderTaskID, c.taskID)
		}
	}
	if c.parentTaskID != "" {
		req.Header.Set(HeaderParentTaskID, c.parentTaskID)
		if !c.disableCompat {
			req.Header.Set(CompatHeaderParentTask, c.parentTaskID)
		}
	}
	if c.taskDeadline > 0 {
		ms := strconv.FormatInt(c.taskDeadline.Milliseconds(), 10)
		req.Header.Set(HeaderTaskDeadlineMs, ms)
		if !c.disableCompat {
			req.Header.Set(CompatHeaderDeadlineMs, ms)
		}
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		readErr := fmt.Errorf("trantor: read response: %w", err)
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return errors.Join(parseAPIError(resp.StatusCode, data), readErr)
		}
		return readErr
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return parseAPIError(resp.StatusCode, data)
	}
	if out == nil || len(bytes.TrimSpace(data)) == 0 {
		return nil
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("trantor: decode response: %w", err)
	}
	return nil
}
