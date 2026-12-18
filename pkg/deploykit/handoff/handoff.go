package handoff

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net"
	"runtime"
	"strings"
	"sync"
	"time"
)

const (
	ReceiptVersion      = "deploykit.handoff/v1"
	DefaultDrainTimeout = 15 * time.Second
)

type Mode string

const (
	ModeSCMRights     Mode = "scm-rights"
	ModeReusePort     Mode = "so-reuseport"
	ModeGracefulDrain Mode = "graceful-drain"
)

func (m Mode) Valid() bool {
	switch m {
	case ModeSCMRights, ModeReusePort, ModeGracefulDrain:
		return true
	default:
		return false
	}
}

func (m Mode) String() string { return string(m) }

var (
	ErrUnsupportedMode   = errors.New("deploykit/handoff: unsupported handoff mode")
	ErrInvalidConfig     = errors.New("deploykit/handoff: invalid handoff configuration")
	ErrDrainTimeout      = errors.New("deploykit/handoff: graceful drain timed out")
	ErrNilListener       = errors.New("deploykit/handoff: listener is nil")
	ErrInvalidReceipt    = errors.New("deploykit/handoff: invalid handoff receipt")
	ErrNonMonotonicEpoch = errors.New("deploykit/handoff: epoch must be strictly monotonic")
)

type Capability struct {
	Platform       string `json:"platform"`
	SupportedModes []Mode `json:"supported_modes"`
	PreferredMode  Mode   `json:"preferred_mode"`
	SCMRights      bool   `json:"scm_rights"`
	ReusePort      bool   `json:"reuse_port"`
	ZeroDropFD     bool   `json:"zero_drop_fd"`
	Reason         string `json:"reason,omitempty"`
}

func (c Capability) Supports(mode Mode) bool {
	for _, m := range c.SupportedModes {
		if m == mode {
			return true
		}
	}
	return false
}

func Capabilities() Capability {
	return platformCapabilities()
}

func GracefulDrainCapability(reason string) Capability {
	if strings.TrimSpace(reason) == "" {
		reason = "graceful drain fallback without SCM_RIGHTS listener FD passing"
	}
	return Capability{
		Platform:       runtime.GOOS,
		SupportedModes: []Mode{ModeGracefulDrain},
		PreferredMode:  ModeGracefulDrain,
		SCMRights:      false,
		ReusePort:      false,
		ZeroDropFD:     false,
		Reason:         reason,
	}
}

type TransferMeta struct {
	Epoch uint64 `json:"epoch"`
	Addr  string `json:"addr"`
}

type Request struct {
	Epoch        uint64
	SocketPath   string
	Addr         string
	DrainTimeout time.Duration
	Listener     *net.TCPListener
	Drain        func(ctx context.Context) error
	InFlight     func() int64
}

type HandoffReceipt struct {
	Version          string        `json:"version"`
	Mode             Mode          `json:"mode"`
	Capability       Capability    `json:"capability"`
	Epoch            uint64        `json:"epoch"`
	Addr             string        `json:"addr,omitempty"`
	SocketPath       string        `json:"socket_path,omitempty"`
	FDTransferred    bool          `json:"fd_transferred"`
	ReusePortEnabled bool          `json:"reuse_port_enabled"`
	StartedAt        time.Time     `json:"started_at"`
	CompletedAt      time.Time     `json:"completed_at"`
	DrainDuration    time.Duration `json:"drain_duration"`
	DrainTimeout     time.Duration `json:"drain_timeout"`
	InFlightBefore   int64         `json:"in_flight_before"`
	InFlightAfter    int64         `json:"in_flight_after"`
	Dropped          int64         `json:"dropped"`
	ZeroDrop         bool          `json:"zero_drop"`
	Digest           string        `json:"digest"`
}

func (r HandoffReceipt) ComputeDigest() string {
	modes := make([]string, len(r.Capability.SupportedModes))
	for i, m := range r.Capability.SupportedModes {
		modes[i] = string(m)
	}
	canonical := fmt.Sprintf(
		"%s|%s|%s|%s|%s|%t|%t|%t|%d|%s|%s|%t|%t|%d|%d|%d|%d|%d|%d|%d|%t",
		r.Version,
		r.Mode,
		r.Capability.Platform,
		strings.Join(modes, ","),
		r.Capability.PreferredMode,
		r.Capability.SCMRights,
		r.Capability.ReusePort,
		r.Capability.ZeroDropFD,
		r.Epoch,
		r.Addr,
		r.SocketPath,
		r.FDTransferred,
		r.ReusePortEnabled,
		r.StartedAt.UTC().UnixNano(),
		r.CompletedAt.UTC().UnixNano(),
		r.DrainDuration.Nanoseconds(),
		r.DrainTimeout.Nanoseconds(),
		r.InFlightBefore,
		r.InFlightAfter,
		r.Dropped,
		r.ZeroDrop,
	)
	sum := sha256.Sum256([]byte(canonical))
	return hex.EncodeToString(sum[:])
}

func (r *HandoffReceipt) Seal() {
	if r.Version == "" {
		r.Version = ReceiptVersion
	}
	r.ZeroDrop = r.Dropped == 0 && r.InFlightAfter == 0
	r.Digest = r.ComputeDigest()
}

func (r HandoffReceipt) Verify() error {
	if r.Version != ReceiptVersion {
		return fmt.Errorf("%w: unexpected version %q", ErrInvalidReceipt, r.Version)
	}
	if !r.Mode.Valid() {
		return fmt.Errorf("%w: invalid mode %q", ErrInvalidReceipt, r.Mode)
	}
	if r.Epoch == 0 {
		return fmt.Errorf("%w: epoch must be > 0", ErrInvalidReceipt)
	}
	if r.StartedAt.IsZero() || r.CompletedAt.IsZero() || r.CompletedAt.Before(r.StartedAt) {
		return fmt.Errorf("%w: invalid timestamps", ErrInvalidReceipt)
	}
	if r.InFlightBefore < 0 || r.InFlightAfter < 0 || r.Dropped < 0 {
		return fmt.Errorf("%w: negative connection counters", ErrInvalidReceipt)
	}
	if r.FDTransferred && (r.Mode != ModeSCMRights || !r.Capability.SCMRights) {
		return fmt.Errorf("%w: fd_transferred cannot be true without scm-rights capability", ErrInvalidReceipt)
	}
	if r.ReusePortEnabled && !r.Capability.ReusePort {
		return fmt.Errorf("%w: reuse_port_enabled cannot be true without so-reuseport capability", ErrInvalidReceipt)
	}
	if r.ZeroDrop != (r.Dropped == 0 && r.InFlightAfter == 0) {
		return fmt.Errorf("%w: zero_drop mismatch", ErrInvalidReceipt)
	}
	if r.Digest == "" || r.Digest != r.ComputeDigest() {
		return fmt.Errorf("%w: digest mismatch", ErrInvalidReceipt)
	}
	return nil
}

type ListenerHandoff interface {
	Capabilities() Capability
	Handoff(ctx context.Context, req Request) (HandoffReceipt, error)
}

type epochTracker struct {
	mu        sync.Mutex
	lastEpoch uint64
}

func (e *epochTracker) LastEpoch() uint64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.lastEpoch
}

func (e *epochTracker) nextEpoch(requested uint64) (uint64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if requested == 0 {
		e.lastEpoch++
		return e.lastEpoch, nil
	}
	if requested <= e.lastEpoch {
		return 0, fmt.Errorf("%w: requested=%d last=%d", ErrNonMonotonicEpoch, requested, e.lastEpoch)
	}
	e.lastEpoch = requested
	return requested, nil
}

func nowUTC(clock func() time.Time) time.Time {
	if clock != nil {
		return clock().UTC()
	}
	return time.Now().UTC()
}

func resolveDrainTimeout(requested, fallback time.Duration) time.Duration {
	if requested > 0 {
		return requested
	}
	if fallback > 0 {
		return fallback
	}
	return DefaultDrainTimeout
}

func drainAndSeal(
	ctx context.Context,
	req Request,
	epoch uint64,
	mode Mode,
	capInfo Capability,
	fdTransferred bool,
	startedAt time.Time,
	inFlightBefore int64,
	drainTimeout time.Duration,
	clock func() time.Time,
) (HandoffReceipt, error) {
	addr := req.Addr
	if addr == "" && req.Listener != nil {
		addr = req.Listener.Addr().String()
	}
	drainErr := runDrain(ctx, drainTimeout, req.Drain)
	if req.Listener != nil {
		if cerr := req.Listener.Close(); cerr != nil && !errors.Is(cerr, net.ErrClosed) && drainErr == nil {
			drainErr = cerr
		}
	}
	completedAt := nowUTC(clock)
	if completedAt.Before(startedAt) {
		completedAt = startedAt
	}
	inFlightAfter := sampleInFlight(req.InFlight)
	dropped := inFlightAfter
	if dropped < 0 {
		dropped = 0
	}
	receipt := HandoffReceipt{
		Version:          ReceiptVersion,
		Mode:             mode,
		Capability:       capInfo,
		Epoch:            epoch,
		Addr:             addr,
		SocketPath:       req.SocketPath,
		FDTransferred:    fdTransferred,
		ReusePortEnabled: false,
		StartedAt:        startedAt,
		CompletedAt:      completedAt,
		DrainDuration:    completedAt.Sub(startedAt),
		DrainTimeout:     drainTimeout,
		InFlightBefore:   inFlightBefore,
		InFlightAfter:    inFlightAfter,
		Dropped:          dropped,
	}
	receipt.Seal()
	return receipt, drainErr
}

type GracefulDrainHandoff struct {
	DefaultDrainTimeout time.Duration
	Reason              string
	Clock               func() time.Time
	epochTracker
}

func (h *GracefulDrainHandoff) Capabilities() Capability {
	return GracefulDrainCapability(h.Reason)
}

func (h *GracefulDrainHandoff) Handoff(ctx context.Context, req Request) (HandoffReceipt, error) {
	if ctx == nil {
		return HandoffReceipt{}, fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	epoch, err := h.nextEpoch(req.Epoch)
	if err != nil {
		return HandoffReceipt{}, err
	}
	drainTimeout := resolveDrainTimeout(req.DrainTimeout, h.DefaultDrainTimeout)
	startedAt := nowUTC(h.Clock)
	inFlightBefore := sampleInFlight(req.InFlight)
	return drainAndSeal(ctx, req, epoch, ModeGracefulDrain, h.Capabilities(), false, startedAt, inFlightBefore, drainTimeout, h.Clock)
}

func listenTCP(ctx context.Context, lc *net.ListenConfig, network, addr string) (*net.TCPListener, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	if network == "" {
		network = "tcp"
	}
	ln, err := lc.Listen(ctx, network, addr)
	if err != nil {
		return nil, err
	}
	tcpLn, ok := ln.(*net.TCPListener)
	if !ok {
		_ = ln.Close()
		return nil, fmt.Errorf("%w: network %q did not yield *net.TCPListener", ErrInvalidConfig, network)
	}
	return tcpLn, nil
}

func NewDefault() ListenerHandoff {
	return newPlatformHandoff()
}

func ListenReusePort(ctx context.Context, network, addr string) (*net.TCPListener, bool, error) {
	return listenReusePort(ctx, network, addr)
}

func sampleInFlight(fn func() int64) int64 {
	if fn == nil {
		return 0
	}
	v := fn()
	if v < 0 {
		return 0
	}
	return v
}

func runDrain(ctx context.Context, timeout time.Duration, drain func(ctx context.Context) error) error {
	if drain == nil {
		return nil
	}
	drainCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	err := drain(drainCtx)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(drainCtx.Err(), context.DeadlineExceeded) {
			return fmt.Errorf("%w: %v", ErrDrainTimeout, err)
		}
		return err
	}
	return nil
}
