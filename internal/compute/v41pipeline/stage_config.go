// SPDX-License-Identifier: Apache-2.0

package v41pipeline

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	EnvPPStages           = "TRANTOR_V41_PP_STAGES"
	EnvPPStageIndex       = "TRANTOR_V41_PP_STAGE_INDEX"
	EnvPPRole             = "TRANTOR_V41_PP_ROLE"
	EnvPPListen           = "TRANTOR_V41_PP_LISTEN"
	EnvPPDownstream       = "TRANTOR_V41_PP_DOWNSTREAM"
	EnvPPReturnListen     = "TRANTOR_V41_PP_RETURN_LISTEN"
	EnvPPFirstStageAddr   = "TRANTOR_V41_PP_FIRST_STAGE"
	EnvPPWireDType        = "TRANTOR_V41_PP_WIRE_DTYPE"
	EnvPPModelSHA256      = "TRANTOR_V41_PP_MODEL_SHA256"
	EnvPPQuantID          = "TRANTOR_V41_PP_QUANT_ID"
	EnvPPHandshakeTimeout = "TRANTOR_V41_PP_HANDSHAKE_TIMEOUT"
	EnvPPQueueDepth       = "TRANTOR_V41_PP_QUEUE_DEPTH"
	EnvPPRequireEngram    = "TRANTOR_V41_PP_REQUIRE_ENGRAM"
	EnvPPNodes            = "TRANTOR_V41_PP_NODES"

	RoleHead        = "head"
	RoleWorker      = "worker"
	RoleCoordinator = "coordinator"

	DefaultHandshakeTimeout = 30 * time.Second
	DefaultQueueDepth       = 4
	DefaultDialRetryBackoff = 50 * time.Millisecond
	DefaultHeadListenAddr   = "127.0.0.1:0"
)

func ParseWireDType(raw string) (WireDType, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "bf16", "bfloat16":
		return DTypeBF16, nil
	case "fp16", "f16", "float16":
		return DTypeFP16, nil
	case "q8", "q8_0", "int8":
		return DTypeQ8, nil
	case "fp32", "f32", "float32":
		return DTypeFP32, nil
	default:
		return 0, fmt.Errorf("%w: %q (want bf16|fp16|q8|fp32)", ErrUnsupportedDType, raw)
	}
}

func ParseModelSHA256(raw string) ([32]byte, error) {
	var out [32]byte
	s := strings.TrimSpace(raw)
	if s == "" {
		return out, nil
	}
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != 32 {
		return out, fmt.Errorf("%w: invalid model sha256 hex %q", ErrInvalidStageConfig, raw)
	}
	copy(out[:], b)
	return out, nil
}

type StageNodeConfig struct {
	Enabled               bool
	Stages                int
	StageIndex            int
	Role                  string
	ListenAddr            string
	DownstreamAddr        string
	CoordinatorReturnAddr string
	FirstStageAddr        string
	WireDType             WireDType
	QuantID               string
	ModelSHA256           [32]byte
	RequireEngram         bool
	QueueDepth            int
	HandshakeTimeout      time.Duration
	Nodes                 []NodeBudget
}

func StageNodeConfigFromEnv(getenv func(string) string) (StageNodeConfig, error) {
	if getenv == nil {
		return StageNodeConfig{}, nil
	}
	rawStages := strings.TrimSpace(getenv(EnvPPStages))
	if rawStages == "" {
		return StageNodeConfig{}, nil
	}
	stages, err := strconv.Atoi(rawStages)
	if err != nil {
		return StageNodeConfig{}, fmt.Errorf("%w: %s=%q: %v", ErrInvalidStageConfig, EnvPPStages, rawStages, err)
	}
	if stages <= 1 {
		return StageNodeConfig{Enabled: false, Stages: stages}, nil
	}

	cfg := StageNodeConfig{
		Enabled:               true,
		Stages:                stages,
		Role:                  strings.ToLower(strings.TrimSpace(getenv(EnvPPRole))),
		ListenAddr:            strings.TrimSpace(getenv(EnvPPListen)),
		DownstreamAddr:        strings.TrimSpace(getenv(EnvPPDownstream)),
		CoordinatorReturnAddr: strings.TrimSpace(getenv(EnvPPReturnListen)),
		FirstStageAddr:        strings.TrimSpace(getenv(EnvPPFirstStageAddr)),
		QuantID:               strings.TrimSpace(getenv(EnvPPQuantID)),
		RequireEngram:         true,
		QueueDepth:            DefaultQueueDepth,
		HandshakeTimeout:      DefaultHandshakeTimeout,
	}

	if rawIdx := strings.TrimSpace(getenv(EnvPPStageIndex)); rawIdx != "" {
		idx, err := strconv.Atoi(rawIdx)
		if err != nil {
			return StageNodeConfig{}, fmt.Errorf("%w: %s=%q: %v", ErrInvalidStageConfig, EnvPPStageIndex, rawIdx, err)
		}
		cfg.StageIndex = idx
	}

	dtype, err := ParseWireDType(getenv(EnvPPWireDType))
	if err != nil {
		return StageNodeConfig{}, err
	}
	cfg.WireDType = dtype

	if rawSHA := strings.TrimSpace(getenv(EnvPPModelSHA256)); rawSHA != "" {
		sha, err := ParseModelSHA256(rawSHA)
		if err != nil {
			return StageNodeConfig{}, err
		}
		cfg.ModelSHA256 = sha
	}

	if rawTO := strings.TrimSpace(getenv(EnvPPHandshakeTimeout)); rawTO != "" {
		d, err := time.ParseDuration(rawTO)
		if err != nil || d <= 0 {
			return StageNodeConfig{}, fmt.Errorf("%w: %s=%q", ErrInvalidStageConfig, EnvPPHandshakeTimeout, rawTO)
		}
		cfg.HandshakeTimeout = d
	}

	if rawQD := strings.TrimSpace(getenv(EnvPPQueueDepth)); rawQD != "" {
		qd, err := strconv.Atoi(rawQD)
		if err != nil || qd < 1 {
			return StageNodeConfig{}, fmt.Errorf("%w: %s=%q", ErrInvalidStageConfig, EnvPPQueueDepth, rawQD)
		}
		cfg.QueueDepth = qd
	}

	if rawReq := strings.ToLower(strings.TrimSpace(getenv(EnvPPRequireEngram))); rawReq != "" {
		switch rawReq {
		case "0", "false", "off", "no":
			cfg.RequireEngram = false
		case "1", "true", "on", "yes":
			cfg.RequireEngram = true
		default:
			return StageNodeConfig{}, fmt.Errorf("%w: %s=%q", ErrInvalidStageConfig, EnvPPRequireEngram, rawReq)
		}
	}

	if rawNodes := strings.TrimSpace(getenv(EnvPPNodes)); rawNodes != "" {
		parts := strings.Split(rawNodes, ",")
		nodes := make([]NodeBudget, 0, len(parts))
		for _, p := range parts {
			name := strings.TrimSpace(p)
			if name == "" {
				continue
			}
			nodes = append(nodes, NodeBudget{
				Name:      name,
				VRAMBytes: DefaultAegisVRAMBytes,
				RAMBytes:  DefaultAegisRAMBytes,
			})
		}
		cfg.Nodes = nodes
	}

	cfg.NormalizeDefaults()
	if err := cfg.Validate(); err != nil {
		return StageNodeConfig{}, err
	}
	return cfg, nil
}

func (c *StageNodeConfig) NormalizeDefaults() {
	if !c.Enabled {
		return
	}
	if c.Role == "" {
		if c.StageIndex == 0 {
			c.Role = RoleHead
		} else {
			c.Role = RoleWorker
		}
	}
	if c.WireDType == 0 {
		c.WireDType = DTypeBF16
	}
	if c.QuantID == "" {
		c.QuantID = "IQ2_XXS"
	}
	if c.QueueDepth < 1 {
		c.QueueDepth = DefaultQueueDepth
	}
	if c.HandshakeTimeout <= 0 {
		c.HandshakeTimeout = DefaultHandshakeTimeout
	}
	if len(c.Nodes) == 0 && c.Stages > 0 {
		c.Nodes = DefaultNodeBudgets(c.Stages)
	}
	if c.Role == RoleHead {
		if c.ListenAddr == "" {
			c.ListenAddr = DefaultHeadListenAddr
		}
		if c.FirstStageAddr == "" && !strings.HasSuffix(c.ListenAddr, ":0") {
			c.FirstStageAddr = c.ListenAddr
		}
	}
}

func DefaultNodeBudgets(stages int) []NodeBudget {
	if stages == DefaultV41PPStages {
		return []NodeBudget{
			{Name: "aegis", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
			{Name: "aegis2", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
			{Name: "aegis3", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
		}
	}
	nodes := make([]NodeBudget, stages)
	for i := 0; i < stages; i++ {
		nodes[i] = NodeBudget{
			Name:      fmt.Sprintf("stage%d", i),
			VRAMBytes: DefaultAegisVRAMBytes,
			RAMBytes:  DefaultAegisRAMBytes,
		}
	}
	return nodes
}

func (c StageNodeConfig) Validate() error {
	if !c.Enabled {
		return nil
	}
	if c.Stages < 2 {
		return fmt.Errorf("%w: stages=%d (must be >= 2 when enabled)", ErrInvalidStageConfig, c.Stages)
	}
	if !c.WireDType.Valid() {
		return fmt.Errorf("%w: %d", ErrUnsupportedDType, c.WireDType)
	}
	switch c.Role {
	case RoleHead, RoleWorker, RoleCoordinator:
	default:
		return fmt.Errorf("%w: unsupported role %q (want head|worker|coordinator)", ErrInvalidStageConfig, c.Role)
	}
	if c.Role != RoleCoordinator {
		if c.StageIndex < 0 || c.StageIndex >= c.Stages {
			return fmt.Errorf("%w: stage index %d out of [0,%d)", ErrInvalidStageConfig, c.StageIndex, c.Stages)
		}
		if c.ListenAddr == "" {
			return fmt.Errorf("%w: stage %d requires listen address", ErrInvalidStageConfig, c.StageIndex)
		}
		if c.DownstreamAddr == "" {
			return fmt.Errorf("%w: stage %d requires downstream address", ErrInvalidStageConfig, c.StageIndex)
		}
	}
	if c.Role == RoleHead || c.Role == RoleCoordinator {
		if c.CoordinatorReturnAddr == "" {
			return fmt.Errorf("%w: role %q requires coordinator return listen address", ErrInvalidStageConfig, c.Role)
		}
		if c.Role == RoleCoordinator && c.FirstStageAddr == "" {
			return fmt.Errorf("%w: role %q requires first-stage address", ErrInvalidStageConfig, c.Role)
		}
	}
	if len(c.Nodes) != 0 && len(c.Nodes) != c.Stages {
		return fmt.Errorf("%w: node count %d != stages %d", ErrInvalidStageConfig, len(c.Nodes), c.Stages)
	}
	return nil
}

func (c StageNodeConfig) PartitionConfig(modelSHA [32]byte, numLayers, hiddenDim, mhcStreams int, engramLayers []int, engramBytes map[int]int64) StagePartitionConfig {
	sha := c.ModelSHA256
	if sha == ([32]byte{}) {
		sha = modelSHA
	}
	base := DefaultAegisPP3Config(sha, c.QuantID)
	base.WireDType = c.WireDType
	base.RequireEngramShards = c.RequireEngram
	if numLayers > 0 {
		base.NumLayers = numLayers
	}
	if hiddenDim > 0 {
		base.HiddenDim = hiddenDim
	}
	if mhcStreams > 0 {
		base.MHCStreams = mhcStreams
	}
	if len(c.Nodes) > 0 {
		base.Nodes = append([]NodeBudget(nil), c.Nodes...)
	} else if c.Stages > 0 {
		base.Nodes = DefaultNodeBudgets(c.Stages)
	}
	if len(engramLayers) > 0 {
		base.EngramLayers = append([]int(nil), engramLayers...)
		if engramBytes != nil {
			base.EngramShardBytes = make(map[int]int64, len(engramBytes))
			for k, v := range engramBytes {
				base.EngramShardBytes[k] = v
			}
		}
	} else if !c.RequireEngram {
		base.EngramLayers = nil
		base.EngramShardBytes = nil
	}
	return base
}

func DialStageTransportWithRetry(ctx context.Context, addr string, localSpec HandshakeSpec, retryInterval time.Duration) (*StageTransport, error) {
	if retryInterval <= 0 {
		retryInterval = DefaultDialRetryBackoff
	}
	for {
		t, err := DialStageTransport(ctx, addr, localSpec)
		if err == nil {
			return t, nil
		}
		if errors.Is(err, ErrHandshakeMismatch) ||
			errors.Is(err, ErrMissingEngramShard) ||
			errors.Is(err, ErrUnsupportedDType) ||
			errors.Is(err, ErrCorruptFrame) ||
			errors.Is(err, context.Canceled) ||
			errors.Is(err, context.DeadlineExceeded) {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		timer := time.NewTimer(retryInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}

func DialCoordinatorLinks(
	ctx context.Context,
	plan PipelineStagePlan,
	firstStageAddr string,
	returnLn net.Listener,
	requireEngram bool,
	timeout time.Duration,
) (*PipelineCoordinator, error) {
	pp := len(plan.Stages)
	if pp < 1 {
		return nil, fmt.Errorf("%w: empty plan", ErrInvalidStageConfig)
	}
	if returnLn == nil {
		return nil, fmt.Errorf("%w: nil coordinator return listener", ErrInvalidStageConfig)
	}
	toFirstSpec, err := LinkHandshakeSpec(plan, -1, 0, requireEngram)
	if err != nil {
		return nil, err
	}
	fromLastSpec, err := LinkHandshakeSpec(plan, pp-1, pp, requireEngram)
	if err != nil {
		return nil, err
	}
	if timeout <= 0 {
		timeout = DefaultHandshakeTimeout
	}

	linkCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var (
		toFirst, fromLast  *StageTransport
		dialErr, acceptErr error
		wg                 sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		toFirst, dialErr = DialStageTransportWithRetry(linkCtx, firstStageAddr, toFirstSpec, DefaultDialRetryBackoff)
		if dialErr != nil {
			cancel()
		}
	}()
	go func() {
		defer wg.Done()
		fromLast, acceptErr = AcceptStageTransportContext(linkCtx, returnLn, fromLastSpec, timeout)
		if acceptErr != nil {
			cancel()
		}
	}()
	wg.Wait()

	if dialErr != nil || acceptErr != nil {
		if toFirst != nil {
			_ = toFirst.Close()
		}
		if fromLast != nil {
			_ = fromLast.Close()
		}
		if errors.Is(dialErr, ErrHandshakeMismatch) {
			return nil, dialErr
		}
		if errors.Is(acceptErr, ErrHandshakeMismatch) {
			return nil, acceptErr
		}
		if dialErr != nil {
			return nil, dialErr
		}
		return nil, acceptErr
	}

	return NewPipelineCoordinator(plan, toFirst, fromLast), nil
}
