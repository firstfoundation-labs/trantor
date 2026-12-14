package agent

import (
	"time"

	"firstfoundation.si/trantor/internal/chatabi"
)

type KVMemoryStats = chatabi.KVMemoryStats
type KVMemoryReporter = chatabi.KVMemoryReporter

// RequestMemoryDemand is one row from the most recent local request memory plan.
// It mirrors compute.MemoryDemand without making gateway depend on compute types.
type RequestMemoryDemand struct {
	Class  string
	Scope  string
	DType  string
	Bytes  int64
	Detail string
}

type RequestMemoryCapacity struct {
	Scope      string
	TotalBytes int64
	FreeBytes  int64
	Known      bool
	FreeKnown  bool
}

// RequestMemoryStats is the optional planner-owned snapshot of the last in-kernel
// request admission plan. It reports successful plans too, so request memory pressure
// is visible before an OOM happens.
type RequestMemoryStats struct {
	Observed      bool
	Backend       string
	PromptTokens  int
	MaxNewTokens  int
	PlannedTokens int
	HeadroomRatio float64
	MemoryPlan    []RequestMemoryDemand
	Capacities    []RequestMemoryCapacity
}

// RequestMemoryReporter is implemented by local planners that can report their last
// request-time memory plan. Proxy planners do not implement it, so the gateway emits no
// local request-memory series for upstream providers.
type RequestMemoryReporter interface {
	RequestMemoryStats() RequestMemoryStats
}

// InKernelOOMRetryClassStats is one bounded-label row for decode retries that were
// attempted after a local in-kernel device allocation OOM.
type InKernelOOMRetryClassStats struct {
	Class           string
	Attempts        uint64
	Successes       uint64
	Failures        uint64
	LastFailedBytes uint64
	LastSite        string
}

// InKernelOOMRetryStats is the optional planner-owned snapshot of idle-pool trim retries
// after in-kernel device allocation OOMs. It is intentionally class-bucketed; allocator
// sites stay out of Prometheus labels and are exposed only in debug output.
type InKernelOOMRetryStats struct {
	Backend string
	Rows    []InKernelOOMRetryClassStats
}

// InKernelOOMRetryReporter is implemented by local planners that can report in-kernel
// OOM retry attempts. Proxy planners do not implement it.
type InKernelOOMRetryReporter interface {
	InKernelOOMRetryStats() InKernelOOMRetryStats
}

// InKernelMemoryPressureTrimClassStats is one bounded-label row for proactive
// memory-pressure trims before a served in-kernel device decode enters allocation-heavy
// work. "resolved" means a capacity-precheck refusal fit after the trim.
type InKernelMemoryPressureTrimClassStats struct {
	Scope           string
	Class           string
	Reason          string
	Attempts        uint64
	Trimmed         uint64
	NoHooks         uint64
	Resolved        uint64
	LastWantBytes   uint64
	LastBudgetBytes uint64
	LastMarginBytes int64
}

// InKernelMemoryPressureTrimStats reports proactive idle-pool trims triggered by
// known request-memory pressure. It is separate from OOM retry stats: these happen
// before decode allocation, not after a recovered DeviceAllocError.
type InKernelMemoryPressureTrimStats struct {
	Backend string
	Rows    []InKernelMemoryPressureTrimClassStats
}

// InKernelMemoryPressureTrimReporter is implemented by local planners that can
// report proactive memory-pressure trims. Proxy planners do not implement it.
type InKernelMemoryPressureTrimReporter interface {
	InKernelMemoryPressureTrimStats() InKernelMemoryPressureTrimStats
}

// DeviceTransientPoolStats is the device backend's request-transient reuse pool.
type DeviceTransientPoolStats struct {
	Backend         string
	PooledBuffers   int64
	PooledBytes     int64
	PeakPooledBytes int64
}

// DeviceTransientPoolReporter is implemented by local planners; ok is false when
// the planner's backend keeps no transient pool, which surfaces render as absent.
type DeviceTransientPoolReporter interface {
	DeviceTransientPool() (DeviceTransientPoolStats, bool)
}

// TransientPoolBackend is the optional compute-backend side of the reporter. It
// returns primitives so internal/compute need not import this package.
type TransientPoolBackend interface {
	TransientPoolStats() (pooledBuffers, pooledBytes, peakPooledBytes int64)
}

// PagedPrefixReporter is implemented by local device planners whose paged prefix page
// ledger is wired; ok is false when none is, which surfaces render as absent.
type PagedPrefixReporter interface {
	PagedPrefixTelemetry() (InKernelPagedPrefixTelemetry, bool)
}

// MoEResidencyReporter is implemented by local planners that can report activated-expert
// residency across the requests they served (R6, #5617). Proxy planners do not implement it, so
// the gateway emits no local MoE-residency series for upstream providers.
//
// Unlike the reporters above it has a second silence: a local planner whose operator declared no
// expert budget builds no ring, so its ledger stays at Requests==0 forever. Surfaces must render
// that as "not engaged" — an absent block — rather than as a ring reporting zero hits, which is
// what a row of zeros reads like on a dashboard.
type MoEResidencyReporter interface {
	MoEResidencyStats() MoEResidencyLedger
}

// NativePhase is the CLOSED vocabulary of observed native-runtime phase boundaries. A phase
// token is never free text: a surface can enumerate these, and a value it did not mint is a
// bug, not a new state. Values are emitted only at real phase transitions on the serve path,
// never per token.
type NativePhase string

const (
	// NativePhasePrefill spans the prompt-computation phase (s.Prefill plus the divergent
	// suffix), from just before the first prompt token is computed to the logits that seed decode.
	NativePhasePrefill NativePhase = "native_phase_prefill"
	// NativePhaseDecode spans the speculative/autoregressive decode loop.
	NativePhaseDecode NativePhase = "native_phase_decode"
	// NativePhaseTerminal marks the end of the turn, whether it completed or errored.
	NativePhaseTerminal NativePhase = "native_phase_terminal"
)

// String renders the phase token. It is the accessor a surface uses to emit the closed
// vocabulary value into a metric label or a log line without re-typing the literal.
func (p NativePhase) String() string { return string(p) }

// nativePhaseKnown reports whether tok is a member of the closed NativePhase vocabulary.
func nativePhaseKnown(tok NativePhase) bool {
	switch tok {
	case NativePhasePrefill, NativePhaseDecode, NativePhaseTerminal:
		return true
	default:
		return false
	}
}

// NativePhaseObservation is the optional planner-owned record of the most recent native-phase
// transition observed for one request. It is bound to the request trace id, so a prefill that
// dies before any provider usage can still be attributed to the phase that was running.
// TraceID is empty when the request carried no trace id (never fabricated).
type NativePhaseObservation struct {
	TraceID   string
	Phase     NativePhase
	At        time.Time
	Elapsed   time.Duration
	Completed bool
	FirstDraw *NativeFirstDrawObservation `json:"first_draw,omitempty"`
	UpdatedAt time.Time
}

// NativeFirstDrawObservation describes the first sampled token, before stop
// filtering. TokenID is absent when no draw occurred; token zero is valid.
type NativeFirstDrawObservation struct {
	ResolvedOutputCeiling int    `json:"resolved_output_ceiling"`
	Observed              bool   `json:"observed"`
	TokenID               *int   `json:"token_id,omitempty"`
	Classification        string `json:"classification"`
}

// NativeLatestPhaseReporter exposes one actual latest native observation without
// requiring a live harness session. Unsupported planners report unavailable.
type NativeLatestPhaseReporter interface {
	LatestNativePhaseObservation() (NativePhaseObservation, bool)
}

// NativePhaseReporter is implemented by local planners that observe native phase transitions.
// Proxy planners do not implement it, so a surface emits no phase series for upstream providers.
type NativePhaseReporter interface {
	NativePhaseObservation(traceID string) (NativePhaseObservation, bool)
}

// WeightResidency is a gateway-neutral snapshot of the resident WEIGHT bytes a local
// planner's model holds, split by resident store (trantor#13567). It mirrors
// model.ResidentReport without making gateway depend on model types. Byte fields are
// resident host bytes; the packed embedding stores are reported per format so a tied
// Q6_K token table (one copy serving gather AND head) is distinguishable from the
// legacy tied two-copy layout (TiedEmbedF32Bytes + TiedHeadQ8Bytes, both non-zero).
type WeightResidency struct {
	TotalResidentBytes  int64   `json:"total_resident_bytes"`
	F32Bytes            int64   `json:"f32_bytes"`
	Q8Bytes             int64   `json:"q8_bytes"`
	Q4KBytes            int64   `json:"q4k_bytes"`
	KQuantBytes         int64   `json:"kquant_bytes"`
	Q2Bytes             int64   `json:"q2_bytes"`
	Q2KEmbedBytes       int64   `json:"q2k_embed_bytes"`
	PQ2EmbedBytes       int64   `json:"pq2_embed_bytes"`
	Q4KEmbedBytes       int64   `json:"q4k_embed_bytes"`
	Q6KEmbedBytes       int64   `json:"q6k_embed_bytes"`
	TiedEmbedF32Bytes   int64   `json:"tied_embed_f32_bytes"`
	TiedHeadQ8Bytes     int64   `json:"tied_head_q8_bytes"`
	DecodeBytesPerToken int64   `json:"decode_bytes_per_token"`
	DecodeGiBPerToken   float64 `json:"decode_gib_per_token"`
	// LMHead is the LIVE head route (metal-q6k, cpu-q6k, cpu-q8, ...). It is re-read on
	// every report because a later Metal residency promotion can move the head.
	LMHead string `json:"lm_head"`
	// The resident-vs-file receipt (model.WeightResidencyReceipt): weight bytes resident
	// on the serving backend against the GGUF payload, and the requantizations behind any
	// gap. Omitted when the serve recorded no file size.
	FileWeightBytes     int64   `json:"file_weight_bytes,omitempty"`
	ResidentWeightBytes int64   `json:"resident_weight_bytes,omitempty"`
	ResidentToFileRatio float64 `json:"resident_to_file_ratio,omitempty"`
	RequantizedTypes    string  `json:"requantized_types,omitempty"` // comma-joined; keeps the struct comparable
	RequantizedDegraded bool    `json:"requantized_degraded,omitempty"`
}

// WeightResidencyReporter is implemented by local planners that hold a loaded model and
// can report its resident weight bytes. ok=false (or a planner that does not implement
// it — proxy/mock) means the surface omits the block rather than publishing fake zeros.
type WeightResidencyReporter interface {
	WeightResidency() (WeightResidency, bool)
}
