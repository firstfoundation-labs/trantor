package ctxplan

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// Span is one addressable unit of history the planner reasons over: SAFE metadata only —
// never the bytes of a sealed span (Descriptor is the extractive-or-sealed descriptor,
// exactly as recall.Page / memq.Cell record it). ctxplan defines it locally so the
// planner depends on NO mechanism package and builds as a self-contained leaf; an adapter
// that lowers a memq.Cell, a recall.Page, or a cdb.Frame into a Span is a thin,
// higher-tier follow-on (it imports both that package and ctxplan, so it lives above
// this leaf, not inside it).
type Span struct {
	ID         string `json:"id"`                   // stable address in the store (e.g. "span:3")
	Step       int    `json:"step"`                 // ordinal position in the history
	Role       string `json:"role,omitempty"`       // the producer (tool name, "user", "system")
	Descriptor string `json:"descriptor"`           // SAFE extractive/sealed descriptor; never sealed bytes
	Digest     string `json:"digest,omitempty"`     // content address — the recovery handle for an elided span
	Bytes      int64  `json:"bytes"`                // size (the token-cost proxy)
	Durability string `json:"durability,omitempty"` // turn | session | bounded | durable
	// EvidenceCluster groups a decisive fact with the local context needed to interpret it.
	// When any decisive span in a cluster is needed, the planner pays the cluster's minimum
	// evidence floor before spending the remaining budget on optional/background spans.
	EvidenceCluster string `json:"evidence_cluster,omitempty"`
	// EvidenceKind classifies a span's role in that cluster: decisive, support, current, or
	// optional. Unknown/empty stays optional; Attrs carries the same keys for adapters that
	// cannot grow the struct yet.
	EvidenceKind string            `json:"evidence_kind,omitempty"`
	Sealed       bool              `json:"sealed,omitempty"`     // quarantined by the trust gate — never resident
	Tombstoned   bool              `json:"tombstoned,omitempty"` // suppressed by context control — never resident
	Attrs        map[string]string `json:"attrs,omitempty"`      // open bag; Attrs["utility"] carries a learned outcome-utility if present
}

// Durability classes — the temporal axis from CONTEXT-IS-NOT-MEMORY.md, mirrored here as
// plain strings (ctxplan imports no mechanism package). A missing/unknown class normalizes
// to the shortest-lived one (turn) — the fail-closed default of the expire-by-default
// posture.
const (
	DurabilityTurn    = "turn"
	DurabilitySession = "session"
	DurabilityBounded = "bounded"
	DurabilityDurable = "durable"
)

// Evidence-kind classes. Only EvidenceDecisive triggers the cluster floor; the remaining
// kinds explain the local neighborhood that rides with it. Unknown classes normalize to
// EvidenceOptional so an adapter typo cannot force arbitrary context resident.
const (
	EvidenceOptional   = "optional"
	EvidencePinned     = "pinned_root"
	EvidenceCurrent    = "current"
	EvidenceDecisive   = "decisive"
	EvidenceSupport    = "support"
	EvidenceBackground = "background"
)

var durabilityRank = map[string]int{
	DurabilityTurn: 0, DurabilitySession: 1, DurabilityBounded: 2, DurabilityDurable: 3,
}

var evidenceKinds = map[string]bool{
	EvidenceOptional: true, EvidencePinned: true, EvidenceCurrent: true,
	EvidenceDecisive: true, EvidenceSupport: true, EvidenceBackground: true,
}

// NormDurability maps any class string to the canonical vocabulary, failing closed to turn
// for a missing/unknown value.
func NormDurability(s string) string {
	switch s {
	case DurabilityTurn, DurabilitySession, DurabilityBounded, DurabilityDurable:
		return s
	default:
		return DurabilityTurn
	}
}

// NormEvidenceKind maps any evidence-kind string into the closed vocabulary, failing
// closed to optional. The planner uses this only for residency priority, never trust.
func NormEvidenceKind(s string) string {
	switch s {
	case EvidenceOptional, EvidencePinned, EvidenceCurrent, EvidenceDecisive, EvidenceSupport, EvidenceBackground:
		return s
	default:
		return EvidenceOptional
	}
}

func durabilityRankOf(s string) int {
	switch s {
	case DurabilityDurable:
		return 3
	case DurabilityBounded:
		return 2
	case DurabilitySession:
		return 1
	default:
		return 0
	}
}

func durabilityAdmitMask(classes []string) uint8 {
	var m uint8
	for _, c := range classes {
		m |= uint8(1) << uint(durabilityRankOf(NormDurability(c)))
	}
	return m
}

// durabilityAdmitSet folds a list of durability classes into a NORMALIZED admit set — the
// lookup the durability tier (default index) and the deep area (layout) both build to filter
// the durable spans to the configured classes. Each class is run through NormDurability so an
// unknown class collapses to the same canonical key the spans are matched against.
func durabilityAdmitSet(classes []string) map[string]bool {
	admit := make(map[string]bool, len(classes))
	for _, c := range classes {
		admit[NormDurability(c)] = true
	}
	return admit
}

// ErrSealed is returned by a Store.Materialize that refuses a page-in because the span is
// quarantined by the trust gate. A real backend (a recall image, a memq backend) wraps its
// own seal error in this so a caller can branch on "the gate held" vs a lookup miss.
var ErrSealed = errors.New("ctxplan: span sealed by the trust gate")

// ErrTombstoned is returned by a Store.Materialize that refuses a page-in because the span
// was suppressed by context control. Tombstone is a SEPARATE gate from seal (recall.Resolve
// returns ErrTombstoned; memq's backend refuses both), and a Store MUST refuse a tombstoned
// span on the documented demand-page path — otherwise a span the planner elided as
// suppressed could be paged back in through the recovery handle, defeating the suppression.
var ErrTombstoned = errors.New("ctxplan: span suppressed by context control")

// Store is the history image the planner views: it supplies spans (SAFE metadata) and
// trust-gated byte access. Materialize is the gated page-in — a sealed/refused span
// returns an error wrapping ErrSealed, and its bytes never cross the gate. A real
// deployment backs this with a recall core image or a memq backend; the in-memory MemStore
// below is the zero-setup reference implementation for the demo and tests.
type Store interface {
	Spans(ctx context.Context) ([]Span, error)
	Materialize(ctx context.Context, id string) ([]byte, error)
}

// Rendered is one span materialized into the fresh history (its bytes paged in through the
// gate). Bytes/Tokens record the realized resident cost.
type Rendered struct {
	ID         string `json:"id"`
	Step       int    `json:"step"`
	Role       string `json:"role,omitempty"`
	Descriptor string `json:"descriptor,omitempty"`
	Bytes      int64  `json:"bytes"`
	Tokens     int    `json:"tokens"`
}

// Refusal is a selected span the gate declined to page in (sealed, or its bytes went
// missing) — reported, never rendered.
type Refusal struct {
	ID     string `json:"id"`
	Step   int    `json:"step"`
	Role   string `json:"role,omitempty"`
	Reason string `json:"reason"`
}

// Digest is the canonical content address (sha256 hex) — the same scheme recall/blob/memq
// use, so a ctxplan digest and a recall digest are interchangeable as recovery handles.
func Digest(b []byte) string {
	sum := sha256.Sum256(b)
	var hexBuf [sha256.Size * 2]byte
	hex.Encode(hexBuf[:], sum[:])
	return string(hexBuf[:])
}

var spanIDTable = func() [4096]string {
	var tbl [4096]string
	var buf []byte
	offsets := make([]int, 4097)
	for i := 0; i < 4096; i++ {
		offsets[i] = len(buf)
		buf = append(buf, "span:"...)
		buf = strconv.AppendInt(buf, int64(i), 10)
	}
	offsets[4096] = len(buf)
	backing := string(buf)
	for i := 0; i < 4096; i++ {
		tbl[i] = backing[offsets[i]:offsets[i+1]]
	}
	return tbl
}()

func spanID(n int) string {
	if n >= 0 && n < len(spanIDTable) {
		return spanIDTable[n]
	}
	return "span:" + strconv.Itoa(n)
}

func parseSpanIndex(id string) (int, bool) {
	if len(id) <= 5 || id[:5] != "span:" {
		return 0, false
	}
	n := 0
	for i := 5; i < len(id); i++ {
		c := id[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		if i == 5 && c == '0' && len(id) > 6 {
			return 0, false
		}
		next := n*10 + int(c-'0')
		if next < n {
			return 0, false
		}
		n = next
	}
	return n, true
}

// MemStore is the in-memory reference Store.
type MemStore struct {
	spans   []Span
	cas     map[string][]byte
	bodies  [][]byte
	digests []string
	slab    []byte
}

// NewMemStore returns an empty store.
func NewMemStore() *MemStore { return &MemStore{} }

func (m *MemStore) appendBlob(body []byte) []byte {
	if len(body) == 0 {
		return nil
	}
	if cap(m.slab)-len(m.slab) < len(body) {
		nextCap := cap(m.slab) * 2
		if nextCap < 8192 {
			nextCap = 8192
		}
		if nextCap > 262144 {
			nextCap = 262144
		}
		if nextCap < len(body) {
			nextCap = len(body)
		}
		m.slab = make([]byte, 0, nextCap)
	}
	start := len(m.slab)
	m.slab = append(m.slab, body...)
	end := len(m.slab)
	return m.slab[start:end:end]
}

// Add appends a span whose bytes are body, computing the digest and a safe descriptor (a
// sealed span gets a sealed-metadata descriptor, never its bytes). The id is assigned as
// "span:<n>" by insertion order.
func (m *MemStore) Add(role, durability string, body []byte, sealed bool) Span {
	idx := len(m.spans)
	sum := sha256.Sum256(body)
	var stack [320]byte
	hex.Encode(stack[:64], sum[:])
	var digest, desc string
	if sealed {
		buf := stack[:64]
		buf = append(buf, role...)
		buf = append(buf, ": [sealed: "...)
		buf = strconv.AppendInt(buf, int64(len(body)), 10)
		buf = append(buf, " bytes]"...)
		combined := string(buf)
		digest = combined[:64]
		desc = combined[64:]
	} else {
		line := headLineBytes(body, 120)
		if len(line) == 0 {
			digest = string(stack[:64])
			desc = role
		} else {
			need := 64 + len(role) + 2 + len(line)
			var buf []byte
			if need <= len(stack) {
				buf = stack[:64]
			} else {
				buf = make([]byte, 64, need)
				copy(buf, stack[:64])
			}
			buf = append(buf, role...)
			buf = append(buf, ':', ' ')
			buf = append(buf, line...)
			combined := string(buf)
			digest = combined[:64]
			desc = combined[64:]
		}
	}
	stored := m.appendBlob(body)
	m.bodies = append(m.bodies, stored)
	m.digests = append(m.digests, digest)
	s := Span{
		ID:         spanID(idx),
		Step:       idx,
		Role:       role,
		Descriptor: desc,
		Digest:     digest,
		Bytes:      int64(len(body)),
		Durability: NormDurability(durability),
		Sealed:     sealed,
	}
	m.spans = append(m.spans, s)
	return s
}

// Spans returns a snapshot of the span table (safe metadata only).
func (m *MemStore) Spans(_ context.Context) ([]Span, error) {
	out := make([]Span, len(m.spans))
	copy(out, m.spans)
	return out, nil
}

func (m *MemStore) materializeAt(idx int, id string) ([]byte, error) {
	s := &m.spans[idx]
	if s.Sealed {
		return nil, fmt.Errorf("%w: span %s", ErrSealed, id)
	}
	if s.Tombstoned {
		return nil, fmt.Errorf("%w: span %s", ErrTombstoned, id)
	}
	if idx < len(m.digests) && m.digests[idx] == s.Digest {
		b := m.bodies[idx]
		out := make([]byte, len(b))
		copy(out, b)
		return out, nil
	}
	for k, dg := range m.digests {
		if dg == s.Digest {
			b := m.bodies[k]
			out := make([]byte, len(b))
			copy(out, b)
			return out, nil
		}
	}
	if m.cas != nil {
		if b, ok := m.cas[s.Digest]; ok {
			out := make([]byte, len(b))
			copy(out, b)
			return out, nil
		}
	}
	return nil, fmt.Errorf("ctxplan: span %s bytes absent from CAS", id)
}

// Materialize pages a span's bytes in, refusing a sealed span (the trust gate).
func (m *MemStore) Materialize(_ context.Context, id string) ([]byte, error) {
	if idx, ok := parseSpanIndex(id); ok && idx < len(m.spans) && m.spans[idx].ID == id {
		return m.materializeAt(idx, id)
	}
	for i := range m.spans {
		if m.spans[i].ID == id {
			return m.materializeAt(i, id)
		}
	}
	return nil, fmt.Errorf("ctxplan: no span %s", id)
}

// descriptorOf builds a real extractive descriptor for a benign body: the role plus the
// first non-empty line, bounded — the recall.descriptorOf shape, kept local.
func descriptorOf(role string, body []byte) string {
	line := headLineBytes(body, 120)
	if len(line) == 0 {
		return role
	}
	var stack [192]byte
	need := len(role) + 2 + len(line)
	var buf []byte
	if need <= len(stack) {
		buf = stack[:0]
	} else {
		buf = make([]byte, 0, need)
	}
	buf = append(buf, role...)
	buf = append(buf, ':', ' ')
	buf = append(buf, line...)
	return string(buf)
}

func headLineBytes(b []byte, max int) []byte {
	s := bytes.TrimSpace(b)
	if i := bytes.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	s = bytes.TrimSpace(s)
	if len(s) > max {
		s = s[:max]
	}
	return s
}

func headLine(b []byte, max int) string {
	s := strings.TrimSpace(string(b))
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	s = strings.TrimSpace(s)
	if len(s) > max {
		s = s[:max]
	}
	return s
}
