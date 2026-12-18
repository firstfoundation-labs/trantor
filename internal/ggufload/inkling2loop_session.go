package ggufload

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/model"
)

// Inkling2LoopResidentContext is the token capacity (prompt plus generated) of one
// resident device session (TRANTOR_INKLING2_CTX, default 4096), already clamped to the
// bound of the build's resident backend; the host path has no fixed bound.
var Inkling2LoopResidentContext = inkling2ResidentCtx

// Inkling2LoopSession is one request's decode state over a fresh KV cache.
// Prefill consumes the whole prompt and returns the greedy next token; Step
// consumes one token and returns the greedy next token. A resident session
// captures a CUDA graph bound to the OS thread that first steps it, so every
// call on one session must come from a single locked thread. A Prefill that ctx
// ends leaves the session partly consumed; the caller must drop it, not reuse it.
type Inkling2LoopSession interface {
	Prefill(ctx context.Context, prompt []int) (int, error)
	Step(token int) (int, error)
	Close() error
}

// Inkling2LoopLogitSession is an optional interface implemented by sessions
// that expose the softcapped logits from the most recent Prefill or Step call
// for host-side non-greedy sampling.
type Inkling2LoopLogitSession interface {
	LastLogits() ([]float32, error)
}

// Inkling2LoopRewinder is implemented by sessions that can keep their cache across
// requests. Prefill may be called repeatedly to append; Pos advances by the tokens
// consumed. Restore returns to exactly the state saved by the last Checkpoint and
// keeps that checkpoint as long as at most horizon tokens ran since it; Reset returns to position 0 with fresh history, keeps
// device buffers, and drops the checkpoint.
type Inkling2LoopRewinder interface {
	Pos() int
	Checkpoint(horizon int) error
	Restore() error
	Reset() error
}

// Inkling2LoopSnapshotter is an optional interface implemented by sessions that
// can capture and restore a portable Inkling2StateSnapshot at a snapshot boundary.
type Inkling2LoopSnapshotter interface {
	SnapshotState(boundary model.Inkling2SnapshotBoundary, horizon int, modelIdentity string) (*model.Inkling2StateSnapshot, error)
	RestoreState(snap *model.Inkling2StateSnapshot) error
}

// Inkling2LoopVisitSnapshotter is implemented by scalar Inkling-2 sessions that
// can capture their full KV, conv, and local-ring state into host RAM so an idle
// slot can park off-device and later reload through a verified restore.
// RestoreVisitStateSnapshot fails closed with a typed error so callers fall back
// to cold prefill on mismatch or corruption.
type Inkling2LoopVisitSnapshotter interface {
	CaptureVisitStateSnapshot() (*model.Inkling2VisitStateSnapshot, error)
	RestoreVisitStateSnapshot(snap *model.Inkling2VisitStateSnapshot) error
}

func inkling2ModelID(m *Inkling2LoopModel) string {
	if m == nil {
		return ""
	}
	if m.path != "" {
		return m.Arch + ":" + m.path
	}
	return m.Arch
}

// Inkling2LoopSpecSession extends Inkling2LoopSession with batched speculative
// verification and drafting for greedy decoding in trantor serve.
type Inkling2LoopSpecSession interface {
	Inkling2LoopSession
	SpecMaxDraft() int
	SpecPlainUsesVerify() bool
	SpecStart(prompt []int) error
	SpecWarm(next int) error
	SpecDraft(history []int, k int) []int
	SpecVerify(tokens []int) ([]int, error)
	SpecCommitVerify(T, keep int) error
	SpecObserve(fed []int, keep int) error
	SpecObserveCost(width int, took time.Duration)
}

// NewInkling2LoopSession opens a session on the resident device forward when the
// backend and weights qualify, else on the host-driven forward.
func NewInkling2LoopSession(m *Inkling2LoopModel, be compute.Backend) (Inkling2LoopSession, error) {
	if inkling2ResidentEligible(m, be) {
		s, err := newInkling2Resident(m, be)
		if err != nil {
			return nil, err
		}
		return &inkling2ResidentSession{s: s, modelID: inkling2ModelID(m)}, nil
	}
	return newInkling2HostSession(m, be)
}

type inkling2HostSession struct {
	h          *model.Inkling2LoopHost
	modelID    string
	metal      bool
	recycle    func()
	ck         *model.Inkling2LoopHostState
	lastLogits []float32
}

func newInkling2HostSession(m *Inkling2LoopModel, be compute.Backend) (*inkling2HostSession, error) {
	h, err := model.NewInkling2LoopHost(m.HP, m.Weights)
	if err != nil {
		return nil, err
	}
	_, metal := m.Weights.Batcher.(*inkling2MetalBatch)
	s := &inkling2HostSession{h: h, modelID: inkling2ModelID(m), metal: metal, recycle: func() {}}
	if r, ok := be.(interface{ Recycle() }); ok {
		s.recycle = r.Recycle
	}
	return s, nil
}

func (s *inkling2HostSession) Prefill(ctx context.Context, prompt []int) (int, error) {
	if len(prompt) == 0 {
		return 0, fmt.Errorf("inkling2_loop: empty prompt")
	}
	var logits []float32
	var err error
	if s.metal {
		if logits, err = Inkling2LoopPrefill(ctx, s.h, prompt); err != nil {
			return 0, err
		}
		s.lastLogits = logits
		return inkling2Argmax(logits), nil
	}
	for i, t := range prompt {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if logits, err = Inkling2LoopPrefillToken(s.h, t, i == len(prompt)-1); err != nil {
			return 0, err
		}
		s.recycle()
	}
	s.lastLogits = logits
	return inkling2Argmax(logits), nil
}

func (s *inkling2HostSession) Step(token int) (int, error) {
	logits, err := Inkling2LoopStep(s.h, token)
	if err != nil {
		return 0, err
	}
	s.recycle()
	s.lastLogits = logits
	return inkling2Argmax(logits), nil
}

func (s *inkling2HostSession) LastLogits() ([]float32, error) {
	if len(s.lastLogits) == 0 {
		return nil, fmt.Errorf("inkling2_loop: no logits available before Prefill or Step")
	}
	return s.lastLogits, nil
}

func (s *inkling2HostSession) Close() error { return nil }

// CaptureVisitStateSnapshot copies the host session's full KV, local-ring, and
// short-conv state into host RAM. Metal host sessions are refused.
func (s *inkling2HostSession) CaptureVisitStateSnapshot() (*model.Inkling2VisitStateSnapshot, error) {
	if s == nil || s.metal {
		return nil, fmt.Errorf("%w: metal host sessions do not allow state snapshots", model.ErrInkling2SnapshotUnavailable)
	}
	if s.h == nil {
		return nil, fmt.Errorf("%w: nil host session", model.ErrInkling2SnapshotInvalid)
	}
	return s.h.CaptureVisitStateSnapshot(s.modelID, 0, model.Inkling2DefaultSnapshotBoundary)
}

// RestoreVisitStateSnapshot verifies snap against this host session's model
// identity and geometry, then installs its full state. On any error, the session
// is left untouched so the caller can fall back to cold prefill.
func (s *inkling2HostSession) RestoreVisitStateSnapshot(snap *model.Inkling2VisitStateSnapshot) error {
	if s == nil || s.metal {
		return fmt.Errorf("%w: metal host sessions do not allow state snapshots", model.ErrInkling2SnapshotUnavailable)
	}
	if s.h == nil {
		return fmt.Errorf("%w: nil host session", model.ErrInkling2SnapshotInvalid)
	}
	if err := s.h.RestoreVisitStateSnapshot(snap, s.modelID); err != nil {
		return err
	}
	s.ck = nil
	s.lastLogits = nil
	return nil
}

// inkling2Argmax keeps the lowest index on ties, matching the device argmax.
func inkling2Argmax(logits []float32) int {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

type inkling2ResidentSession struct {
	s           *inkling2Resident
	modelID     string
	ck          *ink2Rewind
	devOwner    *Inkling2Device
	specDepth   int
	specDrafter inkling2Drafter
	specLookup  bool
	specCosts   inkling2CostObserver
	specCleanup func()
}

// inkling2GraphOwner mirrors the default device's resident graph owner atomic
// for backward compatibility with existing graph-owner tests; all ownership
// transitions go through Inkling2Device.
var inkling2GraphOwner atomic.Pointer[inkling2Resident]

func (r *inkling2ResidentSession) device() *Inkling2Device {
	if r.devOwner != nil {
		return r.devOwner
	}
	if r.s != nil && r.s.dev != nil {
		return inkling2DeviceFor(r.s.dev)
	}
	return defaultInkling2Device
}

// own ensures r is the current graph owner on its device before it runs. A
// session taking ownership from another session, from a cohort, or after a
// reset drops its local capture flags and recaptures after one eager token.
func (r *inkling2ResidentSession) own() {
	if !r.device().Claim(r.s) {
		return
	}
	r.s.dropCaptures()
}

// HeldBytes is the device memory the session owns: its cache, arenas, uploaded
// small weights and checkpoint buffers, not the model weights it shares.
func (r *inkling2ResidentSession) HeldBytes() int64 {
	n := inkling2TensorBytes(r.s.owned)
	if r.ck != nil {
		n += inkling2TensorBytes(r.ck.base) + inkling2TensorBytes(r.ck.grown)
	}
	return n
}

// PrefillArenaBytes is the subset of HeldBytes currently allocated for lazy
// batched-prefill arenas (keep, scratch, and input staging).
func (r *inkling2ResidentSession) PrefillArenaBytes() int64 {
	if r.s == nil || r.s.prefillCap == 0 {
		return 0
	}
	return inkling2TensorBytes([]compute.Tensor{r.s.prefillKeep.T, r.s.prefillScr.T, r.s.prefillIn.T})
}

func inkling2TensorBytes(ts []compute.Tensor) int64 {
	var n int64
	for _, t := range ts {
		n += int64(t.Numel()) * int64(t.Dtype.Bytes())
	}
	return n
}

func (r *inkling2ResidentSession) Prefill(ctx context.Context, prompt []int) (int, error) {
	if len(prompt) == 0 {
		return 0, fmt.Errorf("inkling2_loop: empty prompt")
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	r.own()
	r.s.settle()
	if r.s.batched {
		next, err := r.s.prefill(ctx, prompt)
		if err == nil {
			r.s.pipeExpect(next)
		}
		return next, err
	}
	next := 0
	for _, t := range prompt {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		var err error
		if next, err = r.s.step(t); err != nil {
			return 0, err
		}
	}
	return next, nil
}

func (r *inkling2ResidentSession) Step(token int) (int, error) {
	r.own()
	return r.s.step(token)
}

func (r *inkling2ResidentSession) LastLogits() ([]float32, error) {
	if r.s == nil {
		return nil, fmt.Errorf("inkling2_loop: closed session")
	}
	r.own()
	return r.s.lastLogits()
}

func (r *inkling2ResidentSession) Close() error {
	if r == nil || r.s == nil {
		return nil
	}
	if r.ck != nil {
		r.freeGroup(&r.ck.grown)
		r.freeGroup(&r.ck.base)
		r.ck = nil
	}
	if r.specCleanup != nil {
		r.specCleanup()
		r.specCleanup = nil
	}
	dev := r.device()
	be := r.s.be
	r.s.close()
	r.s = nil
	dev.Reset()
	inkling2TrimIdle(be)
	return nil
}

func (r *inkling2ResidentSession) Pos() int { return r.s.pos }

// checkpointable settles state shared by FP32, FP16, FP8, and NVFP4 sessions. Global
// cache rows stay in their resident allocation across a rewind; only local FP32 ring
// rows that the horizon can overwrite are copied into checkpoint side buffers.
func (s *inkling2Resident) checkpointable() error {
	return s.rewindable()
}

func (s *inkling2Resident) rewindable() error {
	s.settle()
	return s.err
}

func (s *inkling2Resident) histFloats() int {
	kvDim := s.hp.KVHeads * s.hp.HeadDim
	return (2*kvDim + 2*s.hp.Hidden) * (s.hp.ConvKernel - 1)
}

type ink2DeviceOnlyAllocator interface {
	Ink2AllocDeviceOnly(n int) (compute.Tensor, error)
}

// allocInto allocates n floats without touching the session's sticky error, and
// without a managed-memory fallback, so a checkpoint that does not fit leaves the
// session as it was.
func (r *inkling2ResidentSession) allocInto(group *[]compute.Tensor, n int) (ink2Ref, error) {
	var t compute.Tensor
	var err error
	if d, ok := r.s.dev.(ink2DeviceOnlyAllocator); ok {
		t, err = d.Ink2AllocDeviceOnly(n)
	} else {
		t, err = r.s.dev.Ink2Alloc(n)
	}
	if err != nil {
		return ink2Ref{}, err
	}
	*group = append(*group, t)
	return compute.Ink2At(t, 0), nil
}

func (r *inkling2ResidentSession) freeGroup(group *[]compute.Tensor) {
	for _, t := range *group {
		r.s.be.Free(t)
	}
	*group = nil
}

func (r *inkling2ResidentSession) negZeroFill(n int) (ink2Ref, []compute.Tensor, error) {
	var g []compute.Tensor
	ref, err := r.allocInto(&g, n)
	if err == nil {
		nz := make([]float32, n)
		for i := range nz {
			nz[i] = float32(math.Copysign(0, -1))
		}
		err = r.s.dev.Ink2Write(ref, nz)
	}
	if err != nil {
		r.freeGroup(&g)
	}
	return ref, g, err
}

// checkpointRowWords is the 32-bit storage width of one cache row copied by a
// scalar checkpoint. Global rows stay in place. Checkpoint refuses any span
// requiring packed local rows because copyDev performs FP32 arithmetic.
func (s *inkling2Resident) checkpointRowWords(slot int) int {
	if !s.localAt(slot) {
		return 0
	}
	return s.hp.KVHeads * s.hp.HeadDim
}

// baseBuffers allocates the conv history copies and fills once per session.
func (r *inkling2ResidentSession) baseBuffers() (*ink2Rewind, error) {
	if r.ck != nil {
		return r.ck, nil
	}
	s := r.s
	hf := s.histFloats()
	ck := &ink2Rewind{hist: make([]ink2Ref, len(s.hist))}
	var err error
	for slot := 0; slot < len(s.hist) && err == nil; slot++ {
		ck.hist[slot], err = r.allocInto(&ck.base, hf)
	}
	if err == nil {
		ck.zero, err = r.allocInto(&ck.base, hf)
	}
	if err == nil {
		var g []compute.Tensor
		ck.histFill, g, err = r.negZeroFill(hf)
		ck.base = append(ck.base, g...)
	}
	if err != nil {
		r.freeGroup(&ck.base)
		return nil, fmt.Errorf("%w: %v", ErrInkling2CheckpointUnavailable, err)
	}
	r.ck = ck
	return ck, nil
}

// growRows makes every local slot's and attached draft layer's side buffers hold
// at least rows and draftRows cache rows.
func (r *inkling2ResidentSession) growRows(ck *ink2Rewind, rows, draftRows int, draftSlots []ink2DraftLayerSlot) error {
	if rows <= ck.rows && draftRows <= ck.draftRows && len(ck.draft) == len(draftSlots) {
		return nil
	}
	s := r.s
	r.freeGroup(&ck.grown)
	ck.rows, ck.k, ck.v = 0, make([]ink2Ref, len(s.hist)), make([]ink2Ref, len(s.hist))
	ck.draftRows, ck.draft = 0, make([]ink2DraftRewind, len(draftSlots))
	maxWords := 0
	var err error
	if rows > 0 {
		for slot := 0; slot < len(s.hist) && err == nil; slot++ {
			words := s.checkpointRowWords(slot)
			if words == 0 {
				continue
			}
			maxWords = max(maxWords, rows*words)
			if ck.k[slot], err = r.allocInto(&ck.grown, rows*words); err == nil {
				ck.v[slot], err = r.allocInto(&ck.grown, rows*words)
			}
		}
	}
	for i, ds := range draftSlots {
		if err != nil {
			break
		}
		if draftRows <= 0 || ds.words <= 0 {
			continue
		}
		maxWords = max(maxWords, draftRows*ds.words)
		if ck.draft[i].k, err = r.allocInto(&ck.grown, draftRows*ds.words); err == nil {
			ck.draft[i].v, err = r.allocInto(&ck.grown, draftRows*ds.words)
		}
	}
	if err == nil && maxWords > 0 {
		var g []compute.Tensor
		ck.rowFill, g, err = r.negZeroFill(maxWords)
		ck.grown = append(ck.grown, g...)
	}
	if err != nil {
		r.freeGroup(&ck.grown)
		ck.draft = nil
		return fmt.Errorf("%w: %v", ErrInkling2CheckpointUnavailable, err)
	}
	ck.rows, ck.draftRows = rows, draftRows
	return nil
}

func (r *inkling2ResidentSession) copyDev(dst, src, fill ink2Ref, n int) {
	if n > 0 && r.s.err == nil {
		r.s.fail(r.s.dev.Ink2Add(src, fill, dst, n))
	}
}

// Checkpoint saves the state at the current position for a Restore after at most
// horizon more tokens.
func (r *inkling2ResidentSession) Checkpoint(horizon int) error {
	s := r.s
	if err := s.checkpointable(); err != nil {
		return err
	}
	ck, err := r.baseBuffers()
	if err != nil {
		return err
	}
	ck.valid = false
	ck.pos, ck.horizon = s.pos, max(horizon, 1)
	ck.lo, ck.hi = 0, 0
	for slot := range s.hist {
		if !s.localAt(slot) {
			continue
		}
		lo, hi := inkling2SavedSpan(s.pos, s.hp.SlidingWindow, s.caps[slot], ck.horizon)
		if hi == lo {
			continue
		}
		if s.localKVDtype != Inkling2KVF32 {
			return fmt.Errorf("%w: cannot save overwritten %s local KV rows", ErrInkling2CheckpointUnavailable, s.localKVDtype)
		}
		if ck.hi == ck.lo {
			ck.lo, ck.hi = lo, hi
		} else {
			ck.lo, ck.hi = min(ck.lo, lo), max(ck.hi, hi)
		}
	}
	draftSlots := s.draftLayerSlots()
	var draftLo, draftHi []int
	draftRows := 0
	if len(draftSlots) > 0 {
		draftLo = make([]int, len(draftSlots))
		draftHi = make([]int, len(draftSlots))
		for i, ds := range draftSlots {
			lo, hi := inkling2SavedSpan(s.pos, ds.window, ds.cap, ck.horizon)
			draftLo[i], draftHi[i] = lo, hi
			draftRows = max(draftRows, hi-lo)
		}
	}
	if err := r.growRows(ck, ck.hi-ck.lo, draftRows, draftSlots); err != nil {
		return err
	}
	hf := s.histFloats()
	for slot := range s.hist {
		r.copyDev(ck.hist[slot], s.hist[slot], ck.histFill, hf)
		words := s.checkpointRowWords(slot)
		if words == 0 {
			continue
		}
		for _, sp := range inkling2RingSpans(ck.lo, ck.hi, s.caps[slot]) {
			r.copyDev(at(ck.k[slot], sp.off*words), at(s.kc[slot], sp.ring*words), ck.rowFill, sp.n*words)
			r.copyDev(at(ck.v[slot], sp.off*words), at(s.vc[slot], sp.ring*words), ck.rowFill, sp.n*words)
		}
	}
	for i, ds := range draftSlots {
		ck.draft[i].lo, ck.draft[i].hi = draftLo[i], draftHi[i]
		for _, sp := range inkling2RingSpans(draftLo[i], draftHi[i], ds.cap) {
			r.copyDev(at(ck.draft[i].k, sp.off*ds.words), at(ds.kc, sp.ring*ds.words), ck.rowFill, sp.n*ds.words)
			r.copyDev(at(ck.draft[i].v, sp.off*ds.words), at(ds.vc, sp.ring*ds.words), ck.rowFill, sp.n*ds.words)
		}
	}
	ck.valid = s.err == nil
	return s.err
}

func (r *inkling2ResidentSession) Restore() error {
	s := r.s
	if err := s.checkpointable(); err != nil {
		return err
	}
	ck := r.ck
	if ck == nil || !ck.valid || s.pos-ck.pos > ck.horizon {
		if ck != nil {
			ck.valid = false
		}
		return ErrInkling2NoCheckpoint
	}
	hf := s.histFloats()
	for slot := range s.hist {
		r.copyDev(s.hist[slot], ck.hist[slot], ck.histFill, hf)
		words := s.checkpointRowWords(slot)
		if words == 0 {
			continue
		}
		for _, sp := range inkling2RingSpans(ck.lo, ck.hi, s.caps[slot]) {
			r.copyDev(at(s.kc[slot], sp.ring*words), at(ck.k[slot], sp.off*words), ck.rowFill, sp.n*words)
			r.copyDev(at(s.vc[slot], sp.ring*words), at(ck.v[slot], sp.off*words), ck.rowFill, sp.n*words)
		}
	}
	for i, ds := range s.draftLayerSlots() {
		if i >= len(ck.draft) {
			break
		}
		dr := ck.draft[i]
		for _, sp := range inkling2RingSpans(dr.lo, dr.hi, ds.cap) {
			r.copyDev(at(ds.kc, sp.ring*ds.words), at(dr.k, sp.off*ds.words), ck.rowFill, sp.n*ds.words)
			r.copyDev(at(ds.vc, sp.ring*ds.words), at(dr.v, sp.off*ds.words), ck.rowFill, sp.n*ds.words)
		}
	}
	if s.err != nil {
		return s.err
	}
	s.pos = ck.pos
	return nil
}

// Reset zeroes the conv histories and rewinds the position. Cache rows are left
// as they are: a token at position p reads only rows at positions <= p, which the
// new sequence has already written. The captured step graph reads the position
// from the input row, so it stays valid.
func (r *inkling2ResidentSession) Reset() error {
	s := r.s
	if err := s.rewindable(); err != nil {
		return err
	}
	ck, err := r.baseBuffers()
	if err != nil {
		return err
	}
	ck.valid = false
	hf := s.histFloats()
	for slot := range s.hist {
		r.copyDev(s.hist[slot], ck.zero, ck.histFill, hf)
	}
	if s.err != nil {
		return s.err
	}
	s.pos = 0
	return nil
}

func (s *inkling2Resident) snapshotEligible() error {
	if s == nil || s.be == nil || s.dev == nil {
		return fmt.Errorf("%w: closed or unbound resident session", model.ErrInkling2SnapshotInvalid)
	}
	if s.be.Name() == "metal" {
		return fmt.Errorf("%w: metal resident sessions do not allow state snapshots", model.ErrInkling2SnapshotUnavailable)
	}
	if err := s.checkpointable(); err != nil {
		return fmt.Errorf("%w: %v", model.ErrInkling2SnapshotUnavailable, err)
	}
	if s.ctx <= 0 {
		return fmt.Errorf("%w: resident session has no allocated KV cache", model.ErrInkling2SnapshotUnavailable)
	}
	return nil
}

// CaptureVisitStateSnapshot copies the resident session's full global KV rows,
// local sliding-window ring rows, and short-conv histories from device memory into
// an independently owned host-RAM Inkling2VisitStateSnapshot.
func (r *inkling2ResidentSession) CaptureVisitStateSnapshot() (*model.Inkling2VisitStateSnapshot, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil resident session", model.ErrInkling2SnapshotInvalid)
	}
	s := r.s
	if err := s.snapshotEligible(); err != nil {
		return nil, err
	}
	if s.pos < 0 || s.pos > s.ctx {
		return nil, fmt.Errorf("%w: resident pos %d out of bounds [0, %d]", model.ErrInkling2SnapshotInvalid, s.pos, s.ctx)
	}
	if overflow, err := s.checkKVOverflow(); err != nil {
		return nil, err
	} else if overflow {
		return nil, fmt.Errorf("%w: quantized global KV overflow flag set", model.ErrInkling2SnapshotInvalid)
	}

	hp := s.hp
	if hp.LocalLayer != nil {
		hp.LocalLayer = append([]bool(nil), hp.LocalLayer...)
	}
	kvDim := hp.KVHeads * hp.HeadDim
	hf := s.histFloats()
	slots := make([]model.Inkling2VisitSnapshot, len(s.hist))
	for slot := range s.hist {
		conv, err := s.dev.Ink2Read(s.hist[slot], hf)
		if err != nil {
			return nil, err
		}
		if s.localAt(slot) {
			lo := max(0, s.pos-hp.SlidingWindow)
			rows := s.pos - lo
			if rows > s.caps[slot] {
				return nil, fmt.Errorf("%w: local slot %d ring cap %d < %d rows", model.ErrInkling2SnapshotInvalid, slot, s.caps[slot], rows)
			}
			k := make([]float32, 0, rows*kvDim)
			v := make([]float32, 0, rows*kvDim)
			for _, sp := range inkling2RingSpans(lo, s.pos, s.caps[slot]) {
				kr, err := s.dev.Ink2Read(at(s.kc[slot], sp.ring*kvDim), sp.n*kvDim)
				if err != nil {
					return nil, err
				}
				vr, err := s.dev.Ink2Read(at(s.vc[slot], sp.ring*kvDim), sp.n*kvDim)
				if err != nil {
					return nil, err
				}
				k = append(k, kr...)
				v = append(v, vr...)
			}
			slots[slot] = model.Inkling2VisitSnapshot{
				Local: true,
				Lo:    lo,
				Rows:  rows,
				K:     k,
				V:     v,
				Conv:  conv,
			}
			continue
		}

		rows := s.pos
		var k, v, ks, vs []float32
		if rows > 0 {
			switch s.kvDType() {
			case Inkling2KVNVFP4:
				cf := compute.Ink2NVFP4KVCodeFloats(rows, hp.KVHeads, hp.HeadDim)
				sf := compute.Ink2NVFP4KVScaleFloats(rows, hp.KVHeads, hp.HeadDim)
				if k, err = s.dev.Ink2Read(s.kc[slot], cf); err != nil {
					return nil, err
				}
				if v, err = s.dev.Ink2Read(s.vc[slot], cf); err != nil {
					return nil, err
				}
				if ks, err = s.dev.Ink2Read(s.ks[slot], sf); err != nil {
					return nil, err
				}
				if vs, err = s.dev.Ink2Read(s.vs[slot], sf); err != nil {
					return nil, err
				}
			case Inkling2KVFP8:
				cf := compute.Ink2FP8KVCodeFloats(rows, hp.KVHeads, hp.HeadDim)
				sf := compute.Ink2FP8KVScaleFloats(rows, hp.KVHeads)
				if k, err = s.dev.Ink2Read(s.kc[slot], cf); err != nil {
					return nil, err
				}
				if v, err = s.dev.Ink2Read(s.vc[slot], cf); err != nil {
					return nil, err
				}
				if ks, err = s.dev.Ink2Read(s.ks[slot], sf); err != nil {
					return nil, err
				}
				if vs, err = s.dev.Ink2Read(s.vs[slot], sf); err != nil {
					return nil, err
				}
			default:
				nf := inkling2BatchKVFloats(rows*kvDim, s.kvHalf)
				if k, err = s.dev.Ink2Read(s.kc[slot], nf); err != nil {
					return nil, err
				}
				if v, err = s.dev.Ink2Read(s.vc[slot], nf); err != nil {
					return nil, err
				}
			}
		}
		slots[slot] = model.Inkling2VisitSnapshot{
			Local:  false,
			Lo:     0,
			Rows:   rows,
			K:      k,
			V:      v,
			KScale: ks,
			VScale: vs,
			Conv:   conv,
		}
	}

	horizon := 0
	if r.ck != nil && r.ck.valid {
		horizon = r.ck.horizon
	}
	snap := &model.Inkling2VisitStateSnapshot{
		HP:                hp,
		ModelID:           r.modelID,
		Backend:           s.be.Name(),
		KVDType:           s.kvDType().String(),
		Pos:               s.pos,
		Horizon:           horizon,
		BoundaryAlignment: model.Inkling2DefaultSnapshotBoundary,
		VisitCaps:         append([]int(nil), s.caps...),
		Slots:             slots,
	}
	if err := snap.Validate(); err != nil {
		return nil, err
	}
	return snap, nil
}

func (s *inkling2HostSession) SnapshotState(boundary model.Inkling2SnapshotBoundary, horizon int, modelIdentity string) (*model.Inkling2StateSnapshot, error) {
	return s.h.StateSnapshot(boundary, horizon, modelIdentity)
}

func (s *inkling2HostSession) RestoreState(snap *model.Inkling2StateSnapshot) error {
	if err := s.h.RestoreStateSnapshot(snap); err != nil {
		return err
	}
	s.ck = nil
	s.lastLogits = nil
	return nil
}

func (r *inkling2ResidentSession) SnapshotState(boundary model.Inkling2SnapshotBoundary, horizon int, modelIdentity string) (*model.Inkling2StateSnapshot, error) {
	s := r.s
	if err := s.rewindable(); err != nil {
		return nil, err
	}
	if err := boundary.Validate(s.pos); err != nil {
		return nil, err
	}
	if err := s.checkHostSnapshotDType(); err != nil {
		return nil, err
	}
	hf := s.histFloats()
	kvDim := s.hp.KVHeads * s.hp.HeadDim
	snap := &model.Inkling2StateSnapshot{
		ModelIdentity: modelIdentity,
		HP:            s.hp,
		Pos:           s.pos,
		Boundary:      boundary,
		Horizon:       max(horizon, 0),
		Conv:          make([][]float32, len(s.hist)),
	}
	for slot := range s.hist {
		convBuf, err := s.dev.Ink2Read(s.hist[slot], hf)
		if err != nil {
			return nil, err
		}
		snap.Conv[slot] = append([]float32(nil), convBuf...)

		if !s.localAt(slot) {
			gs := model.Inkling2SlotKVSnapshot{
				Slot:      slot,
				Positions: make([]int, s.pos),
				K:         make([][]float32, s.pos),
				V:         make([][]float32, s.pos),
			}
			if s.pos > 0 {
				kAll, err := s.dev.Ink2Read(s.kc[slot], s.pos*kvDim)
				if err != nil {
					return nil, err
				}
				vAll, err := s.dev.Ink2Read(s.vc[slot], s.pos*kvDim)
				if err != nil {
					return nil, err
				}
				kCopy := append([]float32(nil), kAll...)
				vCopy := append([]float32(nil), vAll...)
				for p := 0; p < s.pos; p++ {
					gs.Positions[p] = p
					gs.K[p] = kCopy[p*kvDim : (p+1)*kvDim]
					gs.V[p] = vCopy[p*kvDim : (p+1)*kvDim]
				}
			}
			snap.GlobalSlots = append(snap.GlobalSlots, gs)
			continue
		}

		lo := max(0, s.pos-s.hp.SlidingWindow)
		hi := s.pos
		rows := hi - lo
		ls := model.Inkling2RingKVSnapshot{
			Slot:      slot,
			Cap:       s.caps[slot],
			Lo:        lo,
			Hi:        hi,
			Positions: make([]int, rows),
			K:         make([][]float32, rows),
			V:         make([][]float32, rows),
		}
		for p := lo; p < hi; p++ {
			ls.Positions[p-lo] = p
		}
		kRing := make([]float32, rows*kvDim)
		vRing := make([]float32, rows*kvDim)
		for _, sp := range inkling2RingSpans(lo, hi, s.caps[slot]) {
			kSpan, err := s.dev.Ink2Read(at(s.kc[slot], sp.ring*kvDim), sp.n*kvDim)
			if err != nil {
				return nil, err
			}
			copy(kRing[sp.off*kvDim:(sp.off+sp.n)*kvDim], kSpan)
			vSpan, err := s.dev.Ink2Read(at(s.vc[slot], sp.ring*kvDim), sp.n*kvDim)
			if err != nil {
				return nil, err
			}
			copy(vRing[sp.off*kvDim:(sp.off+sp.n)*kvDim], vSpan)
		}
		for i := 0; i < rows; i++ {
			ls.K[i] = kRing[i*kvDim : (i+1)*kvDim]
			ls.V[i] = vRing[i*kvDim : (i+1)*kvDim]
		}
		snap.LocalRingSlots = append(snap.LocalRingSlots, ls)
	}
	return snap, nil
}

// RestoreVisitStateSnapshot verifies snap against this resident session's model
// identity, backend, KV dtype, and capacities, then uploads every slot's KV
// rows and conv history onto the device. Validation fails closed before any
// device buffer is modified so callers can fall back to cold prefill.
func (r *inkling2ResidentSession) RestoreVisitStateSnapshot(snap *model.Inkling2VisitStateSnapshot) error {
	if r == nil {
		return fmt.Errorf("%w: nil resident session", model.ErrInkling2SnapshotInvalid)
	}
	s := r.s
	if err := s.snapshotEligible(); err != nil {
		return err
	}
	if err := snap.Validate(); err != nil {
		return err
	}
	if err := snap.VerifyScope(s.hp, r.modelID, s.be.Name(), s.kvDType().String()); err != nil {
		return err
	}
	if snap.SharedPassKV {
		return fmt.Errorf("%w: resident sessions do not allow shared-pass KV snapshots", model.ErrInkling2SnapshotScope)
	}
	if snap.Pos > s.ctx {
		return fmt.Errorf("%w: snapshot pos %d exceeds resident ctx %d", model.ErrInkling2SnapshotScope, snap.Pos, s.ctx)
	}
	for slot, sl := range snap.Slots {
		if sl.Local && sl.Rows > s.caps[slot] {
			return fmt.Errorf("%w: local slot %d rows %d exceed ring cap %d", model.ErrInkling2SnapshotScope, slot, sl.Rows, s.caps[slot])
		}
	}

	r.own()
	s.dropCaptures()
	if r.ck != nil {
		r.ck.valid = false
	}

	kvDim := s.hp.KVHeads * s.hp.HeadDim
	for slot, sl := range snap.Slots {
		if err := s.dev.Ink2Write(s.hist[slot], sl.Conv); err != nil {
			s.fail(err)
			return err
		}
		if sl.Rows == 0 {
			continue
		}
		if sl.Local {
			for _, sp := range inkling2RingSpans(sl.Lo, snap.Pos, s.caps[slot]) {
				from, n := sp.off*kvDim, sp.n*kvDim
				if err := s.dev.Ink2Write(at(s.kc[slot], sp.ring*kvDim), sl.K[from:from+n]); err != nil {
					s.fail(err)
					return err
				}
				if err := s.dev.Ink2Write(at(s.vc[slot], sp.ring*kvDim), sl.V[from:from+n]); err != nil {
					s.fail(err)
					return err
				}
			}
			continue
		}
		if err := s.dev.Ink2Write(s.kc[slot], sl.K); err != nil {
			s.fail(err)
			return err
		}
		if err := s.dev.Ink2Write(s.vc[slot], sl.V); err != nil {
			s.fail(err)
			return err
		}
		if len(sl.KScale) > 0 {
			if err := s.dev.Ink2Write(s.ks[slot], sl.KScale); err != nil {
				s.fail(err)
				return err
			}
			if err := s.dev.Ink2Write(s.vs[slot], sl.VScale); err != nil {
				s.fail(err)
				return err
			}
		}
	}
	if s.kvOverflow.T.Buf() != nil {
		if err := s.dev.Ink2Write(s.kvOverflow, []float32{0}); err != nil {
			s.fail(err)
			return err
		}
	}
	s.pos = snap.Pos
	return nil
}

func (s *inkling2Resident) checkHostSnapshotDType() error {
	if global := s.kvDType(); global != Inkling2KVF32 || s.localKVDtype != Inkling2KVF32 {
		return fmt.Errorf("%w: host FP32 snapshot cannot represent global %s and local %s KV",
			model.ErrInkling2SnapshotUnavailable, global, s.localKVDtype)
	}
	return nil
}

func (r *inkling2ResidentSession) RestoreState(snap *model.Inkling2StateSnapshot) error {
	s := r.s
	if err := s.rewindable(); err != nil {
		return err
	}
	if err := snap.Validate(); err != nil {
		return err
	}
	if err := s.checkHostSnapshotDType(); err != nil {
		return err
	}
	if snap.Pos > s.ctx {
		return fmt.Errorf("inkling2 resident: snapshot pos=%d exceeds ctx=%d", snap.Pos, s.ctx)
	}
	wantHP, err := json.Marshal(s.hp)
	if err != nil {
		return err
	}
	gotHP, err := json.Marshal(snap.HP)
	if err != nil {
		return err
	}
	if !bytes.Equal(wantHP, gotHP) {
		return fmt.Errorf("%w: resident hparams mismatch", model.ErrInkling2StateSnapshotScope)
	}
	if len(snap.Conv) != len(s.hist) {
		return fmt.Errorf("%w: conv slots=%d, want %d", model.ErrInkling2StateSnapshotScope, len(snap.Conv), len(s.hist))
	}
	r.own()
	if err := r.Reset(); err != nil {
		return err
	}
	kvDim := s.hp.KVHeads * s.hp.HeadDim
	for slot, c := range snap.Conv {
		if len(c) != s.histFloats() {
			return fmt.Errorf("%w: conv slot %d len=%d, want %d", model.ErrInkling2StateSnapshotInvalid, slot, len(c), s.histFloats())
		}
		if err := s.dev.Ink2Write(s.hist[slot], c); err != nil {
			return err
		}
	}
	for _, gs := range snap.GlobalSlots {
		if gs.Slot < 0 || gs.Slot >= len(s.kc) || s.localAt(gs.Slot) {
			return fmt.Errorf("%w: invalid global slot %d", model.ErrInkling2StateSnapshotInvalid, gs.Slot)
		}
		if len(gs.K) > 0 {
			kFlat := make([]float32, len(gs.K)*kvDim)
			vFlat := make([]float32, len(gs.V)*kvDim)
			for i := range gs.K {
				copy(kFlat[i*kvDim:(i+1)*kvDim], gs.K[i])
				copy(vFlat[i*kvDim:(i+1)*kvDim], gs.V[i])
			}
			if err := s.dev.Ink2Write(s.kc[gs.Slot], kFlat); err != nil {
				return err
			}
			if err := s.dev.Ink2Write(s.vc[gs.Slot], vFlat); err != nil {
				return err
			}
		}
	}
	for _, ls := range snap.LocalRingSlots {
		if ls.Slot < 0 || ls.Slot >= len(s.kc) || !s.localAt(ls.Slot) {
			return fmt.Errorf("%w: invalid local slot %d", model.ErrInkling2StateSnapshotInvalid, ls.Slot)
		}
		rows := ls.Hi - ls.Lo
		if rows != len(ls.K) || rows != len(ls.V) {
			return fmt.Errorf("%w: local slot %d row count mismatch", model.ErrInkling2StateSnapshotInvalid, ls.Slot)
		}
		if rows > 0 {
			kFlat := make([]float32, rows*kvDim)
			vFlat := make([]float32, rows*kvDim)
			for i := 0; i < rows; i++ {
				copy(kFlat[i*kvDim:(i+1)*kvDim], ls.K[i])
				copy(vFlat[i*kvDim:(i+1)*kvDim], ls.V[i])
			}
			for _, sp := range inkling2RingSpans(ls.Lo, ls.Hi, s.caps[ls.Slot]) {
				if err := s.dev.Ink2Write(at(s.kc[ls.Slot], sp.ring*kvDim), kFlat[sp.off*kvDim:(sp.off+sp.n)*kvDim]); err != nil {
					return err
				}
				if err := s.dev.Ink2Write(at(s.vc[ls.Slot], sp.ring*kvDim), vFlat[sp.off*kvDim:(sp.off+sp.n)*kvDim]); err != nil {
					return err
				}
			}
		}
	}
	if r.ck != nil {
		r.ck.valid = false
	}
	s.pos = snap.Pos
	return s.err
}

type ink2DraftLayerSlot struct {
	kc, vc      ink2Ref
	cap, window int
	words       int
}

func (s *inkling2Resident) draftLayerSlots() []ink2DraftLayerSlot {
	switch d := s.draft.(type) {
	case *ink2DeviceDraft:
		if d == nil {
			return nil
		}
		words := d.hp.KVHeads * d.hp.HeadDim
		slots := make([]ink2DraftLayerSlot, len(d.layers))
		for i, l := range d.layers {
			w := l.window
			if w <= 0 {
				w = l.cap
			}
			slots[i] = ink2DraftLayerSlot{kc: l.kc, vc: l.vc, cap: l.cap, window: w, words: words}
		}
		return slots
	case *ink2DFlash2Draft:
		if d == nil {
			return nil
		}
		words := d.cfg.KVHeads * d.cfg.HeadDim
		slots := make([]ink2DraftLayerSlot, len(d.layers))
		for i, l := range d.layers {
			slots[i] = ink2DraftLayerSlot{kc: l.kc, vc: l.vc, cap: inkling2DFlash2Ring, window: inkling2DFlash2Ring, words: words}
		}
		return slots
	default:
		return nil
	}
}

func newInkling2LoopSpecResidentSession(m *Inkling2LoopModel, be compute.Backend, depth int, kind string, ds *Inkling2DSparkModel, df *Inkling2DFlash2Model) (Inkling2LoopSession, error) {
	s, err := newInkling2ResidentWithSpec(m, be, true)
	if err != nil {
		return nil, err
	}
	if err := s.enableSpec(depth); err != nil {
		s.close()
		return nil, err
	}
	r := &inkling2ResidentSession{s: s, specDepth: depth}
	switch kind {
	case inkling2DraftLookup:
		d := newInkling2LookupDrafter(nil)
		r.specLookup = true
		r.specDrafter = d
		r.specCosts = d
	case inkling2DraftDSpark:
		d, err := s.attachDraft(ds)
		if err != nil {
			s.close()
			return nil, err
		}
		d.steps = depth
		r.specDrafter = inkling2DSparkDrafter{d}
	case inkling2DraftDFlash:
		d, err := s.attachDFlash2(df)
		if err != nil {
			if d != nil {
				d.close()
			}
			s.close()
			return nil, err
		}
		r.specDrafter = inkling2DFlash2Drafter{d}
		r.specCleanup = d.close
	default:
		s.close()
		return nil, fmt.Errorf("inkling2 spec: unsupported draft kind %q", kind)
	}
	return r, nil
}

func (r *inkling2ResidentSession) SpecMaxDraft() int {
	if r == nil || r.s == nil || r.s.specMax <= 1 {
		return 0
	}
	return r.specDepth
}

func (r *inkling2ResidentSession) SpecPlainUsesVerify() bool {
	return r != nil && r.s != nil && inkling2VerifyMMA(r.s.be)
}

func (r *inkling2ResidentSession) SpecStart(prompt []int) error {
	if r == nil || r.s == nil || r.specDepth <= 0 {
		return nil
	}
	r.own()
	if r.specLookup {
		d := newInkling2LookupDrafter(prompt)
		r.specDrafter = d
		r.specCosts = d
	} else if df, ok := r.specDrafter.(inkling2DFlash2Drafter); ok && df.d != nil {
		df.d.width = nil
		df.d.run2.drafted = time.Time{}
	}
	if r.specDrafter == nil {
		return nil
	}
	return r.specDrafter.Observe(r.s, prompt, len(prompt))
}

func (r *inkling2ResidentSession) SpecWarm(next int) error {
	if r == nil || r.s == nil || !r.s.graph || r.s.verifyWarm || r.specDepth <= 0 {
		return nil
	}
	ctx := r.s.ctx
	if ctx <= 0 {
		ctx = inkling2ResidentCtx
	}
	if r.s.pos+r.specDepth+1 > ctx {
		return nil
	}
	r.own()
	warm := make([]int, r.specDepth+1)
	for i := range warm {
		warm[i] = next
	}
	if _, err := r.s.verify(warm); err != nil {
		return err
	}
	return r.s.commitVerify(len(warm), 0)
}

func (r *inkling2ResidentSession) SpecDraft(history []int, k int) []int {
	if r == nil || r.s == nil || r.specDrafter == nil || k <= 0 {
		return nil
	}
	r.own()
	return r.specDrafter.Draft(history, min(k, r.specDepth))
}

func (r *inkling2ResidentSession) SpecVerify(tokens []int) ([]int, error) {
	if r == nil || r.s == nil {
		return nil, fmt.Errorf("inkling2_loop: closed session")
	}
	r.own()
	return r.s.verify(tokens)
}

func (r *inkling2ResidentSession) SpecCommitVerify(T, keep int) error {
	if r == nil || r.s == nil {
		return fmt.Errorf("inkling2_loop: closed session")
	}
	r.own()
	return r.s.commitVerify(T, keep)
}

func (r *inkling2ResidentSession) SpecObserve(fed []int, keep int) error {
	if r == nil || r.s == nil || r.specDrafter == nil {
		return nil
	}
	return r.specDrafter.Observe(r.s, fed, keep)
}

func (r *inkling2ResidentSession) SpecObserveCost(width int, took time.Duration) {
	if r != nil && r.specCosts != nil {
		r.specCosts.ObserveCost(width, took)
	}
}

// Inkling2PrefixBranchChunk describes one planned prefill chunk for a hybrid
// SWA+short-conv Inkling2 session against concurrent queued peer prompts.
type Inkling2PrefixBranchChunk struct {
	Start       int
	End         int
	BranchSplit bool
	SharedPeers int
}

func inkling2CommonPrefixLen(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

// PlanInkling2PrefixBranchChunks splits prompt into bounded chunks of at most
// chunkSize tokens while splitting early at the earliest active branch point
// shared with queuedPeers so hybrid SWA+short-conv state does not advance past
// concurrent branch boundaries before peers can checkpoint/fork it.
func PlanInkling2PrefixBranchChunks(prompt []int, queuedPeers [][]int, chunkSize int) []Inkling2PrefixBranchChunk {
	if len(prompt) == 0 {
		return nil
	}
	if chunkSize <= 0 {
		chunkSize = len(prompt)
	}
	var chunks []Inkling2PrefixBranchChunk
	for offset := 0; offset < len(prompt); {
		maxEnd := offset + chunkSize
		if maxEnd > len(prompt) {
			maxEnd = len(prompt)
		}
		earliest := maxEnd
		for _, peer := range queuedPeers {
			if len(peer) == 0 {
				continue
			}
			lcp := inkling2CommonPrefixLen(prompt, peer)
			if lcp > offset && lcp < earliest {
				earliest = lcp
			}
		}
		end := maxEnd
		branchSplit := false
		if earliest < maxEnd {
			end = earliest
			branchSplit = true
		} else if maxEnd < len(prompt) {
			for _, peer := range queuedPeers {
				if inkling2CommonPrefixLen(prompt, peer) == maxEnd {
					branchSplit = true
					break
				}
			}
		}
		sharedPeers := 0
		for _, peer := range queuedPeers {
			if inkling2CommonPrefixLen(prompt, peer) >= end {
				sharedPeers++
			}
		}
		chunks = append(chunks, Inkling2PrefixBranchChunk{
			Start:       offset,
			End:         end,
			BranchSplit: branchSplit,
			SharedPeers: sharedPeers,
		})
		offset = end
	}
	return chunks
}

// Inkling2PrefillWithBranchCheckpoints prefills prompt onto s using queue-aware
// prefix-branching chunk splits and invokes onBranch immediately at each branch
// boundary before hybrid SWA+short-conv state advances into divergent suffixes.
func Inkling2PrefillWithBranchCheckpoints(
	ctx context.Context,
	s Inkling2LoopSession,
	prompt []int,
	queuedPeers [][]int,
	chunkSize int,
	onBranch func(pos int, sharedPeers int) error,
) (int, error) {
	if s == nil {
		return 0, fmt.Errorf("inkling2_loop: nil session")
	}
	if len(prompt) == 0 {
		return 0, fmt.Errorf("inkling2_loop: empty prompt")
	}
	chunks := PlanInkling2PrefixBranchChunks(prompt, queuedPeers, chunkSize)
	next := 0
	for _, ch := range chunks {
		var err error
		next, err = s.Prefill(ctx, prompt[ch.Start:ch.End])
		if err != nil {
			return 0, err
		}
		if ch.BranchSplit && onBranch != nil {
			if err := onBranch(ch.End, ch.SharedPeers); err != nil {
				return 0, err
			}
		}
	}
	return next, nil
}

// Inkling2KVRowBytes returns the raw storage byte width for one K or V row of
// kvDim elements under dtype, including per-row or per-block quantization scales.
func Inkling2KVRowBytes(dtype Inkling2KVDType, kvDim int) int {
	if kvDim <= 0 {
		return 0
	}
	switch dtype {
	case Inkling2KVF16:
		return kvDim * 2
	case Inkling2KVQ8_0:
		return kvDim + ((kvDim+31)/32)*2
	case Inkling2KVFP8:
		return kvDim + 4
	case Inkling2KVNVFP4:
		return (kvDim+1)/2 + ((kvDim+15)/16)*4
	case Inkling2KVAsym:
		return kvDim + 4
	default:
		return kvDim * 4
	}
}

// Inkling2CoWPagePoolConfig configures an O(1) Copy-on-Write KV physical page pool.
type Inkling2CoWPagePoolConfig struct {
	CapacityPages int
	PageTokens    int
	NumSlots      int
	KVDim         int
	DType         Inkling2KVDType
}

// Inkling2CoWPagePool manages fixed-size physical KV pages with O(1) reference
// counting across all Inkling2 KV dtypes (F32, F16, Q8_0, FP8, NVFP4, Asym).
type Inkling2CoWPagePool struct {
	mu        sync.Mutex
	cfg       Inkling2CoWPagePoolConfig
	rowBytes  int
	pageBytes int
	pages     [][]byte
	refs      []int32
	freeList  []int32
	allocUsed int

	cowCopies atomic.Int64
	forkCount atomic.Int64
}

// NewInkling2CoWPagePool allocates a physical KV page pool.
func NewInkling2CoWPagePool(cfg Inkling2CoWPagePoolConfig) (*Inkling2CoWPagePool, error) {
	if cfg.CapacityPages <= 0 {
		return nil, fmt.Errorf("inkling2 cow pool: CapacityPages must be positive, got %d", cfg.CapacityPages)
	}
	if cfg.PageTokens <= 0 {
		return nil, fmt.Errorf("inkling2 cow pool: PageTokens must be positive, got %d", cfg.PageTokens)
	}
	if cfg.NumSlots <= 0 {
		return nil, fmt.Errorf("inkling2 cow pool: NumSlots must be positive, got %d", cfg.NumSlots)
	}
	if cfg.KVDim <= 0 {
		return nil, fmt.Errorf("inkling2 cow pool: KVDim must be positive, got %d", cfg.KVDim)
	}
	rowBytes := Inkling2KVRowBytes(cfg.DType, cfg.KVDim)
	pageBytes := cfg.NumSlots * 2 * cfg.PageTokens * rowBytes
	pages := make([][]byte, cfg.CapacityPages)
	freeList := make([]int32, cfg.CapacityPages)
	for i := 0; i < cfg.CapacityPages; i++ {
		pages[i] = make([]byte, pageBytes)
		freeList[i] = int32(cfg.CapacityPages - 1 - i)
	}
	return &Inkling2CoWPagePool{
		cfg:       cfg,
		rowBytes:  rowBytes,
		pageBytes: pageBytes,
		pages:     pages,
		refs:      make([]int32, cfg.CapacityPages),
		freeList:  freeList,
	}, nil
}

// ShuffleFreeList randomizes the free-page allocation order using rng so tests
// can exercise non-sequential physical page layouts.
func (p *Inkling2CoWPagePool) ShuffleFreeList(rng *rand.Rand) {
	if p == nil || rng == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	rng.Shuffle(len(p.freeList), func(i, j int) {
		p.freeList[i], p.freeList[j] = p.freeList[j], p.freeList[i]
	})
}

// PoisonFreePages writes deterministic non-zero poison bytes into every free
// physical page to verify uncommitted tail slots are never read.
func (p *Inkling2CoWPagePool) PoisonFreePages(seed uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for idx, pid := range p.freeList {
		buf := p.pages[pid]
		x := seed ^ uint64(pid+1)*0x9e3779b97f4a7c15 ^ uint64(idx+1)
		for i := range buf {
			x ^= x << 13
			x ^= x >> 7
			x ^= x << 17
			b := byte(x)
			if b == 0 {
				b = 0xA5
			}
			buf[i] = b
		}
	}
}

func (p *Inkling2CoWPagePool) Capacity() int          { return p.cfg.CapacityPages }
func (p *Inkling2CoWPagePool) PageTokens() int        { return p.cfg.PageTokens }
func (p *Inkling2CoWPagePool) RowBytes() int          { return p.rowBytes }
func (p *Inkling2CoWPagePool) DType() Inkling2KVDType { return p.cfg.DType }
func (p *Inkling2CoWPagePool) CoWCopies() int64       { return p.cowCopies.Load() }
func (p *Inkling2CoWPagePool) ForkCount() int64       { return p.forkCount.Load() }
func (p *Inkling2CoWPagePool) AllocatedPages() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.allocUsed
}
func (p *Inkling2CoWPagePool) FreePages() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.freeList)
}
func (p *Inkling2CoWPagePool) RefCount(pid int32) int32 {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pid < 0 || int(pid) >= len(p.refs) {
		return 0
	}
	return p.refs[pid]
}

func (p *Inkling2CoWPagePool) TotalRefCount() int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	var sum int64
	for _, r := range p.refs {
		sum += int64(r)
	}
	return sum
}

func (p *Inkling2CoWPagePool) AllocPage() (int32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := len(p.freeList)
	if n == 0 {
		return -1, fmt.Errorf("inkling2 cow pool: out of physical pages (cap=%d)", p.cfg.CapacityPages)
	}
	pid := p.freeList[n-1]
	p.freeList = p.freeList[:n-1]
	p.refs[pid] = 1
	p.allocUsed++
	return pid, nil
}

func (p *Inkling2CoWPagePool) RetainPage(pid int32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pid < 0 || int(pid) >= len(p.refs) || p.refs[pid] <= 0 {
		panic(fmt.Sprintf("inkling2 cow pool: retain unallocated page %d", pid))
	}
	p.refs[pid]++
}

func (p *Inkling2CoWPagePool) ReleasePage(pid int32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pid < 0 || int(pid) >= len(p.refs) || p.refs[pid] <= 0 {
		panic(fmt.Sprintf("inkling2 cow pool: release unallocated page %d", pid))
	}
	p.refs[pid]--
	if p.refs[pid] == 0 {
		p.allocUsed--
		p.freeList = append(p.freeList, pid)
	}
}

func (p *Inkling2CoWPagePool) slotOffset(slot int, isV bool, tokenInPage int) int {
	plane := 0
	if isV {
		plane = 1
	}
	return ((slot*2+plane)*p.cfg.PageTokens + tokenInPage) * p.rowBytes
}

func (p *Inkling2CoWPagePool) copyFullPage(dstPID, srcPID int32) {
	copy(p.pages[dstPID], p.pages[srcPID])
}

func (p *Inkling2CoWPagePool) copyPartialTail(dstPID, srcPID int32, committedTokens int) {
	if committedTokens <= 0 {
		return
	}
	spanBytes := committedTokens * p.rowBytes
	dst := p.pages[dstPID]
	src := p.pages[srcPID]
	for slot := 0; slot < p.cfg.NumSlots; slot++ {
		kOff := p.slotOffset(slot, false, 0)
		copy(dst[kOff:kOff+spanBytes], src[kOff:kOff+spanBytes])
		vOff := p.slotOffset(slot, true, 0)
		copy(dst[vOff:vOff+spanBytes], src[vOff:vOff+spanBytes])
	}
}

// ink2CoWPrefixNode is an immutable refcounted chain segment of full physical KV
// pages. Forking a session increments refs on the head node in O(1) without
// copying full-page KV buffers or walking the page table.
type ink2CoWPrefixNode struct {
	parent   *ink2CoWPrefixNode
	basePage int
	pages    []int32
	refs     atomic.Int32
}

func (n *ink2CoWPrefixNode) retain() {
	if n != nil {
		n.refs.Add(1)
	}
}

func (n *ink2CoWPrefixNode) release(pool *Inkling2CoWPagePool) {
	for cur := n; cur != nil; {
		if cur.refs.Add(-1) > 0 {
			return
		}
		for _, pid := range cur.pages {
			pool.ReleasePage(pid)
		}
		cur.pages = nil
		next := cur.parent
		cur.parent = nil
		cur = next
	}
}

// Inkling2CoWCheckpoint is an O(1) full-page CoW checkpoint handle.
type Inkling2CoWCheckpoint struct {
	pool            *Inkling2CoWPagePool
	pos             int
	prefix          *ink2CoWPrefixNode
	sharedFullPages int
	tailPage        int32
	cowOverrides    map[int]int32
	convState       []float32
	closed          bool
}

// Pos returns the committed token position captured by this checkpoint.
func (c *Inkling2CoWCheckpoint) Pos() int {
	if c == nil {
		return 0
	}
	return c.pos
}

// Close releases all physical page references held by this checkpoint.
func (c *Inkling2CoWCheckpoint) Close() error {
	if c == nil || c.closed {
		return nil
	}
	c.closed = true
	if c.tailPage >= 0 {
		c.pool.ReleasePage(c.tailPage)
		c.tailPage = -1
	}
	for k, pid := range c.cowOverrides {
		c.pool.ReleasePage(pid)
		delete(c.cowOverrides, k)
	}
	if c.prefix != nil {
		c.prefix.release(c.pool)
		c.prefix = nil
	}
	return nil
}

// Inkling2CoWSession tracks an Inkling2 session's KV pages over an
// Inkling2CoWPagePool with O(1) full-page fork/checkpoint, rollback, and
// write-time copy-on-write when refcount > 1.
type Inkling2CoWSession struct {
	pool            *Inkling2CoWPagePool
	pos             int
	prefix          *ink2CoWPrefixNode
	sharedFullPages int
	localFull       []int32
	tailPage        int32
	cowOverrides    map[int]int32
	convState       []float32
	closed          bool
}

// NewInkling2CoWSession creates a fresh CoW-backed KV session over pool.
func NewInkling2CoWSession(pool *Inkling2CoWPagePool, convFloats int) *Inkling2CoWSession {
	var conv []float32
	if convFloats > 0 {
		conv = make([]float32, convFloats)
	}
	return &Inkling2CoWSession{
		pool:      pool,
		tailPage:  -1,
		convState: conv,
	}
}

func (s *Inkling2CoWSession) Pos() int               { return s.pos }
func (s *Inkling2CoWSession) DType() Inkling2KVDType { return s.pool.cfg.DType }

func (s *Inkling2CoWSession) ConvState() []float32 {
	if len(s.convState) == 0 {
		return nil
	}
	cp := make([]float32, len(s.convState))
	copy(cp, s.convState)
	return cp
}

// freezeLocalFull promotes any exclusive local full pages into the immutable
// refcounted prefix chain in O(1) without copying page IDs or KV buffers.
func (s *Inkling2CoWSession) freezeLocalFull() {
	if len(s.localFull) == 0 {
		return
	}
	node := &ink2CoWPrefixNode{
		parent:   s.prefix,
		basePage: s.sharedFullPages,
		pages:    s.localFull,
	}
	node.refs.Store(1)
	s.prefix = node
	s.sharedFullPages += len(s.localFull)
	s.localFull = nil
}

func (s *Inkling2CoWSession) lookupSharedPage(pageIdx int) (int32, bool) {
	for cur := s.prefix; cur != nil; cur = cur.parent {
		if pageIdx >= cur.basePage {
			off := pageIdx - cur.basePage
			if off >= 0 && off < len(cur.pages) {
				return cur.pages[off], true
			}
			return -1, false
		}
	}
	return -1, false
}

func (s *Inkling2CoWSession) isSharedPageAliased(pageIdx int) bool {
	for cur := s.prefix; cur != nil; cur = cur.parent {
		if cur.refs.Load() > 1 {
			return true
		}
		if pageIdx >= cur.basePage {
			off := pageIdx - cur.basePage
			if off >= 0 && off < len(cur.pages) {
				return s.pool.RefCount(cur.pages[off]) > 1
			}
			break
		}
	}
	return false
}

// PhysicalPageFor returns the physical page ID currently mapped to logicalPage.
func (s *Inkling2CoWSession) PhysicalPageFor(logicalPage int) (int32, bool) {
	if s == nil || s.closed || logicalPage < 0 {
		return -1, false
	}
	fullPages := s.pos / s.pool.cfg.PageTokens
	if logicalPage == fullPages {
		if s.tailPage >= 0 {
			return s.tailPage, true
		}
		return -1, false
	}
	if logicalPage > fullPages {
		return -1, false
	}
	if pid, ok := s.cowOverrides[logicalPage]; ok {
		return pid, true
	}
	if logicalPage >= s.sharedFullPages {
		idx := logicalPage - s.sharedFullPages
		if idx >= 0 && idx < len(s.localFull) {
			return s.localFull[idx], true
		}
		return -1, false
	}
	return s.lookupSharedPage(logicalPage)
}

// AppendTokenKV appends one token's K/V raw rows across all slots and updates
// the session's short-conv/SWA state.
func (s *Inkling2CoWSession) AppendTokenKV(kSlots, vSlots [][]byte, conv []float32) error {
	if s == nil || s.closed {
		return fmt.Errorf("inkling2 cow session: closed")
	}
	if len(kSlots) != s.pool.cfg.NumSlots || len(vSlots) != s.pool.cfg.NumSlots {
		return fmt.Errorf("inkling2 cow session: slot count mismatch got (%d,%d), want %d", len(kSlots), len(vSlots), s.pool.cfg.NumSlots)
	}
	for slot := 0; slot < s.pool.cfg.NumSlots; slot++ {
		if len(kSlots[slot]) != s.pool.rowBytes || len(vSlots[slot]) != s.pool.rowBytes {
			return fmt.Errorf("inkling2 cow session: slot %d row bytes mismatch got (%d,%d), want %d",
				slot, len(kSlots[slot]), len(vSlots[slot]), s.pool.rowBytes)
		}
	}
	inPage := s.pos % s.pool.cfg.PageTokens
	if inPage == 0 {
		pid, err := s.pool.AllocPage()
		if err != nil {
			return err
		}
		s.tailPage = pid
	}
	buf := s.pool.pages[s.tailPage]
	for slot := 0; slot < s.pool.cfg.NumSlots; slot++ {
		kOff := s.pool.slotOffset(slot, false, inPage)
		copy(buf[kOff:kOff+s.pool.rowBytes], kSlots[slot])
		vOff := s.pool.slotOffset(slot, true, inPage)
		copy(buf[vOff:vOff+s.pool.rowBytes], vSlots[slot])
	}
	if len(conv) > 0 {
		if len(s.convState) != len(conv) {
			s.convState = make([]float32, len(conv))
		}
		copy(s.convState, conv)
	}
	s.pos++
	if s.pos%s.pool.cfg.PageTokens == 0 {
		s.localFull = append(s.localFull, s.tailPage)
		s.tailPage = -1
	}
	return nil
}

// WriteTokenAt overwrites an already-committed token slot, performing write-time
// copy-on-write if the target physical page is shared (refcount > 1).
func (s *Inkling2CoWSession) WriteTokenAt(logicalPos, slot int, kBytes, vBytes []byte) error {
	if s == nil || s.closed {
		return fmt.Errorf("inkling2 cow session: closed")
	}
	if logicalPos < 0 || logicalPos >= s.pos {
		return fmt.Errorf("inkling2 cow session: logicalPos %d out of range [0,%d)", logicalPos, s.pos)
	}
	if slot < 0 || slot >= s.pool.cfg.NumSlots {
		return fmt.Errorf("inkling2 cow session: slot %d out of range [0,%d)", slot, s.pool.cfg.NumSlots)
	}
	if len(kBytes) != s.pool.rowBytes || len(vBytes) != s.pool.rowBytes {
		return fmt.Errorf("inkling2 cow session: row bytes mismatch got (%d,%d), want %d", len(kBytes), len(vBytes), s.pool.rowBytes)
	}

	pageIdx := logicalPos / s.pool.cfg.PageTokens
	inPage := logicalPos % s.pool.cfg.PageTokens
	fullPages := s.pos / s.pool.cfg.PageTokens

	var pid int32
	if pageIdx == fullPages {
		pid = s.tailPage
	} else if ovPID, ok := s.cowOverrides[pageIdx]; ok {
		if s.pool.RefCount(ovPID) > 1 {
			newPID, err := s.pool.AllocPage()
			if err != nil {
				return err
			}
			s.pool.copyFullPage(newPID, ovPID)
			s.pool.cowCopies.Add(1)
			s.pool.ReleasePage(ovPID)
			s.cowOverrides[pageIdx] = newPID
			pid = newPID
		} else {
			pid = ovPID
		}
	} else if pageIdx >= s.sharedFullPages {
		pid = s.localFull[pageIdx-s.sharedFullPages]
	} else {
		srcPID, ok := s.lookupSharedPage(pageIdx)
		if !ok {
			return fmt.Errorf("inkling2 cow session: missing shared page %d", pageIdx)
		}
		if s.isSharedPageAliased(pageIdx) {
			newPID, err := s.pool.AllocPage()
			if err != nil {
				return err
			}
			s.pool.copyFullPage(newPID, srcPID)
			s.pool.cowCopies.Add(1)
			if s.cowOverrides == nil {
				s.cowOverrides = make(map[int]int32)
			}
			s.cowOverrides[pageIdx] = newPID
			pid = newPID
		} else {
			pid = srcPID
		}
	}

	buf := s.pool.pages[pid]
	kOff := s.pool.slotOffset(slot, false, inPage)
	copy(buf[kOff:kOff+s.pool.rowBytes], kBytes)
	vOff := s.pool.slotOffset(slot, true, inPage)
	copy(buf[vOff:vOff+s.pool.rowBytes], vBytes)
	return nil
}

// ReadTokenKV reads the committed K and V raw bytes for logicalPos and slot.
func (s *Inkling2CoWSession) ReadTokenKV(logicalPos, slot int) (kBytes, vBytes []byte, err error) {
	if s == nil || s.closed {
		return nil, nil, fmt.Errorf("inkling2 cow session: closed")
	}
	if logicalPos < 0 || logicalPos >= s.pos {
		return nil, nil, fmt.Errorf("inkling2 cow session: logicalPos %d out of range [0,%d)", logicalPos, s.pos)
	}
	if slot < 0 || slot >= s.pool.cfg.NumSlots {
		return nil, nil, fmt.Errorf("inkling2 cow session: slot %d out of range [0,%d)", slot, s.pool.cfg.NumSlots)
	}
	pageIdx := logicalPos / s.pool.cfg.PageTokens
	inPage := logicalPos % s.pool.cfg.PageTokens
	pid, ok := s.PhysicalPageFor(pageIdx)
	if !ok {
		return nil, nil, fmt.Errorf("inkling2 cow session: unmapped page %d", pageIdx)
	}
	buf := s.pool.pages[pid]
	kOff := s.pool.slotOffset(slot, false, inPage)
	vOff := s.pool.slotOffset(slot, true, inPage)
	kOut := make([]byte, s.pool.rowBytes)
	vOut := make([]byte, s.pool.rowBytes)
	copy(kOut, buf[kOff:kOff+s.pool.rowBytes])
	copy(vOut, buf[vOff:vOff+s.pool.rowBytes])
	return kOut, vOut, nil
}

// PoisonUncommittedTail deliberately corrupts every byte of the uncommitted tail
// slots [pos%PageTokens, PageTokens) in the active tail page.
func (s *Inkling2CoWSession) PoisonUncommittedTail(seed uint64) {
	if s == nil || s.closed || s.tailPage < 0 {
		return
	}
	committed := s.pos % s.pool.cfg.PageTokens
	if committed == 0 {
		return
	}
	buf := s.pool.pages[s.tailPage]
	x := seed ^ uint64(s.tailPage+1)*0x9e3779b97f4a7c15
	for slot := 0; slot < s.pool.cfg.NumSlots; slot++ {
		for _, isV := range []bool{false, true} {
			start := s.pool.slotOffset(slot, isV, committed)
			end := s.pool.slotOffset(slot, isV, s.pool.cfg.PageTokens)
			for i := start; i < end; i++ {
				x ^= x << 13
				x ^= x >> 7
				x ^= x << 17
				b := byte(x)
				if b == 0 {
					b = 0x5A
				}
				buf[i] = b
			}
		}
	}
}

// Fork creates an independent child session sharing all full pages in O(1) via
// refcounting, copying only the committed tokens of an active partial tail page.
func (s *Inkling2CoWSession) Fork() (*Inkling2CoWSession, error) {
	if s == nil || s.closed {
		return nil, fmt.Errorf("inkling2 cow session: closed")
	}
	s.freezeLocalFull()
	childTail := int32(-1)
	tailTokens := s.pos % s.pool.cfg.PageTokens
	if tailTokens > 0 && s.tailPage >= 0 {
		pid, err := s.pool.AllocPage()
		if err != nil {
			return nil, err
		}
		s.pool.copyPartialTail(pid, s.tailPage, tailTokens)
		childTail = pid
	}
	s.prefix.retain()
	var childOverrides map[int]int32
	if len(s.cowOverrides) > 0 {
		childOverrides = make(map[int]int32, len(s.cowOverrides))
		for k, pid := range s.cowOverrides {
			s.pool.RetainPage(pid)
			childOverrides[k] = pid
		}
	}
	var childConv []float32
	if len(s.convState) > 0 {
		childConv = make([]float32, len(s.convState))
		copy(childConv, s.convState)
	}
	s.pool.forkCount.Add(1)
	return &Inkling2CoWSession{
		pool:            s.pool,
		pos:             s.pos,
		prefix:          s.prefix,
		sharedFullPages: s.sharedFullPages,
		tailPage:        childTail,
		cowOverrides:    childOverrides,
		convState:       childConv,
	}, nil
}

// Checkpoint captures an O(1) full-page CoW checkpoint at the current position.
func (s *Inkling2CoWSession) Checkpoint() (*Inkling2CoWCheckpoint, error) {
	if s == nil || s.closed {
		return nil, fmt.Errorf("inkling2 cow session: closed")
	}
	s.freezeLocalFull()
	ckTail := int32(-1)
	tailTokens := s.pos % s.pool.cfg.PageTokens
	if tailTokens > 0 && s.tailPage >= 0 {
		pid, err := s.pool.AllocPage()
		if err != nil {
			return nil, err
		}
		s.pool.copyPartialTail(pid, s.tailPage, tailTokens)
		ckTail = pid
	}
	s.prefix.retain()
	var ckOverrides map[int]int32
	if len(s.cowOverrides) > 0 {
		ckOverrides = make(map[int]int32, len(s.cowOverrides))
		for k, pid := range s.cowOverrides {
			s.pool.RetainPage(pid)
			ckOverrides[k] = pid
		}
	}
	var ckConv []float32
	if len(s.convState) > 0 {
		ckConv = make([]float32, len(s.convState))
		copy(ckConv, s.convState)
	}
	return &Inkling2CoWCheckpoint{
		pool:            s.pool,
		pos:             s.pos,
		prefix:          s.prefix,
		sharedFullPages: s.sharedFullPages,
		tailPage:        ckTail,
		cowOverrides:    ckOverrides,
		convState:       ckConv,
	}, nil
}

// Rollback discards all state written after ck and restores the session to ck's
// exact committed state without leaking physical pages.
func (s *Inkling2CoWSession) Rollback(ck *Inkling2CoWCheckpoint) error {
	if s == nil || s.closed {
		return fmt.Errorf("inkling2 cow session: closed")
	}
	if ck == nil || ck.closed || ck.pool != s.pool {
		return ErrInkling2NoCheckpoint
	}
	newTail := int32(-1)
	tailTokens := ck.pos % s.pool.cfg.PageTokens
	if tailTokens > 0 && ck.tailPage >= 0 {
		pid, err := s.pool.AllocPage()
		if err != nil {
			return err
		}
		s.pool.copyPartialTail(pid, ck.tailPage, tailTokens)
		newTail = pid
	}
	// Release current session's pages after allocating replacement tail so rollback
	// fails cleanly on OOM without corrupting current state.
	if s.tailPage >= 0 {
		s.pool.ReleasePage(s.tailPage)
		s.tailPage = -1
	}
	for _, pid := range s.localFull {
		s.pool.ReleasePage(pid)
	}
	s.localFull = nil
	for k, pid := range s.cowOverrides {
		s.pool.ReleasePage(pid)
		delete(s.cowOverrides, k)
	}
	if s.prefix != nil {
		s.prefix.release(s.pool)
		s.prefix = nil
	}

	ck.prefix.retain()
	s.prefix = ck.prefix
	s.sharedFullPages = ck.sharedFullPages
	s.tailPage = newTail
	s.pos = ck.pos
	if len(ck.cowOverrides) > 0 {
		s.cowOverrides = make(map[int]int32, len(ck.cowOverrides))
		for k, pid := range ck.cowOverrides {
			s.pool.RetainPage(pid)
			s.cowOverrides[k] = pid
		}
	} else {
		s.cowOverrides = nil
	}
	if len(ck.convState) > 0 {
		if len(s.convState) != len(ck.convState) {
			s.convState = make([]float32, len(ck.convState))
		}
		copy(s.convState, ck.convState)
	} else {
		s.convState = nil
	}
	return nil
}

// Close releases all physical page references held by s.
func (s *Inkling2CoWSession) Close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	if s.tailPage >= 0 {
		s.pool.ReleasePage(s.tailPage)
		s.tailPage = -1
	}
	for _, pid := range s.localFull {
		s.pool.ReleasePage(pid)
	}
	s.localFull = nil
	for k, pid := range s.cowOverrides {
		s.pool.ReleasePage(pid)
		delete(s.cowOverrides, k)
	}
	if s.prefix != nil {
		s.prefix.release(s.pool)
		s.prefix = nil
	}
	return nil
}
