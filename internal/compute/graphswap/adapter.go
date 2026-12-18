package graphswap

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
	"firstfoundation.si/trantor/pkg/enginekit"
)

type SlotMapping struct {
	Region         string
	Layer          int32
	SubSlot        uint32
	ABI            cubinelf.ABIProfile
	MaxRegs        uint32
	MaxSharedBytes uint64
	Grid           [3]uint32
	Block          [3]uint32
	SharedMemBytes uint32
	InRoute        Route
	OutRoute       Route
}

var ErrMissingProbes = fmt.Errorf("%w: probes required", ErrStaged)

type Stager struct {
	M      *Manager
	Slots  map[string]SlotMapping
	Probes []string
	Policy StagePolicy
}

var _ enginekit.KernelBundleStager = Stager{}

func (s Stager) BaselineMetrics(ctx context.Context) (enginekit.EvalMetrics, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return enginekit.EvalMetrics{}, err
		}
	}
	return toEvalMetrics(s.M.Active().Metrics), nil
}

func (s Stager) StageBundle(ctx context.Context, bundle enginekit.KernelBundle) (enginekit.StagedBundle, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	if len(bundle.Ops) == 0 {
		return nil, fmt.Errorf("%w: bundle has no ops", ErrStaged)
	}
	if len(s.Probes) == 0 {
		return nil, fmt.Errorf("%w: stager has no probes configured", ErrMissingProbes)
	}
	type slotKey struct {
		region  string
		layer   int32
		subslot uint32
	}
	enabledKeys := make(map[slotKey]struct{}, len(bundle.Ops))
	ops := make([]PatchOp, 0, len(bundle.Ops))
	for _, op := range bundle.Ops {
		img, err := resolveBundleOpImage(op)
		if err != nil {
			return nil, err
		}
		m := s.mappingFor(op.Slot)
		layer := m.Layer
		if op.LayerMask != nil {
			layer = *op.LayerMask
		}
		p := PatchOp{
			Region:         m.Region,
			Layer:          layer,
			SubSlot:        m.SubSlot,
			Enable:         true,
			Image:          img,
			Entry:          strings.TrimSpace(op.Entry),
			ABI:            m.ABI,
			MaxRegs:        m.MaxRegs,
			MaxSharedBytes: m.MaxSharedBytes,
			Grid:           defaultDim(m.Grid, [3]uint32{1, 1, 1}),
			Block:          defaultDim(m.Block, [3]uint32{128, 1, 1}),
			SharedMemBytes: m.SharedMemBytes,
			InRoute:        m.InRoute,
			OutRoute:       m.OutRoute,
		}
		ops = append(ops, p)
		enabledKeys[slotKey{p.Region, p.Layer, p.SubSlot}] = struct{}{}
	}
	for _, op := range bundle.Ops {
		for _, rep := range op.Replaces {
			if rep == op.Slot {
				continue
			}
			m, ok := s.Slots[rep]
			if !ok {
				if _, exists := s.M.regions[rep]; !exists {
					continue
				}
				m = SlotMapping{Region: rep, Layer: -1}
			}
			layer := m.Layer
			if op.LayerMask != nil {
				layer = *op.LayerMask
			}
			k := slotKey{m.Region, layer, m.SubSlot}
			if _, clobbered := enabledKeys[k]; clobbered {
				continue
			}
			ops = append(ops, PatchOp{Region: m.Region, Layer: layer, SubSlot: m.SubSlot, Enable: false})
		}
	}
	policy := s.Policy
	if policy.MaxKL == 0 {
		policy.MaxKL = bundle.MaxLogitKL
	}
	if policy.ExpectedKVEpochDigest == "" {
		policy.ExpectedKVEpochDigest = bundle.EffectiveKVEpochDigest()
	}
	st, err := s.M.StageWithPolicy(ctx, ops, s.Probes, policy)
	if err != nil {
		return nil, err
	}
	return &stagedBundle{m: s.M, s: st}, nil
}

func (s Stager) RestoreGeneration(ctx context.Context, generation uint64) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if s.M.Active().Generation == generation {
		return nil
	}
	if s.M.PrevGeneration() == generation {
		_, err := s.M.Rollback()
		return err
	}
	return fmt.Errorf("%w: generation %d not retained for instant rollback", ErrStaged, generation)
}

func (s Stager) mappingFor(slot string) SlotMapping {
	if m, ok := s.Slots[slot]; ok {
		return m
	}
	return SlotMapping{
		Region:   slot,
		Layer:    -1,
		SubSlot:  0,
		Grid:     [3]uint32{1, 1, 1},
		Block:    [3]uint32{128, 1, 1},
		InRoute:  RouteRegionIn,
		OutRoute: RouteRegionOut,
	}
}

func resolveBundleOpImage(op enginekit.KernelBundleOp) ([]byte, error) {
	if len(op.PTX) > 0 {
		return op.PTX, nil
	}
	if strings.TrimSpace(op.PTXText) != "" {
		return []byte(op.PTXText), nil
	}
	if p := strings.TrimSpace(op.PTXPath); p != "" {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, fmt.Errorf("%w: read %s: %v", ErrStaged, p, err)
		}
		return raw, nil
	}
	return nil, fmt.Errorf("%w: op %q has no kernel image", ErrStaged, op.Slot)
}

func defaultDim(v, fallback [3]uint32) [3]uint32 {
	if v[0] == 0 {
		return fallback
	}
	return v
}

type stagedBundle struct {
	m         *Manager
	s         *Staged
	activated bool
}

func (b *stagedBundle) Parity() enginekit.KernelSlotParity {
	p := b.s.Parity()
	maxKL := p.MaxKL
	return enginekit.KernelSlotParity{
		Probes:     p.GreedyTokensTotal,
		Matched:    p.GreedyTokensMatched,
		Passed:     p.GreedyTokensTotal > 0 && p.GreedyTokensMatched == p.GreedyTokensTotal,
		MaxLogitKL: &maxKL,
		Mode:       "greedy",
	}
}

func (b *stagedBundle) ProbeMetrics() enginekit.EvalMetrics { return toEvalMetrics(b.s.Metrics()) }
func (b *stagedBundle) Digest() string                      { return "sha256:" + b.s.Digest() }

func (b *stagedBundle) Activate() (uint64, error) {
	gen, err := b.s.Activate()
	if err != nil {
		return 0, err
	}
	b.activated = true
	return gen, nil
}

func (b *stagedBundle) Rollback() error {
	if !b.activated {
		return errors.New("graphswap: staged bundle was not activated")
	}
	_, err := b.m.Rollback()
	return err
}

func (b *stagedBundle) Discard() error {
	b.s.Discard()
	return nil
}

func toEvalMetrics(m Metrics) enginekit.EvalMetrics {
	return enginekit.EvalMetrics{LatencyMs: m.P95Micros / 1000}
}
