package agent

import (
	"context"
	"log"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/ctxmmu"
	"firstfoundation.si/trantor/internal/enginestep"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/nativeperf"
)

type qwen4PrefixBridgeAdapter struct {
	bridge *ctxmmu.Qwen4PrefixBridge
}

func toQwen4PrefixBridgeSpec(d *model.Qwen4PrefixDescriptor) *ctxmmu.Qwen4PrefixBridgeSpec {
	if d == nil {
		return nil
	}
	return &ctxmmu.Qwen4PrefixBridgeSpec{
		SessionID:          d.SessionID,
		CreatedAt:          d.CreatedAt,
		ExpiresAt:          d.ExpiresAt,
		TTL:                d.TTL,
		CommittedTokens:    d.CommittedTokens,
		TokenSequence:      d.TokenSequence,
		AttentionGeometry:  d.AttentionGeometry,
		AttentionHeadCount: d.AttentionHeadCount,
		DeltaNetLayers:     d.DeltaNetLayers,
		DeltaNetValueHeads: d.DeltaNetValueHeads,
		DeltaNetKeyHeadDim: d.DeltaNetKeyHeadDim,
		DeltaNetValHeadDim: d.DeltaNetValHeadDim,
		DeltaNetConvKernel: d.DeltaNetConvKernel,
		DeltaNetStateBytes: d.DeltaNetStateBytes,
		RoPEPositionIndex:  d.RoPEPositionIndex,
		RoPEBaseFrequency:  d.RoPEBaseFrequency,
		MRoPE3D:            d.MRoPE3D,
		PositionDelta:      d.PositionDelta,
		PrefixHash:         d.PrefixHash,
		PrefixHashHex:      d.PrefixHashHex,
	}
}

func (a qwen4PrefixBridgeAdapter) OnCapturePrefix(desc *model.Qwen4PrefixDescriptor) error {
	return a.bridge.OnCapturePrefix(toQwen4PrefixBridgeSpec(desc))
}

func (a qwen4PrefixBridgeAdapter) OnRestorePrefix(desc *model.Qwen4PrefixDescriptor) error {
	return a.bridge.OnRestorePrefix(toQwen4PrefixBridgeSpec(desc))
}

func (a qwen4PrefixBridgeAdapter) OnEvictPrefix(sessionID string) {
	a.bridge.OnEvictPrefix(sessionID)
}

func (p *InKernelPlanner) ensureQwen4PrefixBridge(be compute.Backend) {
	if p == nil || p.m == nil || !p.m.Cfg.IsQwen4Family() || !model.Qwen4PrefixCacheEnabled() {
		return
	}
	p.m.AttachQwen4PrefixBridge(be, qwen4PrefixBridgeAdapter{bridge: ctxmmu.NewQwen4PrefixBridge(nil)})
}

func (p *InKernelPlanner) qwen4SpecConfig() (model.Qwen4MoeSpecConfig, bool) {
	if p == nil || p.m == nil || !p.m.Cfg.IsQwen4Family() {
		return model.Qwen4MoeSpecConfig{}, false
	}
	return model.Qwen4MoeSpecConfigForSelector(p.speculativeMode, p.m.HasQwen4MTPHead())
}

func (p *InKernelPlanner) qwen4SpecDecodeConfig(
	ctx context.Context,
	temp float64,
	logitBias model.LogitBias,
	freqPenalty, presPenalty float64,
	visionPrefill *nativeVisionPrefill,
	cachePopulate bool,
	measurement *nativeInferenceMeasurement,
) (model.Qwen4MoeSpecConfig, bool) {
	if p == nil || p.m == nil || !p.m.Cfg.IsQwen4Family() || cachePopulate || visionPrefill != nil {
		return model.Qwen4MoeSpecConfig{}, false
	}
	if temp > 0 || len(logitBias) > 0 || freqPenalty != 0 || presPenalty != 0 {
		return model.Qwen4MoeSpecConfig{}, false
	}
	if nativeStructuredConstraintFromContext(ctx) != nil || nativeThinkingConstraintFromContext(ctx) != nil {
		return model.Qwen4MoeSpecConfig{}, false
	}
	if measurement != nil && (!measurement.inferenceDisabled || measurement.topLogprobsK > 0) {
		return model.Qwen4MoeSpecConfig{}, false
	}
	return p.qwen4SpecConfig()
}

func (p *InKernelPlanner) runQwen4SpecDecode(
	ctx context.Context,
	s *model.Session,
	ids []int,
	logits []float32,
	maxNew int,
	stops map[int]bool,
	emit func(int) bool,
	traceID string,
	specCfg model.Qwen4MoeSpecConfig,
	measurement *nativeInferenceMeasurement,
) (gen int, stopped bool, decodeS float64, err error) {
	if maxNew <= 0 {
		return 0, false, 0, nil
	}
	if len(stops) > 0 {
		specCfg.StopTokens = make([]int, 0, len(stops))
		for tok := range stops {
			specCfg.StopTokens = append(specCfg.StopTokens, tok)
		}
	}
	dec, derr := model.NewSessionQwen4MoeSpecDecoder(s, specCfg)
	if derr != nil {
		return 0, false, 0, derr
	}
	defer dec.Close()
	dec.ObservePrompt(ids)

	measurement.startDecodeTrace()
	hostSpan := nativeperf.StartDecodeSpan()
	defer hostSpan.Abandon()
	td := time.Now()
	defer func() {
		decodeS = time.Since(td).Seconds()
		hostSpan.Finish(ctx, max(gen-1, 0))
		enginestep.Default.ObservePhaseContext(ctx, enginestep.PhaseDecode, time.Since(td))
		st := dec.Stats()
		s.SetQwen4SpecStats(st)
		log.Printf("qwen4_spec_decode mode=%s rounds=%d drafted=%d accepted=%d accept_rate=%.4f mean_tok_per_round=%.2f mtp_rounds=%d lookup_rounds=%d ngram_rounds=%d",
			st.DecodeMode, st.Rounds, st.TotalDrafted, st.TotalAccepted, st.AcceptanceRate(), st.MeanTokensPerRound(),
			st.MTPRounds, st.PromptLookupRounds, st.NGramRounds)
	}()

	firstTok := model.Qwen4MoeGreedyArgmax(logits)
	p.recordNativeFirstDraw(traceID, firstTok, stops[firstTok])
	if firstTok < 0 || stops[firstTok] {
		return 0, true, 0, nil
	}
	if err = measurement.record(logits, firstTok); err != nil {
		return 0, false, 0, err
	}
	emitStopped := emit != nil && emit(firstTok)
	gen = 1
	if err = measurement.recordDecodeTrace(gen, firstTok); err != nil {
		return gen, false, 0, err
	}
	dec.ObserveCommitted([]int{firstTok})
	if emitStopped || gen >= maxNew {
		return gen, emitStopped, 0, nil
	}
	if err = ctx.Err(); err != nil {
		return gen, false, 0, err
	}

	history := make([]int, 0, len(ids)+maxNew)
	history = append(history, ids...)
	history = append(history, firstTok)

	for gen < maxNew {
		if err = ctx.Err(); err != nil {
			return gen, false, 0, err
		}
		stepStart := time.Now()
		res, serr := dec.StepSpeculative(history[len(history)-1], history, maxNew-gen)
		if serr != nil {
			return gen, false, 0, serr
		}
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, len(res.Emitted), time.Since(stepStart))
		for _, tok := range res.Emitted {
			if tok < 0 || stops[tok] {
				return gen, true, 0, nil
			}
			emitStopped = emit != nil && emit(tok)
			gen++
			if err = measurement.recordDecodeTrace(gen, tok); err != nil {
				return gen, false, 0, err
			}
			history = append(history, tok)
			dec.ObserveCommitted([]int{tok})
			if emitStopped {
				return gen, true, 0, nil
			}
			if gen >= maxNew {
				return gen, false, 0, nil
			}
		}
	}
	return gen, false, 0, nil
}
