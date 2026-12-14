package engine

import (
	"fmt"

	"firstfoundation.si/trantor/internal/compute"
)

type Top20SamplingParams struct {
	TopK        int
	Temperature float32
	MinP        float32
	TopP        float32
}

func DefaultTop20SamplingParams() Top20SamplingParams {
	return Top20SamplingParams{
		TopK:        compute.SamplingBitonicDefaultK,
		Temperature: 1.0,
		MinP:        0.05,
		TopP:        0.95,
	}
}

func SampleTop20WithCoord(be compute.Backend, logits *compute.Tensor, hostLogits []float32, params Top20SamplingParams, coord SamplingCoord) (int32, compute.DraftDistribution, error) {
	topK := params.TopK
	if topK <= 0 {
		topK = compute.SamplingBitonicDefaultK
	}
	topP := params.TopP
	if topP <= 0 || topP > 1 {
		topP = 1.0
	}

	var dist compute.DraftDistribution
	var usedBackend bool
	var err error
	if logits != nil && be != nil {
		if wb, ok := be.(compute.WarpBitonicTop20Backend); ok {
			dist, usedBackend, err = wb.SampleWarpBitonicTop20(*logits, topK, params.Temperature, params.MinP, topP)
			if err != nil {
				return -1, dist, err
			}
		}
	}
	if !usedBackend {
		if len(hostLogits) == 0 && logits != nil {
			dist, err = compute.SampleWarpBitonicTop20(logits, topK, params.Temperature, params.MinP, topP)
		} else {
			dist, err = compute.WarpBitonicTop20Host(hostLogits, topK, params.Temperature, params.MinP, topP)
		}
		if err != nil {
			return -1, dist, err
		}
	}

	if params.Temperature <= 0 {
		return dist.GreedyID, dist, nil
	}
	u := coord.Draw()
	return dist.Sample(u), dist, nil
}

func VerifySpeculativeRound(be compute.Backend, targetLogits *compute.Tensor, targetRows [][]float32, draftTokens []int32, draftDists []compute.DraftDistribution, pos int64, temp float32, seed uint64) (compute.SpeculativeAcceptResult, error) {
	if targetLogits != nil && be != nil {
		if sb, ok := be.(compute.SpeculativeAcceptBackend); ok {
			vocab := 0
			if len(targetRows) > 0 {
				vocab = len(targetRows[0])
			} else if len(targetLogits.Shape) >= 2 {
				vocab = targetLogits.Shape[len(targetLogits.Shape)-1]
			}
			res, used, err := sb.SpeculativeAcceptRound(compute.SpeculativeAcceptInput{
				TargetLogits: *targetLogits,
				DraftTokens:  draftTokens,
				DraftDists:   draftDists,
				Vocab:        vocab,
				Position:     pos,
				Temp:         temp,
				Seed:         seed,
			})
			if used || err != nil {
				return res, err
			}
		}
	}
	if len(targetRows) == 0 {
		if targetLogits == nil {
			return compute.SpeculativeAcceptResult{}, fmt.Errorf("engine: VerifySpeculativeRound requires targetLogits or targetRows")
		}
		return compute.SpeculativeAcceptRound(compute.SpeculativeAcceptInput{
			TargetLogits: *targetLogits,
			DraftTokens:  draftTokens,
			DraftDists:   draftDists,
			Position:     pos,
			Temp:         temp,
			Seed:         seed,
		})
	}
	return compute.SpeculativeAcceptRoundHost(targetRows, draftTokens, draftDists, pos, temp, seed)
}
