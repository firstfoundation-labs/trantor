package qwen4exp

import (
	"fmt"
	"sync"
)

const (
	Qwen4MoeEOSTokenID      = 248044
	Qwen4MoeSplitNgramParts = 128
	Qwen4MoeHeadDim         = 128
	Qwen4MoeBF16RowBytes    = Qwen4MoeHeadDim * 2
	Qwen4MoeFP8RowBytes     = Qwen4MoeHeadDim
)

func DefaultQwen4MoePLEConfig() PLEConfig {
	return PLEConfig{
		NgramSize:     DefaultNgramSize,
		HeadsPerNgram: 8,
		EOSTokenID:    Qwen4MoeEOSTokenID,
		HiddenSize:    2048,
		PLELayerIDs:   []int{2},
		RowBytes:      Qwen4MoeBF16RowBytes,
	}
}

func PLELayerZeroIndex(pleLayerIDs []int) int {
	if len(pleLayerIDs) == 0 || pleLayerIDs[0] <= 0 {
		return -1
	}
	return pleLayerIDs[0] - 1
}

func Qwen4MoeSplitShardTensorName(layerIdx, shardIdx int) string {
	return fmt.Sprintf("model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight", layerIdx, shardIdx)
}

func (idx *PLEExtentIndex) AddSplitNgramShards(layerIdx int, tensorToFile map[string]string, numParts int) error {
	if layerIdx < 0 || numParts <= 0 {
		return fmt.Errorf("ple_extent_index: invalid layerIdx=%d numParts=%d", layerIdx, numParts)
	}
	for i := 0; i < numParts; i++ {
		name := Qwen4MoeSplitShardTensorName(layerIdx, i)
		shardPath, ok := tensorToFile[name]
		if !ok || shardPath == "" {
			return fmt.Errorf("ple_extent_index: missing split shard %q", name)
		}
		if err := idx.AddSafetensorsShard(shardPath, name); err != nil {
			return err
		}
	}
	return nil
}

type PLEPrefetcher struct {
	gatherer *PLERowGatherer
	mu       sync.Mutex
	inFlight bool
	doneCh   chan error
	lastSeq  uint64
}

func NewPLEPrefetcher(gatherer *PLERowGatherer) (*PLEPrefetcher, error) {
	if gatherer == nil {
		return nil, fmt.Errorf("ple_prefetch: nil gatherer")
	}
	return &PLEPrefetcher{gatherer: gatherer}, nil
}

func (p *PLEPrefetcher) StartPrefetch(rowIndices []int64, seq uint64) error {
	p.mu.Lock()
	if p.inFlight {
		p.mu.Unlock()
		return fmt.Errorf("ple_prefetch: transfer already in flight for seq %d", p.lastSeq)
	}
	indices := append([]int64(nil), rowIndices...)
	doneCh := make(chan error, 1)
	p.inFlight = true
	p.doneCh = doneCh
	p.lastSeq = seq
	p.mu.Unlock()

	go func() {
		doneCh <- p.gatherer.GatherRowsSlice(indices, seq)
	}()
	return nil
}

func (p *PLEPrefetcher) WaitAndRead(stream uintptr, seq uint64) ([]byte, error) {
	p.mu.Lock()
	if !p.inFlight || p.doneCh == nil {
		p.mu.Unlock()
		return nil, fmt.Errorf("ple_prefetch: no transfer in flight")
	}
	doneCh := p.doneCh
	p.mu.Unlock()

	err := <-doneCh
	p.mu.Lock()
	p.inFlight = false
	p.doneCh = nil
	p.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if err := p.gatherer.Sync().WaitStream(stream, seq); err != nil {
		return nil, err
	}
	return append([]byte(nil), p.gatherer.StagingBuffer().Bytes()...), nil
}
