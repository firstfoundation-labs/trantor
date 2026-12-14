package compute

const (
	qwen35DecodeBatchScratchEntries = 9
	cudaDecodeBatchMaxLanes         = Qwen35IndependentDecodeBatchMaxLanes
	cudaDecodeBatchGDNTileLanes     = cudaDecodeBatchMaxLanes
)

func cudaDecodeBatchGDNScratchRows(lanes int) int {
	if lanes <= 0 {
		return 0
	}
	if lanes > cudaDecodeBatchGDNTileLanes {
		return cudaDecodeBatchGDNTileLanes
	}
	return lanes
}

// One request owns these containers. Reset after each GDN layer so released
// tensor and buffer owners do not survive into the next layer.
type qwen35DecodeBatchScratch[B any] struct {
	tensors [qwen35DecodeBatchScratchEntries]Tensor
	buffers [qwen35DecodeBatchScratchEntries]B
}

func (s *qwen35DecodeBatchScratch[B]) prepare(count int) ([]Tensor, []B) {
	if count != len(s.tensors) {
		return make([]Tensor, 0, count), make([]B, 0, count)
	}
	return s.tensors[:0], s.buffers[:0]
}

func (s *qwen35DecodeBatchScratch[B]) reset() {
	clear(s.tensors[:])
	clear(s.buffers[:])
}

func allQwen35BatchGreedy(greedy []bool, lanes int) bool {
	if lanes <= 0 || len(greedy) != lanes {
		return false
	}
	for _, g := range greedy {
		if !g {
			return false
		}
	}
	return true
}
