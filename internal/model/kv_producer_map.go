package model

import "fmt"

type KVProducerMap struct {
	NumLayers     int
	NumBanks      int
	LayerToBank   []int
	BankConsumers [][]int
}

func NewKVProducerMap(numLayers int, producerOf []int) (*KVProducerMap, error) {
	if numLayers <= 0 {
		return nil, fmt.Errorf("model: KVProducerMap numLayers = %d, want > 0", numLayers)
	}
	if len(producerOf) != numLayers {
		return nil, fmt.Errorf("model: KVProducerMap len(producerOf) = %d, want %d", len(producerOf), numLayers)
	}
	prodToBank := make(map[int]int, numLayers)
	layerToBank := make([]int, numLayers)
	var bankConsumers [][]int
	for l, prod := range producerOf {
		if prod < 0 || prod >= numLayers {
			return nil, fmt.Errorf("model: layer %d references out-of-range producer %d", l, prod)
		}
		bank, ok := prodToBank[prod]
		if !ok {
			bank = len(bankConsumers)
			prodToBank[prod] = bank
			bankConsumers = append(bankConsumers, nil)
		}
		layerToBank[l] = bank
		bankConsumers[bank] = append(bankConsumers[bank], l)
	}
	return &KVProducerMap{
		NumLayers:     numLayers,
		NumBanks:      len(bankConsumers),
		LayerToBank:   layerToBank,
		BankConsumers: bankConsumers,
	}, nil
}

func NewIdentityKVProducerMap(numLayers int) *KVProducerMap {
	prod := make([]int, numLayers)
	for i := range prod {
		prod[i] = i
	}
	pm, _ := NewKVProducerMap(numLayers, prod)
	return pm
}

func (m *KVProducerMap) ProducerBankOf(layer int) int {
	if m == nil || layer < 0 || layer >= len(m.LayerToBank) {
		return layer
	}
	return m.LayerToBank[layer]
}

func (m *KVProducerMap) BankRetentionPositions(cfg Config, bank, ctx int) int {
	if m == nil || bank < 0 || bank >= len(m.BankConsumers) {
		return 0
	}
	best := 0
	for _, l := range m.BankConsumers[bank] {
		pos := cfg.KVLayerResidentPositions(l, ctx)
		if pos > best {
			best = pos
		}
	}
	return best
}

func (m *KVProducerMap) TotalResidentPositions(cfg Config, ctx int) int {
	if m == nil {
		return 0
	}
	total := 0
	for b := 0; b < m.NumBanks; b++ {
		total += m.BankRetentionPositions(cfg, b, ctx)
	}
	return total
}

func (m *KVProducerMap) KVGroupBudgetAt(cfg Config, ctx int) KVGroupBudget {
	b := KVGroupBudget{Ctx: ctx}
	if m == nil {
		return cfg.KVGroupBudgetAt(ctx)
	}
	stride := cfg.NumKVHeads * cfg.HeadDim
	if stride < 0 {
		stride = 0
	}
	for bank := 0; bank < m.NumBanks; bank++ {
		hasFull := false
		hasWindow := false
		hasRecurrent := false
		for _, l := range m.BankConsumers[bank] {
			switch cfg.KVLayerGroupOf(l) {
			case KVGroupFull:
				hasFull = true
			case KVGroupSlidingWindow:
				hasWindow = true
			case KVGroupRecurrent:
				hasRecurrent = true
			}
		}
		pos := m.BankRetentionPositions(cfg, bank, ctx)
		floats := pos * stride * kvGroupPlanes
		switch {
		case hasFull:
			b.FullLayers++
			b.FullFloats += floats
		case hasWindow:
			b.WindowLayers++
			b.WindowFloats += floats
		case hasRecurrent:
			b.RecurrentLayers++
			b.RecurrentFloats += cfg.recurrentStateFloats()
		}
	}
	return b
}

func (c *KVCache) AttachProducerMap(pm *KVProducerMap, initialCapTokens int) error {
	if c == nil || pm == nil {
		return nil
	}
	if pm.NumLayers != c.cfg.NumLayers {
		return fmt.Errorf("model: producer map layers %d != config NumLayers %d", pm.NumLayers, c.cfg.NumLayers)
	}
	c.producerMap = pm
	stride := c.kvStride()
	if initialCapTokens < 0 {
		initialCapTokens = 0
	}
	bankK := make([][]float32, pm.NumBanks)
	bankKraw := make([][]float32, pm.NumBanks)
	bankV := make([][]float32, pm.NumBanks)
	for b := 0; b < pm.NumBanks; b++ {
		capFloats := initialCapTokens * stride
		bankK[b] = make([]float32, 0, capFloats)
		bankKraw[b] = make([]float32, 0, capFloats)
		bankV[b] = make([]float32, 0, capFloats)
	}
	for l := 0; l < c.cfg.NumLayers; l++ {
		b := pm.LayerToBank[l]
		c.K[l] = bankK[b]
		c.Kraw[l] = bankKraw[b]
		c.V[l] = bankV[b]
	}
	return nil
}

func (c *KVCache) PhysicalBankCount() int {
	if c == nil {
		return 0
	}
	if c.producerMap != nil {
		return c.producerMap.NumBanks
	}
	return c.cfg.NumLayers
}

func (c *KVCache) ProducerBankOf(layer int) int {
	if c == nil || c.producerMap == nil {
		return layer
	}
	return c.producerMap.ProducerBankOf(layer)
}
