package ggufload

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"

	"firstfoundation.si/trantor/internal/model"
)

// The DSpark draft ships only as the HF checkpoint's BF16 mtp.safetensors
// (no GGUF carries it); its geometry is config.json's mtp_config.
const (
	inkling2DSparkWeightsFile = "mtp.safetensors"
	inkling2DSparkConfigFile  = "config.json"
)

type inkling2DSparkConfig struct {
	TextConfig struct {
		UnpaddedVocabSize int `json:"unpadded_vocab_size"`
	} `json:"text_config"`
	MTPConfig *struct {
		HiddenSize        int     `json:"hidden_size"`
		NumHiddenLayers   int     `json:"num_hidden_layers"`
		NumAttentionHeads int     `json:"num_attention_heads"`
		NumKeyValueHeads  int     `json:"num_key_value_heads"`
		HeadDim           int     `json:"head_dim"`
		IntermediateSize  int     `json:"intermediate_size"`
		RMSNormEps        float32 `json:"rms_norm_eps"`
		RopeTheta         float64 `json:"rope_theta"`
		LocalLayerIDs     []int   `json:"local_layer_ids"`
		SlidingWindowSize int     `json:"sliding_window_size"`
		BlockSize         int     `json:"block_size"`
		MarkovRank        int     `json:"markov_rank"`
		MarkovHeadType    string  `json:"markov_head_type"`
		TargetLayerIDs    []int   `json:"target_layer_ids"`
		QBias             bool    `json:"q_bias"`
		OBias             bool    `json:"o_bias"`
	} `json:"mtp_config"`
}

// Inkling2DSparkModel is the DSpark draft bound to a loaded target, whose
// token embedding, embedding norm and LM head it shares. TargetVisits are the
// target layer visits to tap (Inkling2LoopHost.FeatureVisits).
type Inkling2DSparkModel struct {
	HP             model.Inkling2DSparkHParams
	Weights        *model.Inkling2DSparkWeights
	TargetVisits   []int
	DraftShortlist *Inkling2DSparkHybridShortlist
	closer         io.Closer
}

func (m *Inkling2DSparkModel) Close() error {
	if m.closer == nil {
		return nil
	}
	return m.closer.Close()
}

// OpenInkling2DSpark binds dir/mtp.safetensors with dir/config.json, where dir
// is the HF snapshot of the target checkpoint.
func OpenInkling2DSpark(dir string, target *Inkling2LoopModel) (*Inkling2DSparkModel, error) {
	raw, err := os.ReadFile(filepath.Join(dir, inkling2DSparkConfigFile))
	if err != nil {
		return nil, err
	}
	var cfg inkling2DSparkConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("inkling2 dspark: %s: %w", inkling2DSparkConfigFile, err)
	}
	data, closer, _, err := model.MmapOpen(filepath.Join(dir, inkling2DSparkWeightsFile))
	if err != nil {
		return nil, err
	}
	m, err := bindInkling2DSpark(&cfg, data, target)
	if err != nil {
		closer.Close()
		return nil, err
	}
	m.closer = closer
	return m, nil
}

func bindInkling2DSpark(cfg *inkling2DSparkConfig, data []byte, target *Inkling2LoopModel) (*Inkling2DSparkModel, error) {
	mc := cfg.MTPConfig
	if mc == nil {
		return nil, fmt.Errorf("inkling2 dspark: config has no mtp_config")
	}
	if mc.MarkovHeadType != "rnn_hidden" || mc.QBias || mc.OBias {
		return nil, fmt.Errorf("inkling2 dspark: unsupported mtp_config (markov_head_type %q, q_bias %v, o_bias %v)", mc.MarkovHeadType, mc.QBias, mc.OBias)
	}
	thp := target.HP
	visits := thp.Layers + (thp.Passes-1)*(thp.CoreEnd-thp.CoreStart)
	tl := mc.TargetLayerIDs
	if len(tl) < 2 || tl[len(tl)-1] != visits || mc.HiddenSize != thp.Hidden {
		return nil, fmt.Errorf("inkling2 dspark: target_layer_ids %v / hidden %d do not fit a %d-visit, %d-wide target", tl, mc.HiddenSize, visits, thp.Hidden)
	}
	for i := 1; i < len(tl); i++ {
		if tl[i] <= tl[i-1] {
			return nil, fmt.Errorf("inkling2 dspark: target_layer_ids %v not strictly increasing", tl)
		}
	}
	hp := model.Inkling2DSparkHParams{
		Hidden: mc.HiddenSize, Layers: mc.NumHiddenLayers, Heads: mc.NumAttentionHeads,
		KVHeads: mc.NumKeyValueHeads, HeadDim: mc.HeadDim, Intermediate: mc.IntermediateSize,
		Block: mc.BlockSize, MarkovRank: mc.MarkovRank, SlidingWindow: mc.SlidingWindowSize,
		VocabUnpadded: thp.VocabUnpadded, Taps: len(tl), LocalLayer: make([]bool, mc.NumHiddenLayers),
		NormEps: mc.RMSNormEps, RopeTheta: mc.RopeTheta,
	}
	for _, id := range mc.LocalLayerIDs {
		if id < 0 || id >= hp.Layers {
			return nil, fmt.Errorf("inkling2 dspark: local layer %d of %d", id, hp.Layers)
		}
		hp.LocalLayer[id] = true
	}
	st, err := parseInkling2Safetensors(data)
	if err != nil {
		return nil, err
	}
	H, r, kv, q := hp.Hidden, hp.MarkovRank, hp.KVHeads*hp.HeadDim, hp.Heads*hp.HeadDim
	w := &model.Inkling2DSparkWeights{
		Norm:          st.vec("norm.weight", H),
		MaskEmbed:     st.vec("mask_embed", H),
		MarkovW1:      inkling2BF16Embedding{st.mat("markov_head.markov_w1.weight", -1, r)},
		RnnProj:       st.mat("markov_head.rnn_proj.weight", 3*r, 2*r+2*H),
		RnnBias:       st.vec("markov_head.rnn_proj.bias", 3*r),
		HiddenOut:     st.mat("markov_head.hidden_out.weight", H, r),
		HiddenOutBias: st.vec("markov_head.hidden_out.bias", H),
		MarkovNorm:    st.vec("markov_head.dflare_norm.weight", H),
		TokEmbd:       target.Weights.TokEmbd,
		TokNorm:       target.Weights.TokNorm,
		Output:        target.Weights.Output,
	}
	fuse := st.vec("fuse_weight", (hp.Layers+1)*hp.Taps)
	for l := 0; l <= hp.Layers && fuse != nil; l++ {
		w.FuseWeight = append(w.FuseWeight, fuse[l*hp.Taps:(l+1)*hp.Taps])
	}
	for l := 0; l < hp.Layers; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		w.Layers = append(w.Layers, model.Inkling2DSparkLayerWeights{
			InputNorm:    st.vec(p+"input_layernorm.weight", H),
			PostAttnNorm: st.vec(p+"post_attention_layernorm.weight", H),
			DFlareNorm:   st.vec(p+"dflare_norm.weight", H),
			QNorm:        st.vec(p+"self_attn.q_norm.weight", hp.HeadDim),
			KNorm:        st.vec(p+"self_attn.k_norm.weight", hp.HeadDim),
			KNormCtx:     st.vec(p+"self_attn.k_norm_ctx.weight", hp.HeadDim),
			Wq:           st.mat(p+"self_attn.q_proj.weight", q, H),
			Wk:           st.mat(p+"self_attn.k_proj.weight", kv, H),
			Wv:           st.mat(p+"self_attn.v_proj.weight", kv, H),
			Wo:           st.mat(p+"self_attn.o_proj.weight", H, q),
			WkCtx:        st.mat(p+"self_attn.k_proj_ctx.weight", kv, H),
			WvCtx:        st.mat(p+"self_attn.v_proj_ctx.weight", kv, H),
			Gate:         st.mat(p+"mlp.gate_proj.weight", hp.Intermediate, H),
			Up:           st.mat(p+"mlp.up_proj.weight", hp.Intermediate, H),
			Down:         st.mat(p+"mlp.down_proj.weight", H, hp.Intermediate),
		})
	}
	if st.err != nil {
		return nil, st.err
	}
	if len(st.used) != len(st.entries) {
		for name := range st.entries {
			if !st.used[name] {
				return nil, fmt.Errorf("inkling2 dspark: unbound checkpoint tensor %s", name)
			}
		}
	}
	return &Inkling2DSparkModel{HP: hp, Weights: w, TargetVisits: append([]int(nil), tl...)}, nil
}

type inkling2STEntry struct {
	DType   string `json:"dtype"`
	Shape   []int  `json:"shape"`
	Offsets [2]int `json:"data_offsets"`
}

// inkling2Safetensors binds BF16 tensors of one mapped safetensors file and
// records the first binding error, so a checkpoint missing several tensors
// fails with the first one named.
type inkling2Safetensors struct {
	data    []byte
	entries map[string]inkling2STEntry
	used    map[string]bool
	err     error
}

func parseInkling2Safetensors(data []byte) (*inkling2Safetensors, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("inkling2 dspark: safetensors file of %d bytes", len(data))
	}
	n := binary.LittleEndian.Uint64(data)
	if n > uint64(len(data)-8) {
		return nil, fmt.Errorf("inkling2 dspark: safetensors header of %d bytes exceeds the file", n)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+n], &hdr); err != nil {
		return nil, fmt.Errorf("inkling2 dspark: safetensors header: %w", err)
	}
	st := &inkling2Safetensors{data: data[8+n:], entries: map[string]inkling2STEntry{}, used: map[string]bool{}}
	for name, raw := range hdr {
		if name == "__metadata__" {
			continue
		}
		var e inkling2STEntry
		if err := json.Unmarshal(raw, &e); err != nil {
			return nil, fmt.Errorf("inkling2 dspark: tensor %s: %w", name, err)
		}
		st.entries[name] = e
	}
	return st, nil
}

// bf16 returns the raw BF16 payload of name, checking its element count.
func (st *inkling2Safetensors) bf16(name string, count int) []byte {
	if st.err != nil {
		return nil
	}
	e, ok := st.entries[name]
	if !ok {
		st.err = fmt.Errorf("inkling2 dspark: missing tensor %s", name)
		return nil
	}
	n := 1
	for _, d := range e.Shape {
		n *= d
	}
	if e.DType != "BF16" || (count >= 0 && n != count) || e.Offsets[1]-e.Offsets[0] != 2*n ||
		e.Offsets[0] < 0 || e.Offsets[1] > len(st.data) {
		st.err = fmt.Errorf("inkling2 dspark: tensor %s is %s%v, want BF16 of %d values", name, e.DType, e.Shape, count)
		return nil
	}
	st.used[name] = true
	return st.data[e.Offsets[0]:e.Offsets[1]]
}

func (st *inkling2Safetensors) vec(name string, count int) []float32 {
	raw := st.bf16(name, count)
	if raw == nil {
		return nil
	}
	out := make([]float32, len(raw)/2)
	for i := range out {
		out[i] = bf16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
	}
	return out
}

// mat binds a [rows][cols] BF16 matrix; rows < 0 takes the row count from the file.
func (st *inkling2Safetensors) mat(name string, rows, cols int) *inkling2BF16Matrix {
	if rows < 0 {
		if e, ok := st.entries[name]; ok && len(e.Shape) == 2 {
			rows = e.Shape[0]
		}
	}
	raw := st.bf16(name, rows*cols)
	if raw == nil {
		return &inkling2BF16Matrix{}
	}
	return &inkling2BF16Matrix{rows: rows, cols: cols, raw: raw}
}

func bf16ToF32(u uint16) float32 { return math.Float32frombits(uint32(u) << 16) }

type inkling2BF16Matrix struct {
	rows, cols int
	raw        []byte
}

func (m *inkling2BF16Matrix) Rows() int { return m.rows }
func (m *inkling2BF16Matrix) Cols() int { return m.cols }
func (m *inkling2BF16Matrix) MatVec(dst, x []float32) {
	model.Inkling2LoopParallelRows(m.rows, func(r int) {
		row := m.raw[2*r*m.cols : 2*(r+1)*m.cols]
		var s float32
		for c := range x {
			s += bf16ToF32(binary.LittleEndian.Uint16(row[2*c:])) * x[c]
		}
		dst[r] = s
	})
}

type inkling2BF16Embedding struct{ m *inkling2BF16Matrix }

func (e inkling2BF16Embedding) Row(token int, dst []float32) {
	row := e.m.raw[2*token*e.m.cols : 2*(token+1)*e.m.cols]
	for c := range dst {
		dst[c] = bf16ToF32(binary.LittleEndian.Uint16(row[2*c:]))
	}
}

// Inkling2DSparkTeacherForced runs the target host over tokens (a prompt of
// promptLen tokens and its greedy continuation) and, at every anchor position
// p >= promptLen with a full block of known continuation, drafts Block-1
// tokens and returns how many leading drafts match tokens[p+1:]. Under greedy
// decoding this is the accepted length speculative decode would realize.
func Inkling2DSparkTeacherForced(target *Inkling2LoopModel, draft *Inkling2DSparkModel, tokens []int, promptLen int) ([]int, error) {
	h, err := model.NewInkling2LoopHost(target.HP, target.Weights)
	if err != nil {
		return nil, err
	}
	h.FeatureVisits = draft.TargetVisits
	d, err := model.NewInkling2DSparkDraft(draft.HP, draft.Weights)
	if err != nil {
		return nil, err
	}
	d.Shortlist = inkling2DSparkShortlist()
	gamma := draft.HP.Block - 1
	var accepted []int
	for p, tok := range tokens {
		if p >= promptLen && p+gamma < len(tokens) {
			proposal, err := d.Draft(tok, p)
			if err != nil {
				return nil, err
			}
			n := 0
			for n < gamma && proposal[n] == tokens[p+1+n] {
				n++
			}
			accepted = append(accepted, n)
		}
		h.Step(tok)
		if err := d.Commit(p, h.Features); err != nil {
			return nil, err
		}
	}
	return accepted, nil
}

// inkling2DSparkShortlist reads TRANTOR_INKLING2_DSPARK_SHORTLIST: unset or 0 keeps the
// full Markov head, a positive count shortlists the base logits, negative drops it.
func inkling2DSparkShortlist() int {
	n, _ := strconv.Atoi(os.Getenv("TRANTOR_INKLING2_DSPARK_SHORTLIST"))
	return n
}

const (
	Inkling2DSparkFullVocab             = 200058
	Inkling2DSparkDefaultStaticEntries  = 24576
	Inkling2DSparkDefaultDynamicEntries = 8192
	Inkling2DSparkDefaultTotalEntries   = Inkling2DSparkDefaultStaticEntries + Inkling2DSparkDefaultDynamicEntries
	Inkling2DSparkDefaultRescoreTopK    = 256
	inkling2DSparkQ4GroupSize           = 32
)

type Inkling2DSparkShortlistConfig struct {
	FullVocab      int
	StaticEntries  int
	DynamicEntries int
}

type shortlistDynNode struct {
	tok  int
	prev *shortlistDynNode
	next *shortlistDynNode
}

type Inkling2DSparkHybridShortlist struct {
	fullVocab  int
	staticCap  int
	dynamicCap int
	staticList []int
	staticSet  map[int]struct{}
	dynMap     map[int]*shortlistDynNode
	dynHead    *shortlistDynNode
	dynTail    *shortlistDynNode
}

func NewInkling2DSparkHybridShortlist(cfg Inkling2DSparkShortlistConfig, staticTokens []int) (*Inkling2DSparkHybridShortlist, error) {
	fullVocab := cfg.FullVocab
	if fullVocab <= 0 {
		fullVocab = Inkling2DSparkFullVocab
	}
	staticCap := cfg.StaticEntries
	dynamicCap := cfg.DynamicEntries
	if staticCap == 0 && dynamicCap == 0 {
		staticCap = Inkling2DSparkDefaultStaticEntries
		dynamicCap = Inkling2DSparkDefaultDynamicEntries
	}
	if staticCap < 0 || dynamicCap < 0 || staticCap+dynamicCap <= 0 {
		return nil, fmt.Errorf("inkling2 dspark shortlist: invalid slot counts static=%d dynamic=%d", staticCap, dynamicCap)
	}
	if staticCap+dynamicCap > fullVocab {
		return nil, fmt.Errorf("inkling2 dspark shortlist: slots %d+%d exceed full vocab %d", staticCap, dynamicCap, fullVocab)
	}
	s := &Inkling2DSparkHybridShortlist{
		fullVocab:  fullVocab,
		staticCap:  staticCap,
		dynamicCap: dynamicCap,
		staticList: make([]int, 0, staticCap),
		staticSet:  make(map[int]struct{}, staticCap),
		dynMap:     make(map[int]*shortlistDynNode, dynamicCap),
	}
	if staticTokens == nil {
		for tok := 0; tok < staticCap; tok++ {
			s.staticList = append(s.staticList, tok)
			s.staticSet[tok] = struct{}{}
		}
	} else {
		for _, tok := range staticTokens {
			if len(s.staticList) >= staticCap {
				break
			}
			if tok < 0 || tok >= fullVocab {
				continue
			}
			if _, exists := s.staticSet[tok]; exists {
				continue
			}
			s.staticList = append(s.staticList, tok)
			s.staticSet[tok] = struct{}{}
		}
	}
	return s, nil
}

func (s *Inkling2DSparkHybridShortlist) FullVocab() int  { return s.fullVocab }
func (s *Inkling2DSparkHybridShortlist) StaticCap() int  { return s.staticCap }
func (s *Inkling2DSparkHybridShortlist) DynamicCap() int { return s.dynamicCap }
func (s *Inkling2DSparkHybridShortlist) Capacity() int   { return s.staticCap + s.dynamicCap }
func (s *Inkling2DSparkHybridShortlist) Len() int        { return len(s.staticList) + len(s.dynMap) }

func (s *Inkling2DSparkHybridShortlist) BandwidthRatio() float64 {
	return float64(s.Capacity()) / float64(s.fullVocab)
}

func (s *Inkling2DSparkHybridShortlist) ActiveBandwidthRatio() float64 {
	return float64(s.Len()) / float64(s.fullVocab)
}

func (s *Inkling2DSparkHybridShortlist) IsStatic(tok int) bool {
	_, ok := s.staticSet[tok]
	return ok
}

func (s *Inkling2DSparkHybridShortlist) IsDynamic(tok int) bool {
	_, ok := s.dynMap[tok]
	return ok
}

func (s *Inkling2DSparkHybridShortlist) Contains(tok int) bool {
	return s.IsStatic(tok) || s.IsDynamic(tok)
}

func (s *Inkling2DSparkHybridShortlist) Observe(tokens ...int) {
	if s.dynamicCap == 0 {
		return
	}
	for _, tok := range tokens {
		if tok < 0 || tok >= s.fullVocab {
			continue
		}
		if _, isStatic := s.staticSet[tok]; isStatic {
			continue
		}
		if node, exists := s.dynMap[tok]; exists {
			s.moveToFront(node)
			continue
		}
		node := &shortlistDynNode{tok: tok}
		s.pushFront(node)
		s.dynMap[tok] = node
		if len(s.dynMap) > s.dynamicCap {
			evicted := s.popBack()
			if evicted != nil {
				delete(s.dynMap, evicted.tok)
			}
		}
	}
}

func (s *Inkling2DSparkHybridShortlist) ResetDynamic() {
	clear(s.dynMap)
	s.dynHead = nil
	s.dynTail = nil
}

func (s *Inkling2DSparkHybridShortlist) StaticTokens() []int {
	out := make([]int, len(s.staticList))
	copy(out, s.staticList)
	return out
}

func (s *Inkling2DSparkHybridShortlist) DynamicTokens() []int {
	out := make([]int, 0, len(s.dynMap))
	for n := s.dynHead; n != nil; n = n.next {
		out = append(out, n.tok)
	}
	return out
}

func (s *Inkling2DSparkHybridShortlist) ActiveTokens() []int {
	out := make([]int, 0, s.Len())
	out = append(out, s.staticList...)
	for n := s.dynHead; n != nil; n = n.next {
		out = append(out, n.tok)
	}
	return out
}

func (s *Inkling2DSparkHybridShortlist) pushFront(n *shortlistDynNode) {
	n.prev = nil
	n.next = s.dynHead
	if s.dynHead != nil {
		s.dynHead.prev = n
	} else {
		s.dynTail = n
	}
	s.dynHead = n
}

func (s *Inkling2DSparkHybridShortlist) moveToFront(n *shortlistDynNode) {
	if s.dynHead == n {
		return
	}
	if n.prev != nil {
		n.prev.next = n.next
	}
	if n.next != nil {
		n.next.prev = n.prev
	} else {
		s.dynTail = n.prev
	}
	s.pushFront(n)
}

func (s *Inkling2DSparkHybridShortlist) popBack() *shortlistDynNode {
	n := s.dynTail
	if n == nil {
		return nil
	}
	if n.prev != nil {
		n.prev.next = nil
	} else {
		s.dynHead = nil
	}
	s.dynTail = n.prev
	n.prev = nil
	n.next = nil
	return n
}

func f32ToBF16(f float32) uint16 {
	bits := math.Float32bits(f)
	if (bits & 0x7fffffff) > 0x7f800000 {
		return uint16(bits>>16) | 0x0040
	}
	lsb := (bits >> 16) & 1
	return uint16((bits + 0x7fff + lsb) >> 16)
}

type Inkling2DSparkQ4LMHead struct {
	rows       int
	cols       int
	rowQ4Bytes int
	numGroups  int
	q4         []byte
	scales     []float32
	bf16       []uint16
}

func NewInkling2DSparkQ4LMHeadFromBF16(rows, cols int, bf16Raw []byte) (*Inkling2DSparkQ4LMHead, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("inkling2 dspark q4 head: invalid shape %dx%d", rows, cols)
	}
	if len(bf16Raw) < 2*rows*cols {
		return nil, fmt.Errorf("inkling2 dspark q4 head: bf16 payload %d bytes, want at least %d", len(bf16Raw), 2*rows*cols)
	}
	return NewInkling2DSparkQ4LMHeadFromRows(rows, cols, func(r int, dst []float32) {
		row := bf16Raw[2*r*cols : 2*(r+1)*cols]
		for c := 0; c < cols; c++ {
			dst[c] = bf16ToF32(binary.LittleEndian.Uint16(row[2*c:]))
		}
	})
}

func NewInkling2DSparkQ4LMHeadFromRows(rows, cols int, rowFn func(row int, dst []float32)) (*Inkling2DSparkQ4LMHead, error) {
	if rows <= 0 || cols <= 0 || rowFn == nil {
		return nil, fmt.Errorf("inkling2 dspark q4 head: invalid shape %dx%d or nil rowFn", rows, cols)
	}
	rowQ4Bytes := (cols + 1) / 2
	numGroups := (cols + inkling2DSparkQ4GroupSize - 1) / inkling2DSparkQ4GroupSize
	h := &Inkling2DSparkQ4LMHead{
		rows:       rows,
		cols:       cols,
		rowQ4Bytes: rowQ4Bytes,
		numGroups:  numGroups,
		q4:         make([]byte, rows*rowQ4Bytes),
		scales:     make([]float32, rows*numGroups),
		bf16:       make([]uint16, rows*cols),
	}
	buf := make([]float32, cols)
	for r := 0; r < rows; r++ {
		rowFn(r, buf)
		bfRow := h.bf16[r*cols : (r+1)*cols]
		for c := 0; c < cols; c++ {
			u := f32ToBF16(buf[c])
			bfRow[c] = u
			buf[c] = bf16ToF32(u)
		}
		q4Row := h.q4[r*rowQ4Bytes : (r+1)*rowQ4Bytes]
		scRow := h.scales[r*numGroups : (r+1)*numGroups]
		for g := 0; g < numGroups; g++ {
			start := g * inkling2DSparkQ4GroupSize
			end := start + inkling2DSparkQ4GroupSize
			if end > cols {
				end = cols
			}
			var maxAbs float32
			for c := start; c < end; c++ {
				if v := float32(math.Abs(float64(buf[c]))); v > maxAbs {
					maxAbs = v
				}
			}
			scale := maxAbs / 7.0
			scRow[g] = scale
			var invScale float32
			if scale > 0 {
				invScale = 1.0 / scale
			}
			for c := start; c < end; c++ {
				q := 0
				if invScale > 0 {
					q = int(math.Round(float64(buf[c] * invScale)))
					if q < -7 {
						q = -7
					} else if q > 7 {
						q = 7
					}
				}
				nib := byte(q + 8)
				if c&1 == 0 {
					q4Row[c>>1] = (q4Row[c>>1] & 0xF0) | (nib & 0x0F)
				} else {
					q4Row[c>>1] = (q4Row[c>>1] & 0x0F) | ((nib & 0x0F) << 4)
				}
			}
		}
	}
	return h, nil
}

func (h *Inkling2DSparkQ4LMHead) Rows() int { return h.rows }
func (h *Inkling2DSparkQ4LMHead) Cols() int { return h.cols }

func (h *Inkling2DSparkQ4LMHead) DotQ4Indexed(row int, activeIdx []int, activeVal []float32) float32 {
	q4Row := h.q4[row*h.rowQ4Bytes : (row+1)*h.rowQ4Bytes]
	scRow := h.scales[row*h.numGroups : (row+1)*h.numGroups]
	var sum float32
	for i, c := range activeIdx {
		packed := q4Row[c>>1]
		nib := int((packed>>uint((c&1)*4))&0x0F) - 8
		sum += float32(nib) * scRow[c>>5] * activeVal[i]
	}
	return sum
}

func (h *Inkling2DSparkQ4LMHead) DotBF16Exact(row int, x []float32) float32 {
	bfRow := h.bf16[row*h.cols : (row+1)*h.cols]
	var sum float32
	for c, xv := range x {
		sum += bf16ToF32(bfRow[c]) * xv
	}
	return sum
}

func (h *Inkling2DSparkQ4LMHead) ScoreFullVocabExact(x []float32) (int, float32) {
	bestTok := 0
	bestScore := float32(math.Inf(-1))
	for r := 0; r < h.rows; r++ {
		s := h.DotBF16Exact(r, x)
		if s > bestScore {
			bestScore = s
			bestTok = r
		}
	}
	return bestTok, bestScore
}

type Inkling2DSparkScoredToken struct {
	Token int
	Score float32
}

type Inkling2DSparkDraftScoreResult struct {
	BestToken      int
	BestScore      float32
	ActiveChannels int
	ShortlistLen   int
	RescoredCount  int
	BandwidthRatio float64
	FallbackUsed   bool
}

type Inkling2DSparkTargetScoreResult struct {
	Token        int
	Score        float32
	InShortlist  bool
	FallbackUsed bool
}

type Inkling2DSparkDraftScorer struct {
	Shortlist      *Inkling2DSparkHybridShortlist
	Head           *Inkling2DSparkQ4LMHead
	RescoreTopK    int
	ChannelDivisor int
}

func NewInkling2DSparkDraftScorer(shortlist *Inkling2DSparkHybridShortlist, head *Inkling2DSparkQ4LMHead, rescoreTopK int) (*Inkling2DSparkDraftScorer, error) {
	if shortlist == nil || head == nil {
		return nil, fmt.Errorf("inkling2 dspark scorer: shortlist and head are required")
	}
	if shortlist.FullVocab() > head.Rows() {
		return nil, fmt.Errorf("inkling2 dspark scorer: shortlist vocab %d exceeds head rows %d", shortlist.FullVocab(), head.Rows())
	}
	if rescoreTopK <= 0 {
		rescoreTopK = Inkling2DSparkDefaultRescoreTopK
	}
	return &Inkling2DSparkDraftScorer{
		Shortlist:      shortlist,
		Head:           head,
		RescoreTopK:    rescoreTopK,
		ChannelDivisor: 4,
	}, nil
}

func (sc *Inkling2DSparkDraftScorer) SelectActiveChannels(x []float32) ([]int, []float32) {
	div := sc.ChannelDivisor
	if div <= 0 {
		div = 4
	}
	k := len(x) / div
	if k < 1 {
		k = 1
	}
	if k > len(x) {
		k = len(x)
	}
	idx := make([]int, len(x))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		ai := math.Abs(float64(x[idx[i]]))
		aj := math.Abs(float64(x[idx[j]]))
		if ai != aj {
			return ai > aj
		}
		return idx[i] < idx[j]
	})
	activeIdx := idx[:k]
	activeVal := make([]float32, k)
	for i, c := range activeIdx {
		activeVal[i] = x[c]
	}
	return activeIdx, activeVal
}

func (sc *Inkling2DSparkDraftScorer) FirstPassQ4(x []float32) ([]Inkling2DSparkScoredToken, int) {
	activeIdx, activeVal := sc.SelectActiveChannels(x)
	tokens := sc.Shortlist.ActiveTokens()
	if len(tokens) == 0 {
		return nil, len(activeIdx)
	}
	scored := make([]Inkling2DSparkScoredToken, len(tokens))
	for i, tok := range tokens {
		scored[i] = Inkling2DSparkScoredToken{
			Token: tok,
			Score: sc.Head.DotQ4Indexed(tok, activeIdx, activeVal),
		}
	}
	sort.Slice(scored, func(i, j int) bool {
		if scored[i].Score != scored[j].Score {
			return scored[i].Score > scored[j].Score
		}
		return scored[i].Token < scored[j].Token
	})
	topK := sc.RescoreTopK
	if topK <= 0 {
		topK = Inkling2DSparkDefaultRescoreTopK
	}
	if topK > len(scored) {
		topK = len(scored)
	}
	return scored[:topK], len(activeIdx)
}

func (sc *Inkling2DSparkDraftScorer) RescoreBF16(x []float32, candidates []Inkling2DSparkScoredToken) (int, float32) {
	bestTok := -1
	bestScore := float32(math.Inf(-1))
	for _, cand := range candidates {
		s := sc.Head.DotBF16Exact(cand.Token, x)
		if s > bestScore || (s == bestScore && (bestTok < 0 || cand.Token < bestTok)) {
			bestScore = s
			bestTok = cand.Token
		}
	}
	return bestTok, bestScore
}

func (sc *Inkling2DSparkDraftScorer) ScoreDraft(x []float32) (Inkling2DSparkDraftScoreResult, error) {
	if len(x) != sc.Head.Cols() {
		return Inkling2DSparkDraftScoreResult{}, fmt.Errorf("inkling2 dspark scorer: hidden dim %d, want %d", len(x), sc.Head.Cols())
	}
	if sc.Shortlist.Len() == 0 {
		tok, score := sc.Head.ScoreFullVocabExact(x)
		return Inkling2DSparkDraftScoreResult{
			BestToken:      tok,
			BestScore:      score,
			ActiveChannels: len(x),
			ShortlistLen:   0,
			RescoredCount:  sc.Head.Rows(),
			BandwidthRatio: sc.Shortlist.BandwidthRatio(),
			FallbackUsed:   true,
		}, nil
	}
	candidates, activeChannels := sc.FirstPassQ4(x)
	bestTok, bestScore := sc.RescoreBF16(x, candidates)
	return Inkling2DSparkDraftScoreResult{
		BestToken:      bestTok,
		BestScore:      bestScore,
		ActiveChannels: activeChannels,
		ShortlistLen:   sc.Shortlist.Len(),
		RescoredCount:  len(candidates),
		BandwidthRatio: sc.Shortlist.BandwidthRatio(),
		FallbackUsed:   false,
	}, nil
}

func (sc *Inkling2DSparkDraftScorer) ScoreTargetWithFallback(x []float32, targetToken int, observeOnFallback bool) (Inkling2DSparkTargetScoreResult, error) {
	if len(x) != sc.Head.Cols() {
		return Inkling2DSparkTargetScoreResult{}, fmt.Errorf("inkling2 dspark scorer: hidden dim %d, want %d", len(x), sc.Head.Cols())
	}
	if targetToken < 0 || targetToken >= sc.Shortlist.FullVocab() {
		return Inkling2DSparkTargetScoreResult{}, fmt.Errorf("inkling2 dspark scorer: target token %d out of range [0, %d)", targetToken, sc.Shortlist.FullVocab())
	}
	inShortlist := sc.Shortlist.Contains(targetToken)
	score := sc.Head.DotBF16Exact(targetToken, x)
	if !inShortlist && observeOnFallback {
		sc.Shortlist.Observe(targetToken)
	}
	return Inkling2DSparkTargetScoreResult{
		Token:        targetToken,
		Score:        score,
		InShortlist:  inShortlist,
		FallbackUsed: !inShortlist,
	}, nil
}
