package model

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/qwen4exp"
)

const (
	Qwen4MoeMTPDefaultArtifact = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
	DecodeModeRaw              = qwen4exp.DecodeModeRaw
	DecodeModeLosslessSpec     = qwen4exp.DecodeModeLosslessSpec
)

func Qwen4MoeTokenSequenceSHA256(tokens []int) string {
	h := sha256.New()
	var buf [8]byte
	for _, tok := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(int64(tok)))
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func Qwen4MoeGreedyArgmax(logits []float32) int {
	if len(logits) == 0 {
		return 0
	}
	bestIdx := -1
	bestVal := float32(math.Inf(-1))
	for i, v := range logits {
		if math.IsNaN(float64(v)) {
			continue
		}
		if bestIdx == -1 || v > bestVal {
			bestIdx = i
			bestVal = v
		}
	}
	if bestIdx == -1 {
		return 0
	}
	return bestIdx
}

type Qwen4MoeSpecConfig struct {
	Mode          string
	DraftK        int
	MinDraftK     int
	MaxDraftK     int
	MinNgram      int
	MaxNgram      int
	AdaptiveDepth bool
	MinAcceptRate float64
	EOSTokenID    int
	StopTokens    []int
}

func DefaultQwen4MoeSpecConfig(hasMTPLayer0 bool) Qwen4MoeSpecConfig {
	mode := qwen4exp.DraftStrategyPromptLookup
	if hasMTPLayer0 {
		mode = qwen4exp.DraftStrategyHybridOrLookup
	}
	return Qwen4MoeSpecConfig{
		Mode:          mode,
		DraftK:        4,
		MinDraftK:     4,
		MaxDraftK:     12,
		MinNgram:      2,
		MaxNgram:      4,
		AdaptiveDepth: true,
		EOSTokenID:    -1,
	}
}

type Qwen4MoeSpecDraft struct {
	Tokens      []int
	Source      string
	MatchN      int
	DraftTimeNS uint64
}

type Qwen4MoeSpecVerifyResult struct {
	DecodeMode      string
	DraftTokens     []int
	Accepted        []int
	BonusToken      int
	Emitted         []int
	AcceptedCount   int
	RejectedCount   int
	NextLogits      []float32
	RolledBack      bool
	VerifyTimeNS    uint64
	RollbackTimeNS  uint64
	VerifiedTokens  int
	TargetBatchSize int
}

type Qwen4MoeSpecDecoder struct {
	cpu          *Qwen4MoeSession
	gpu          *qwen4MoeGPUSession
	head         *Qwen4MoeMTPHead
	ngram        *Qwen4MoeNGramIndex
	cfg          Qwen4MoeSpecConfig
	stopSet      map[int]struct{}
	vocabSize    int
	stats        Qwen4MoeSpecStats
	devSnap      *qwen4GPUSpecDevSnap
	specGDNCache *qwen4GPUSpecGDNCache
}

func (d *Qwen4MoeSpecDecoder) Close() {
	if d == nil {
		return
	}
	if d.devSnap != nil {
		d.devSnap.free()
		d.devSnap = nil
	}
	if d.specGDNCache != nil {
		d.specGDNCache.free()
		d.specGDNCache = nil
	}
}

func normalizeSpecConfig(cfg Qwen4MoeSpecConfig, hasMTP bool) Qwen4MoeSpecConfig {
	if cfg.Mode == "" {
		if hasMTP {
			cfg.Mode = qwen4exp.DraftStrategyHybridOrLookup
		} else {
			cfg.Mode = qwen4exp.DraftStrategyPromptLookup
		}
	}
	if cfg.DraftK <= 0 {
		cfg.DraftK = 4
	}
	if cfg.MinDraftK <= 0 {
		cfg.MinDraftK = 1
	}
	if cfg.MinDraftK > cfg.DraftK {
		cfg.MinDraftK = cfg.DraftK
	}
	if cfg.MaxDraftK < cfg.DraftK {
		cfg.MaxDraftK = cfg.DraftK
	}
	if cfg.MinNgram <= 0 {
		cfg.MinNgram = 2
	}
	if cfg.MaxNgram < cfg.MinNgram {
		cfg.MaxNgram = 4
	}
	return cfg
}

func buildStopSet(cfg Qwen4MoeSpecConfig) map[int]struct{} {
	m := make(map[int]struct{}, len(cfg.StopTokens)+1)
	if cfg.EOSTokenID >= 0 {
		m[cfg.EOSTokenID] = struct{}{}
	}
	for _, t := range cfg.StopTokens {
		if t >= 0 {
			m[t] = struct{}{}
		}
	}
	return m
}

func NewQwen4MoeSpecDecoder(sess *Qwen4MoeSession, head *Qwen4MoeMTPHead, cfg Qwen4MoeSpecConfig) *Qwen4MoeSpecDecoder {
	vocab := 0
	if sess != nil && sess.Params != nil {
		vocab = sess.Params.VocabSize
		if head != nil {
			if head.EmbedLookup == nil {
				head.EmbedLookup = sess.lookupEmbed
			}
			if head.LMHead == nil {
				head.LMHead = sess.projectLMHead
			}
		}
	}
	nc := normalizeSpecConfig(cfg, head != nil)
	return &Qwen4MoeSpecDecoder{
		cpu:       sess,
		head:      head,
		ngram:     NewQwen4MoeNGramIndex(nc.MinNgram, nc.MaxNgram),
		cfg:       nc,
		stopSet:   buildStopSet(nc),
		vocabSize: vocab,
		stats: Qwen4MoeSpecStats{
			DecodeMode:    DecodeModeLosslessSpec,
			CurrentDraftK: nc.DraftK,
		},
	}
}

func NewQwen4MoeGPUSpecDecoder(gpu *qwen4MoeGPUSession, head *Qwen4MoeMTPHead, cfg Qwen4MoeSpecConfig) *Qwen4MoeSpecDecoder {
	vocab := 0
	if gpu != nil && gpu.params != nil {
		vocab = gpu.params.VocabSize
		if head != nil {
			if head.EmbedLookup == nil {
				head.EmbedLookup = func(tok int) []float32 {
					if gpu.params.EmbedLookup != nil {
						return gpu.params.EmbedLookup(tok)
					}
					if tok >= 0 && (tok+1)*gpu.hidden <= len(gpu.params.Embed) {
						return gpu.params.Embed[tok*gpu.hidden : (tok+1)*gpu.hidden]
					}
					return nil
				}
			}
			if head.LMHead == nil {
				head.LMHead = gpu.projectLMHeadHost
			}
			if head.LMHeadArgmax == nil {
				head.LMHeadArgmax = gpu.projectLMHeadArgmax
			}
		}
	}
	nc := normalizeSpecConfig(cfg, head != nil)
	return &Qwen4MoeSpecDecoder{
		gpu:       gpu,
		head:      head,
		ngram:     NewQwen4MoeNGramIndex(nc.MinNgram, nc.MaxNgram),
		cfg:       nc,
		stopSet:   buildStopSet(nc),
		vocabSize: vocab,
		stats: Qwen4MoeSpecStats{
			DecodeMode:    DecodeModeLosslessSpec,
			CurrentDraftK: nc.DraftK,
		},
	}
}

func applyQwen4SpecDraftK(cfg *Qwen4MoeSpecConfig, pol Qwen4LivePolicy) {
	if pol.SpecDraftK > 0 {
		cfg.DraftK = pol.SpecDraftK
		if cfg.MaxDraftK < pol.SpecDraftK {
			cfg.MaxDraftK = pol.SpecDraftK
		}
	} else if rawK := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_SPEC_DRAFT_K")); rawK != "" {
		if k, err := strconv.Atoi(rawK); err == nil && k >= 1 && k <= 16 {
			cfg.DraftK = k
			if cfg.MaxDraftK < k {
				cfg.MaxDraftK = k
			}
		}
	}
}

func Qwen4MoeSpecConfigForSelector(selector string, hasMTP bool) (Qwen4MoeSpecConfig, bool) {
	pol := LiveQwen4Policy()
	if pol.SpecDecodeMode != "" || strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_SPEC_DECODE")) != "" {
		return Qwen4MoeSpecConfigFromEnv(hasMTP)
	}
	hasMTPEffective := hasMTP || strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_MTP_SIDECAR")) != ""
	switch strings.ToLower(strings.TrimSpace(selector)) {
	case "mtp":
		if !hasMTPEffective {
			return Qwen4MoeSpecConfig{}, false
		}
		cfg := DefaultQwen4MoeSpecConfig(true)
		cfg.Mode = qwen4exp.DraftStrategyHybridMTP
		cfg.MinAcceptRate = pol.SpecMinAcceptRate
		applyQwen4SpecDraftK(&cfg, pol)
		return cfg, true
	case "ngram":
		cfg := DefaultQwen4MoeSpecConfig(false)
		cfg.Mode = qwen4exp.DraftStrategyNGram
		cfg.MinAcceptRate = pol.SpecMinAcceptRate
		applyQwen4SpecDraftK(&cfg, pol)
		return cfg, true
	default:
		return Qwen4MoeSpecConfig{}, false
	}
}

func Qwen4MoeSpecConfigFromEnv(hasMTPLayer0 bool) (Qwen4MoeSpecConfig, bool) {
	pol := LiveQwen4Policy()
	hasMTP := hasMTPLayer0 || strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_MTP_SIDECAR")) != ""
	cfg := DefaultQwen4MoeSpecConfig(hasMTP)
	cfg.MinAcceptRate = pol.SpecMinAcceptRate

	if pol.SpecDecodeMode != "" {
		switch pol.SpecDecodeMode {
		case "off":
			return Qwen4MoeSpecConfig{}, false
		case "lookup":
			cfg.Mode = qwen4exp.DraftStrategyPromptLookup
			cfg.MinNgram = 4
		case "adaptive_lookup":
			cfg.Mode = qwen4exp.DraftStrategyPromptLookup
			cfg.AdaptiveDepth = true
			cfg.MinNgram = 4
		case "mtp":
			cfg.Mode = qwen4exp.DraftStrategyHybridMTP
		case "hybrid":
			cfg.Mode = qwen4exp.DraftStrategyHybridOrLookup
		default:
			return Qwen4MoeSpecConfig{}, false
		}
	} else {
		raw := strings.ToLower(strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_SPEC_DECODE")))
		switch raw {
		case "", "0", "off", "false", "no":
			return Qwen4MoeSpecConfig{}, false
		case "1", "on", "true", "yes", "auto", "hybrid", "hybrid_or_lookup":
			cfg.Mode = qwen4exp.DraftStrategyHybridOrLookup
		case "mtp", "hybrid_mtp":
			cfg.Mode = qwen4exp.DraftStrategyHybridMTP
		case "lookup", "suffix", "prompt_lookup", "adaptive_lookup":
			cfg.Mode = qwen4exp.DraftStrategyPromptLookup
		case "ngram":
			cfg.Mode = qwen4exp.DraftStrategyNGram
		default:
			return Qwen4MoeSpecConfig{}, false
		}
	}

	applyQwen4SpecDraftK(&cfg, pol)
	return cfg, true
}

const (
	qwen4SpecCircuitBreakerMinRounds      = 4
	qwen4SpecCircuitBreakerMaxConsecZeros = 1
)

func ShouldThrottleQwen4SpecDraft(stats Qwen4MoeSpecStats, minAcceptRate float64, minRounds int) bool {
	if minAcceptRate <= 0 {
		return false
	}
	if stats.ConsecutiveZeroAccept >= qwen4SpecCircuitBreakerMaxConsecZeros {
		return true
	}
	if minRounds <= 0 {
		minRounds = qwen4SpecCircuitBreakerMinRounds
	}
	draftedRounds := stats.DraftedRounds
	if draftedRounds <= 0 {
		draftedRounds = stats.Rounds
	}
	if draftedRounds < minRounds || stats.TotalDrafted <= 0 {
		return false
	}
	rate := stats.AcceptanceEMA
	if rate <= 0 {
		rate = stats.AcceptanceRate()
	}
	return rate < minAcceptRate
}

func (d *Qwen4MoeSpecDecoder) ShouldThrottleDraft() bool {
	if d == nil {
		return false
	}
	threshold := d.cfg.MinAcceptRate
	if threshold <= 0 {
		threshold = LiveQwen4Policy().SpecMinAcceptRate
	}
	if threshold <= 0 {
		return false
	}
	return ShouldThrottleQwen4SpecDraft(d.stats, threshold, qwen4SpecCircuitBreakerMinRounds)
}

func (h *Qwen4MoeMTPHead) cloneForSession(embedLookup func(int) []float32, lmHead func([]float32) []float32) *Qwen4MoeMTPHead {
	if h == nil {
		return nil
	}
	cp := *h
	cp.MTPQSA = NewQwen4MoeQSALayerState()
	if embedLookup != nil {
		cp.EmbedLookup = embedLookup
	}
	if lmHead != nil {
		cp.LMHead = lmHead
	}
	return &cp
}

func (m *Model) HasQwen4MTPHead() bool {
	if m == nil {
		return false
	}
	return HasQwen4MoeMTPLayer0(m) || m.resolveQwen4MTPSidecarPath() != ""
}

func (m *Model) resolveQwen4MTPSidecarPath() string {
	if p := strings.TrimSpace(os.Getenv("TRANTOR_QWEN4_MTP_SIDECAR")); p != "" {
		return p
	}
	if m == nil {
		return ""
	}
	if f, ok := m.qwen4PLECloser.(*os.File); ok && f != nil {
		cand := filepath.Join(filepath.Dir(f.Name()), Qwen4MoeMTPDefaultArtifact)
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand
		}
	}
	if m.sourceDir != "" {
		cand := filepath.Join(m.sourceDir, Qwen4MoeMTPDefaultArtifact)
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand
		}
	}
	return ""
}

func (m *Model) ensureQwen4MTPHead(sidecarPath string) *Qwen4MoeMTPHead {
	if m == nil {
		return nil
	}
	qwen4Mu := m.qwen4ExpertLock()
	qwen4Mu.Lock()
	defer qwen4Mu.Unlock()
	if m.qwen4MTPHead != nil && m.qwen4MTPPath == sidecarPath {
		return m.qwen4MTPHead
	}
	var head *Qwen4MoeMTPHead
	if sidecarPath != "" {
		h, err := LoadQwen4MoeMTPSidecarGGUF(sidecarPath, m.Cfg, nil, nil)
		if err != nil {
			log.Printf("qwen4_mtp_sidecar: failed to load %s: %v", sidecarPath, err)
		} else {
			head = h
			log.Printf("qwen4_mtp_sidecar: loaded %s path=%s moe=%v", head.SidecarPath, head.ForwardPath, head.Params != nil && head.Params.Layer.MoE != nil)
		}
	}
	if head == nil {
		if h, ok := LoadQwen4MoeMTPParams(m, nil); ok {
			head = h
		}
	}
	if head != nil {
		m.qwen4MTPHead = head
		m.qwen4MTPPath = sidecarPath
	}
	return head
}

func NewSessionQwen4MoeSpecDecoder(s *Session, cfg Qwen4MoeSpecConfig) (*Qwen4MoeSpecDecoder, error) {
	if s == nil || s.M == nil {
		return nil, fmt.Errorf("qwen4moe spec: nil session")
	}
	if !s.M.Cfg.IsQwen4Family() {
		return nil, fmt.Errorf("qwen4moe spec: model is not Qwen4 family")
	}
	var baseHead *Qwen4MoeMTPHead
	if cfg.Mode != qwen4exp.DraftStrategyPromptLookup && cfg.Mode != qwen4exp.DraftStrategyNGram {
		sidecarPath := s.M.resolveQwen4MTPSidecarPath()
		baseHead = s.M.ensureQwen4MTPHead(sidecarPath)
	}
	if gpu := s.tryInitQwen4MoeGPUSession(); gpu != nil {
		var head *Qwen4MoeMTPHead
		if baseHead != nil {
			embedFn := func(tok int) []float32 {
				if gpu.params.EmbedLookup != nil {
					return gpu.params.EmbedLookup(tok)
				}
				if tok >= 0 && (tok+1)*gpu.hidden <= len(gpu.params.Embed) {
					return gpu.params.Embed[tok*gpu.hidden : (tok+1)*gpu.hidden]
				}
				return nil
			}
			head = baseHead.cloneForSession(embedFn, gpu.projectLMHeadHost)
			head.LMHeadArgmax = gpu.projectLMHeadArgmax
		}
		return NewQwen4MoeGPUSpecDecoder(gpu, head, cfg), nil
	}
	sess := s.ensureQwen4MoeSession()
	var head *Qwen4MoeMTPHead
	if baseHead != nil {
		head = baseHead.cloneForSession(sess.lookupEmbed, sess.projectLMHead)
	}
	return NewQwen4MoeSpecDecoder(sess, head, cfg), nil
}

func (d *Qwen4MoeSpecDecoder) Stats() Qwen4MoeSpecStats {
	if d == nil {
		return Qwen4MoeSpecStats{}
	}
	return d.stats
}

func (s *Session) SetQwen4SpecStats(st Qwen4MoeSpecStats) {
	if s == nil {
		return
	}
	cp := st
	s.qwen4SpecStats = &cp
}

func (s *Session) LastQwen4SpecStats() (Qwen4MoeSpecStats, bool) {
	if s == nil || s.qwen4SpecStats == nil {
		return Qwen4MoeSpecStats{}, false
	}
	return *s.qwen4SpecStats, true
}

func (d *Qwen4MoeSpecDecoder) ObservePrompt(tokens []int) {
	if d != nil && d.ngram != nil {
		d.ngram.Observe(tokens)
	}
}

func (d *Qwen4MoeSpecDecoder) ObserveCommitted(tokens []int) {
	if d != nil && d.ngram != nil {
		d.ngram.Observe(tokens)
	}
}

func (d *Qwen4MoeSpecDecoder) currentStateAndPos() ([]float32, MRoPEAxisPosition) {
	if d.cpu != nil {
		pos := MRoPEAxisPosition{}
		if d.cpu.Cursor != nil {
			pos = d.cpu.Cursor.Current
		}
		return d.cpu.LastH, pos
	}
	if d.gpu != nil {
		pos := MRoPEAxisPosition{}
		if d.gpu.cursor != nil {
			pos = d.gpu.cursor.Current
		}
		if d.gpu.dStreams.Shape != nil {
			return d.gpu.be.Read(d.gpu.dStreams), pos
		}
		return nil, pos
	}
	return nil, MRoPEAxisPosition{}
}

func (d *Qwen4MoeSpecDecoder) filterValidTokens(toks []int) []int {
	if len(toks) == 0 {
		return nil
	}
	out := make([]int, 0, len(toks))
	for _, tok := range toks {
		if tok < 0 || (d.vocabSize > 0 && tok >= d.vocabSize) {
			break
		}
		out = append(out, tok)
	}
	return out
}

func (d *Qwen4MoeSpecDecoder) DraftSpeculative(history []int, maxK int) Qwen4MoeSpecDraft {
	start := time.Now()
	if d == nil || maxK <= 0 || len(history) == 0 {
		return Qwen4MoeSpecDraft{DraftTimeNS: uint64(time.Since(start).Nanoseconds())}
	}
	if d.ShouldThrottleDraft() {
		d.stats.CurrentDraftK = 0
		return Qwen4MoeSpecDraft{DraftTimeNS: uint64(time.Since(start).Nanoseconds())}
	}
	var draft []int
	var source string
	var matchN int

	tryMTP := func() {
		if d.head == nil || len(history) == 0 {
			return
		}
		prevState, pos := d.currentStateAndPos()
		if len(prevState) == 0 {
			return
		}
		toks, err := d.head.DraftTokens(prevState, history[len(history)-1], pos, maxK, d.stopSet)
		if err != nil {
			log.Printf("qwen4_mtp_draft: error=%v", err)
		} else if len(toks) > 0 {
			draft = d.filterValidTokens(toks)
			source = qwen4exp.DraftStrategyHybridMTP
		}
	}
	tryLookup := func() {
		toks, n := d.ngram.DraftPromptLookup(history, maxK, d.stopSet)
		toks = d.filterValidTokens(toks)
		if len(toks) > 0 {
			draft = toks
			source = qwen4exp.DraftStrategyPromptLookup
			matchN = n
		}
	}
	tryNGram := func() {
		toks, n := d.ngram.DraftNGramContinuation(history, maxK, d.stopSet)
		toks = d.filterValidTokens(toks)
		if len(toks) > 0 {
			draft = toks
			source = qwen4exp.DraftStrategyNGram
			matchN = n
		}
	}

	switch d.cfg.Mode {
	case qwen4exp.DraftStrategyHybridMTP:
		tryMTP()
	case qwen4exp.DraftStrategyPromptLookup:
		tryLookup()
		if len(draft) == 0 {
			tryNGram()
		}
	case qwen4exp.DraftStrategyNGram:
		tryNGram()
	default:
		tryMTP()
		if len(draft) == 0 {
			tryLookup()
		}
		if len(draft) == 0 {
			tryNGram()
		}
	}
	return Qwen4MoeSpecDraft{
		Tokens:      draft,
		Source:      source,
		MatchN:      matchN,
		DraftTimeNS: uint64(time.Since(start).Nanoseconds()),
	}
}

func (d *Qwen4MoeSpecDecoder) GenerateGreedy(prompt []int, maxNewTokens int) ([]int, Qwen4MoeSpecStats, error) {
	if d == nil || (d.cpu == nil && d.gpu == nil) {
		return nil, Qwen4MoeSpecStats{}, fmt.Errorf("qwen4moe spec: nil session")
	}
	defer d.Close()
	if len(prompt) == 0 {
		return nil, d.stats, fmt.Errorf("qwen4moe spec: empty prompt")
	}
	if maxNewTokens <= 0 {
		return nil, d.stats, nil
	}
	d.ObservePrompt(prompt)
	var firstLogits []float32
	if d.gpu != nil {
		for i, tok := range prompt {
			logits, err := d.gpu.stepToken(tok, i == len(prompt)-1)
			if err != nil {
				return nil, d.stats, err
			}
			firstLogits = logits
		}
	} else {
		for _, tok := range prompt {
			logits, err := d.cpu.StepNextTextToken(tok)
			if err != nil {
				return nil, d.stats, err
			}
			firstLogits = logits
		}
	}
	firstTok := Qwen4MoeGreedyArgmax(firstLogits)
	generated := make([]int, 0, maxNewTokens)
	generated = append(generated, firstTok)
	d.ObserveCommitted([]int{firstTok})
	if _, stop := d.stopSet[firstTok]; stop || len(generated) >= maxNewTokens {
		return generated, d.stats, nil
	}
	history := make([]int, 0, len(prompt)+maxNewTokens)
	history = append(history, prompt...)
	history = append(history, firstTok)

	for len(generated) < maxNewTokens {
		seed := generated[len(generated)-1]
		rem := maxNewTokens - len(generated)
		res, err := d.StepSpeculative(seed, history, rem)
		if err != nil {
			return generated, d.stats, err
		}
		stopped := false
		for _, tok := range res.Emitted {
			generated = append(generated, tok)
			history = append(history, tok)
			d.ObserveCommitted([]int{tok})
			if _, stop := d.stopSet[tok]; stop || len(generated) >= maxNewTokens {
				stopped = true
				break
			}
		}
		if stopped {
			break
		}
	}
	return generated, d.stats, nil
}

type Qwen4MoeSpecSessionAdapter struct {
	dec      *Qwen4MoeSpecDecoder
	cpuSnaps map[int]*Qwen4MoeSessionSnapshot
	gpuSnaps map[int]*qwen4GPUSessionSnapshot
	curPos   int
}

func NewQwen4MoeSpecSessionAdapter(dec *Qwen4MoeSpecDecoder, prefixLen int) *Qwen4MoeSpecSessionAdapter {
	a := &Qwen4MoeSpecSessionAdapter{
		dec:      dec,
		cpuSnaps: make(map[int]*Qwen4MoeSessionSnapshot, 16),
		gpuSnaps: make(map[int]*qwen4GPUSessionSnapshot, 16),
		curPos:   prefixLen,
	}
	a.recordSnap(prefixLen)
	return a
}

func (a *Qwen4MoeSpecSessionAdapter) recordSnap(pos int) {
	if a == nil || a.dec == nil {
		return
	}
	if a.dec.cpu != nil {
		a.cpuSnaps[pos] = a.dec.cpu.SnapshotState()
	}
	if a.dec.gpu != nil {
		a.gpuSnaps[pos] = a.dec.gpu.snapshotSpecState()
	}
}

func (a *Qwen4MoeSpecSessionAdapter) Draft(_ context.Context, prefix []int, k int) ([]int, error) {
	if a == nil || a.dec == nil {
		return nil, fmt.Errorf("qwen4moe spec adapter: nil decoder")
	}
	a.dec.ObservePrompt(prefix)
	return a.dec.DraftSpeculative(prefix, k).Tokens, nil
}

func (a *Qwen4MoeSpecSessionAdapter) EvalLogits(_ context.Context, prefix []int, draft []int) ([][]float32, error) {
	if a == nil || a.dec == nil || len(prefix) == 0 {
		return nil, fmt.Errorf("qwen4moe spec adapter: invalid state")
	}
	seed := prefix[len(prefix)-1]
	tokens := make([]int, 1+len(draft))
	tokens[0] = seed
	copy(tokens[1:], draft)
	logits := make([][]float32, len(tokens))
	for i, tok := range tokens {
		var l []float32
		var err error
		if a.dec.gpu != nil {
			l, err = a.dec.gpu.stepToken(tok, true)
		} else {
			l, err = a.dec.cpu.StepNextTextToken(tok)
		}
		if err != nil {
			return nil, err
		}
		logits[i] = l
		a.curPos++
		a.recordSnap(a.curPos)
	}
	return logits, nil
}

func (a *Qwen4MoeSpecSessionAdapter) Rollback(pos int) error {
	if a == nil || a.dec == nil {
		return fmt.Errorf("qwen4moe spec adapter: nil decoder")
	}
	if a.dec.gpu != nil {
		snap, ok := a.gpuSnaps[pos]
		if !ok {
			return fmt.Errorf("qwen4moe spec adapter: no GPU snapshot at pos %d", pos)
		}
		if err := a.dec.gpu.rollbackSpecState(snap); err != nil {
			return err
		}
		a.curPos = pos
		return nil
	}
	snap, ok := a.cpuSnaps[pos]
	if !ok {
		return fmt.Errorf("qwen4moe spec adapter: no CPU snapshot at pos %d", pos)
	}
	if err := a.dec.cpu.RollbackState(snap); err != nil {
		return err
	}
	a.curPos = pos
	return nil
}
