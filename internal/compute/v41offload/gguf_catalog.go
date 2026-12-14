package v41offload

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unsafe"
)

type GGUFTensorType uint32

const (
	GGUFTensorF32     GGUFTensorType = 0
	GGUFTensorF16     GGUFTensorType = 1
	GGUFTensorQ4_0    GGUFTensorType = 2
	GGUFTensorQ4_1    GGUFTensorType = 3
	GGUFTensorQ5_0    GGUFTensorType = 6
	GGUFTensorQ5_1    GGUFTensorType = 7
	GGUFTensorQ8_0    GGUFTensorType = 8
	GGUFTensorQ2_K    GGUFTensorType = 10
	GGUFTensorQ3_K    GGUFTensorType = 11
	GGUFTensorQ4_K    GGUFTensorType = 12
	GGUFTensorQ5_K    GGUFTensorType = 13
	GGUFTensorQ6_K    GGUFTensorType = 14
	GGUFTensorIQ2_XXS GGUFTensorType = 16
	GGUFTensorIQ2_XS  GGUFTensorType = 17
	GGUFTensorIQ3_XXS GGUFTensorType = 18
	GGUFTensorIQ1_S   GGUFTensorType = 19
	GGUFTensorIQ4_NL  GGUFTensorType = 20
	GGUFTensorIQ3_S   GGUFTensorType = 21
	GGUFTensorIQ2_S   GGUFTensorType = 22
	GGUFTensorIQ4_XS  GGUFTensorType = 23
	GGUFTensorRawI8   GGUFTensorType = 24
	GGUFTensorIQ1_M   GGUFTensorType = 29
	GGUFTensorBF16    GGUFTensorType = 30
	GGUFTensorMXFP4   GGUFTensorType = 39
	GGUFTensorNVFP4   GGUFTensorType = 40
)

type BlockGeometry struct {
	BlockElements int64
	BlockBytes    int64
}

var ggufBlockGeometry = map[GGUFTensorType]BlockGeometry{
	GGUFTensorF32:     {1, 4},
	GGUFTensorF16:     {1, 2},
	GGUFTensorBF16:    {1, 2},
	GGUFTensorQ4_0:    {32, 18},
	GGUFTensorQ4_1:    {32, 20},
	GGUFTensorQ5_0:    {32, 22},
	GGUFTensorQ5_1:    {32, 24},
	GGUFTensorQ8_0:    {32, 34},
	GGUFTensorQ2_K:    {256, 84},
	GGUFTensorQ3_K:    {256, 110},
	GGUFTensorQ4_K:    {256, 144},
	GGUFTensorQ5_K:    {256, 176},
	GGUFTensorQ6_K:    {256, 210},
	GGUFTensorIQ2_XXS: {256, 66},
	GGUFTensorIQ2_XS:  {256, 74},
	GGUFTensorIQ3_XXS: {256, 98},
	GGUFTensorIQ1_S:   {256, 50},
	GGUFTensorIQ4_NL:  {32, 18},
	GGUFTensorIQ3_S:   {256, 110},
	GGUFTensorIQ2_S:   {256, 82},
	GGUFTensorIQ4_XS:  {256, 136},
	GGUFTensorRawI8:   {1, 1},
	GGUFTensorIQ1_M:   {256, 56},
	GGUFTensorMXFP4:   {32, 17},
	GGUFTensorNVFP4:   {64, 36},
}

func LookupBlockGeometry(t GGUFTensorType) (BlockGeometry, bool) {
	g, ok := ggufBlockGeometry[t]
	return g, ok
}

func (t GGUFTensorType) String() string {
	switch t {
	case GGUFTensorF32:
		return "F32"
	case GGUFTensorF16:
		return "F16"
	case GGUFTensorBF16:
		return "BF16"
	case GGUFTensorQ4_0:
		return "Q4_0"
	case GGUFTensorQ4_1:
		return "Q4_1"
	case GGUFTensorQ5_0:
		return "Q5_0"
	case GGUFTensorQ5_1:
		return "Q5_1"
	case GGUFTensorQ8_0:
		return "Q8_0"
	case GGUFTensorQ2_K:
		return "Q2_K"
	case GGUFTensorQ3_K:
		return "Q3_K"
	case GGUFTensorQ4_K:
		return "Q4_K"
	case GGUFTensorQ5_K:
		return "Q5_K"
	case GGUFTensorQ6_K:
		return "Q6_K"
	case GGUFTensorIQ2_XXS:
		return "IQ2_XXS"
	case GGUFTensorIQ2_XS:
		return "IQ2_XS"
	case GGUFTensorIQ3_XXS:
		return "IQ3_XXS"
	case GGUFTensorIQ1_S:
		return "IQ1_S"
	case GGUFTensorIQ4_NL:
		return "IQ4_NL"
	case GGUFTensorIQ3_S:
		return "IQ3_S"
	case GGUFTensorIQ2_S:
		return "IQ2_S"
	case GGUFTensorIQ4_XS:
		return "IQ4_XS"
	case GGUFTensorRawI8:
		return "RAW_I8"
	case GGUFTensorIQ1_M:
		return "IQ1_M"
	case GGUFTensorMXFP4:
		return "MXFP4"
	case GGUFTensorNVFP4:
		return "NVFP4"
	default:
		return fmt.Sprintf("GGUFTensorType(%d)", uint32(t))
	}
}

func QuantizedRowBytes(t GGUFTensorType, cols int64) (int64, error) {
	if cols <= 0 {
		return 0, fmt.Errorf("%w: non-positive cols=%d", ErrInvalidConfig, cols)
	}
	g, ok := LookupBlockGeometry(t)
	if !ok {
		return 0, fmt.Errorf("%w: %s", ErrUnsupportedDType, t)
	}
	if cols%g.BlockElements != 0 {
		return 0, fmt.Errorf("%w: cols=%d not divisible by block size %d for %s", ErrInvalidConfig, cols, g.BlockElements, t)
	}
	blocks := cols / g.BlockElements
	if blocks > math.MaxInt64/g.BlockBytes {
		return 0, fmt.Errorf("%w: row byte overflow for %s cols=%d", ErrInvalidConfig, t, cols)
	}
	return blocks * g.BlockBytes, nil
}

type DirectSliceSpan struct {
	ShardIdx      uint16
	ShardPath     string
	FileOffset    int64
	ByteLen       int64
	AlignedOffset int64
	AlignedLen    int64
	LeadingPad    int64
	ShardSize     int64
}

func ComputeDirectSliceSpan(shardIdx uint16, shardPath string, shardSize, fileOffset, byteLen int64) (DirectSliceSpan, error) {
	if fileOffset < 0 || byteLen <= 0 {
		return DirectSliceSpan{}, fmt.Errorf("%w: shard=%d offset=%d len=%d", ErrInvalidConfig, shardIdx, fileOffset, byteLen)
	}
	if shardSize > 0 && (fileOffset > shardSize || byteLen > shardSize-fileOffset) {
		return DirectSliceSpan{}, fmt.Errorf("%w: shard=%d span [%d,%d) overruns file size %d", ErrInvalidConfig, shardIdx, fileOffset, fileOffset+byteLen, shardSize)
	}
	alignedOff := fileOffset &^ (DirectIOAlign - 1)
	leadingPad := fileOffset - alignedOff
	if byteLen > math.MaxInt64-leadingPad-DirectIOAlign {
		return DirectSliceSpan{}, fmt.Errorf("%w: shard=%d aligned length overflow", ErrInvalidConfig, shardIdx)
	}
	alignedLen := alignUp(leadingPad+byteLen, DirectIOAlign)
	return DirectSliceSpan{
		ShardIdx:      shardIdx,
		ShardPath:     shardPath,
		FileOffset:    fileOffset,
		ByteLen:       byteLen,
		AlignedOffset: alignedOff,
		AlignedLen:    alignedLen,
		LeadingPad:    leadingPad,
		ShardSize:     shardSize,
	}, nil
}

func readDirectSpanInto(f *os.File, span DirectSliceSpan, alignedScratch []byte, dst []byte) (int64, []byte, error) {
	if int64(len(dst)) < span.ByteLen {
		return 0, alignedScratch, ErrPayloadTooLarge
	}
	if span.AlignedOffset%DirectIOAlign != 0 || span.AlignedLen%DirectIOAlign != 0 || span.LeadingPad < 0 || span.LeadingPad >= DirectIOAlign {
		return 0, alignedScratch, ErrUnalignedDirectIO
	}
	canDirectDst := span.LeadingPad == 0 &&
		span.ByteLen == span.AlignedLen &&
		int64(len(dst)) >= span.AlignedLen &&
		uintptr(unsafe.Pointer(&dst[0]))%uintptr(DirectIOAlign) == 0

	var readBuf []byte
	if canDirectDst {
		readBuf = dst[:span.AlignedLen]
	} else {
		if int64(len(alignedScratch)) < span.AlignedLen || uintptr(unsafe.Pointer(&alignedScratch[0]))%uintptr(DirectIOAlign) != 0 {
			_, alignedScratch = allocAlignedBytes(span.AlignedLen, DirectIOAlign)
		}
		readBuf = alignedScratch[:span.AlignedLen]
	}

	minRequired := int(span.LeadingPad + span.ByteLen)
	total := 0
	for total < len(readBuf) {
		n, err := f.ReadAt(readBuf[total:], span.AlignedOffset+int64(total))
		total += n
		if err != nil {
			if err == io.EOF && total >= minRequired {
				break
			}
			return int64(total), alignedScratch, err
		}
		if n == 0 {
			if total >= minRequired {
				break
			}
			return int64(total), alignedScratch, io.ErrUnexpectedEOF
		}
	}
	if !canDirectDst {
		copy(dst[:span.ByteLen], readBuf[span.LeadingPad:span.LeadingPad+span.ByteLen])
	}
	return int64(total), alignedScratch, nil
}

type ExpertProjSpan struct {
	Span     DirectSliceSpan
	Type     GGUFTensorType
	Rows     int64
	Cols     int64
	RowBytes int64
}

type ExpertCatalogEntry struct {
	Key            ExpertKey
	Gate           ExpertProjSpan
	Up             ExpertProjSpan
	Down           ExpertProjSpan
	PackedBytes    int64
	GatePackOffset int64
	UpPackOffset   int64
	DownPackOffset int64
	Valid          bool
}

type EngramTableCatalog struct {
	LayerID         int32
	ShardIdx        uint16
	ShardPath       string
	LogicalPath     string
	TensorName      string
	Type            GGUFTensorType
	NumRows         int64
	RowDim          int64
	EncodedRowBytes int64
	BaseFileOffset  int64
	ShardSize       int64
	Combined        bool
}

func (e EngramTableCatalog) RowSpan(rowIdx int64) (DirectSliceSpan, error) {
	if rowIdx < 0 || rowIdx >= e.NumRows {
		return DirectSliceSpan{}, fmt.Errorf("%w: engram layer=%d row=%d out of [0,%d)", ErrInvalidConfig, e.LayerID, rowIdx, e.NumRows)
	}
	off := e.BaseFileOffset + rowIdx*e.EncodedRowBytes
	return ComputeDirectSliceSpan(e.ShardIdx, e.ShardPath, e.ShardSize, off, e.EncodedRowBytes)
}

type CatalogOptions struct {
	RequireEngram bool
}

type GGUFShardCatalog struct {
	Architecture      string
	ShardPaths        []string
	LogicalShardPaths []string
	SymlinkTargets    map[int]string
	ShardSizes        []int64
	NumLayers         int
	NumExperts        int
	TopK              int
	HiddenSize        int
	MoEInterSize      int
	EngramLayerIDs    []int32

	experts        []ExpertCatalogEntry
	engramByLayer  map[int32]EngramTableCatalog
	maxExpertBytes int64
	maxProjAlign   int64
}

type ggufTensorDesc struct {
	Name       string
	Dims       []uint64
	Type       GGUFTensorType
	Offset     uint64
	FileOffset int64
	ShardIdx   uint16
}

type ggufParsedShard struct {
	Path      string
	Size      int64
	Alignment uint64
	Meta      map[string]any
	Tensors   []ggufTensorDesc
}

const (
	ggufValUint8   uint32 = 0
	ggufValInt8    uint32 = 1
	ggufValUint16  uint32 = 2
	ggufValInt16   uint32 = 3
	ggufValUint32  uint32 = 4
	ggufValInt32   uint32 = 5
	ggufValFloat32 uint32 = 6
	ggufValBool    uint32 = 7
	ggufValString  uint32 = 8
	ggufValArray   uint32 = 9
	ggufValUint64  uint32 = 10
	ggufValInt64   uint32 = 11
	ggufValFloat64 uint32 = 12
)

var ggufShardSuffixRe = regexp.MustCompile(`-(\d+)-of-(\d+)\.gguf$`)

func ResolveShardPath(path string, isEngramShard bool) (resolved string, wasSymlink bool, err error) {
	if path == "" {
		return "", false, fmt.Errorf("%w: empty shard path", ErrInvalidConfig)
	}
	linfo, lerr := os.Lstat(path)
	if lerr != nil {
		if errors.Is(lerr, os.ErrNotExist) && isEngramShard {
			return "", false, fmt.Errorf("%w: %s", ErrMissingEngramShard, path)
		}
		return "", false, lerr
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		wasSymlink = true
		target, serr := filepath.EvalSymlinks(path)
		if serr != nil {
			if isEngramShard {
				return "", true, fmt.Errorf("%w: dangling symlink %s: %v", ErrMissingEngramShard, path, serr)
			}
			return "", true, fmt.Errorf("v41offload: resolve symlink %s: %w", path, serr)
		}
		if _, statErr := os.Stat(target); statErr != nil {
			if isEngramShard {
				return "", true, fmt.Errorf("%w: unreadable symlink target %s -> %s: %v", ErrMissingEngramShard, path, target, statErr)
			}
			return "", true, statErr
		}
		return target, true, nil
	}
	return path, false, nil
}

func isShard6EngramPath(path string, idx int, total int) bool {
	if total >= int(DefaultEngramShardIdx) && idx == total-1 {
		return true
	}
	lower := strings.ToLower(filepath.Base(path))
	return strings.Contains(lower, "engram") || strings.Contains(lower, "-00006-of-00006.gguf")
}

func DiscoverGGUFShardPaths(entryPath string) ([]string, error) {
	if entryPath == "" {
		return nil, fmt.Errorf("%w: empty entry path", ErrInvalidConfig)
	}
	resolvedEntry, _, err := ResolveShardPath(entryPath, false)
	if err != nil {
		return nil, err
	}
	sh, err := parseGGUFShardHeader(resolvedEntry)
	if err != nil {
		return nil, err
	}
	splitCount, hasSplit := metaUint64(sh.Meta, "split.count")
	if !hasSplit || splitCount <= 1 {
		return []string{entryPath}, nil
	}
	loc := ggufShardSuffixRe.FindStringSubmatchIndex(entryPath)
	if loc == nil {
		return nil, fmt.Errorf("%w: split.count=%d but %q lacks -N-of-M.gguf suffix", ErrInvalidConfig, splitCount, filepath.Base(entryPath))
	}
	numStr := entryPath[loc[2]:loc[3]]
	countStr := entryPath[loc[4]:loc[5]]
	namedCount, err := strconv.Atoi(countStr)
	if err != nil || namedCount != int(splitCount) {
		return nil, fmt.Errorf("%w: filename shard count %q disagrees with split.count=%d", ErrInvalidConfig, countStr, splitCount)
	}
	width := len(numStr)
	prefix := entryPath[:loc[2]]
	paths := make([]string, int(splitCount))
	for i := 0; i < int(splitCount); i++ {
		paths[i] = fmt.Sprintf("%s%0*d-of-%s.gguf", prefix, width, i+1, countStr)
	}
	return paths, nil
}

func OpenGGUFShardCatalog(entryPath string) (*GGUFShardCatalog, error) {
	return OpenGGUFShardCatalogWithOptions(entryPath, CatalogOptions{})
}

func OpenGGUFShardCatalogWithOptions(entryPath string, opts CatalogOptions) (*GGUFShardCatalog, error) {
	paths, err := DiscoverGGUFShardPaths(entryPath)
	if err != nil {
		return nil, err
	}
	return OpenGGUFShardCatalogPathsWithOptions(paths, opts)
}

func OpenGGUFShardCatalogPaths(shardPaths []string) (*GGUFShardCatalog, error) {
	return OpenGGUFShardCatalogPathsWithOptions(shardPaths, CatalogOptions{})
}

func OpenGGUFShardCatalogPathsWithOptions(shardPaths []string, opts CatalogOptions) (*GGUFShardCatalog, error) {
	if len(shardPaths) == 0 {
		return nil, fmt.Errorf("%w: no shard paths provided", ErrInvalidConfig)
	}
	resolvedPaths := make([]string, len(shardPaths))
	logicalPaths := append([]string(nil), shardPaths...)
	symlinkTargets := make(map[int]string)

	shards := make([]*ggufParsedShard, len(shardPaths))
	mergedMeta := make(map[string]any)
	var allTensors []ggufTensorDesc
	shardSizes := make([]int64, len(shardPaths))

	for i, p := range shardPaths {
		engramCandidate := isShard6EngramPath(p, i, len(shardPaths))
		resolved, wasSymlink, rerr := ResolveShardPath(p, engramCandidate || opts.RequireEngram)
		if rerr != nil {
			return nil, fmt.Errorf("v41offload: shard %d (%s): %w", i, p, rerr)
		}
		resolvedPaths[i] = resolved
		if wasSymlink {
			symlinkTargets[i] = resolved
		}
		sh, err := parseGGUFShardHeader(resolved)
		if err != nil {
			return nil, fmt.Errorf("v41offload: parse shard %d (%s): %w", i, resolved, err)
		}
		shards[i] = sh
		shardSizes[i] = sh.Size
		for k, v := range sh.Meta {
			if _, exists := mergedMeta[k]; !exists {
				mergedMeta[k] = v
			}
		}
		for _, t := range sh.Tensors {
			t.ShardIdx = uint16(i)
			allTensors = append(allTensors, t)
		}
	}

	arch, _ := mergedMeta["general.architecture"].(string)
	archPrefix := ""
	if arch != "" {
		archPrefix = arch + "."
	}

	numLayers := metaInt(mergedMeta, archPrefix+"block_count")
	numExperts := metaInt(mergedMeta, archPrefix+"expert_count")
	topK := metaInt(mergedMeta, archPrefix+"expert_used_count")
	hiddenSize := metaInt(mergedMeta, archPrefix+"embedding_length")
	moeInter := metaInt(mergedMeta, archPrefix+"expert_feed_forward_length")

	type layerProjs struct {
		gate, up, down *ggufTensorDesc
	}
	byLayer := make(map[int]*layerProjs)
	maxLayerSeen := -1
	inferredExperts := 0

	var engramPerLayer []*ggufTensorDesc
	var combinedEngram *ggufTensorDesc

	for i := range allTensors {
		t := &allTensors[i]
		if t.Name == "per_layer_token_embd.weight" {
			combinedEngram = t
			continue
		}
		if !strings.HasPrefix(t.Name, "blk.") {
			continue
		}
		rest := t.Name[4:]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		layer, err := strconv.Atoi(rest[:dot])
		if err != nil || layer < 0 {
			continue
		}
		suffix := rest[dot+1:]
		switch suffix {
		case "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight":
			lp := byLayer[layer]
			if lp == nil {
				lp = &layerProjs{}
				byLayer[layer] = lp
			}
			switch suffix {
			case "ffn_gate_exps.weight":
				lp.gate = t
			case "ffn_up_exps.weight":
				lp.up = t
			case "ffn_down_exps.weight":
				lp.down = t
			}
			if layer > maxLayerSeen {
				maxLayerSeen = layer
			}
			if len(t.Dims) == 3 && int(t.Dims[2]) > inferredExperts {
				inferredExperts = int(t.Dims[2])
			}
		case "engram_embd.weight", "engram_table.weight", "engram_embd", "engram_table":
			engramPerLayer = append(engramPerLayer, t)
		}
	}

	if numLayers <= 0 && maxLayerSeen >= 0 {
		numLayers = maxLayerSeen + 1
	}
	if numExperts <= 0 {
		numExperts = inferredExperts
	}
	if numLayers <= 0 {
		return nil, fmt.Errorf("%w: could not determine numLayers from GGUF metadata or tensors", ErrInvalidConfig)
	}

	cat := &GGUFShardCatalog{
		Architecture:      arch,
		ShardPaths:        resolvedPaths,
		LogicalShardPaths: logicalPaths,
		SymlinkTargets:    symlinkTargets,
		ShardSizes:        shardSizes,
		NumLayers:         numLayers,
		NumExperts:        numExperts,
		TopK:              topK,
		HiddenSize:        hiddenSize,
		MoEInterSize:      moeInter,
		engramByLayer:     make(map[int32]EngramTableCatalog),
	}

	if numExperts > 0 {
		cat.experts = make([]ExpertCatalogEntry, numLayers*numExperts)
		for layer, lp := range byLayer {
			if layer >= numLayers {
				continue
			}
			if lp.gate == nil || lp.up == nil || lp.down == nil {
				return nil, fmt.Errorf("%w: layer %d incomplete routed expert tensors (gate=%v up=%v down=%v)", ErrInvalidConfig, layer, lp.gate != nil, lp.up != nil, lp.down != nil)
			}
			gInfo, err := parseBatchedExpertTensor(lp.gate, numExperts)
			if err != nil {
				return nil, fmt.Errorf("v41offload: layer %d gate: %w", layer, err)
			}
			uInfo, err := parseBatchedExpertTensor(lp.up, numExperts)
			if err != nil {
				return nil, fmt.Errorf("v41offload: layer %d up: %w", layer, err)
			}
			dInfo, err := parseBatchedExpertTensor(lp.down, numExperts)
			if err != nil {
				return nil, fmt.Errorf("v41offload: layer %d down: %w", layer, err)
			}
			if cat.HiddenSize == 0 {
				cat.HiddenSize = int(gInfo.cols)
			}
			if cat.MoEInterSize == 0 {
				cat.MoEInterSize = int(gInfo.rows)
			}
			for e := 0; e < numExperts; e++ {
				gSpan, err := ComputeDirectSliceSpan(lp.gate.ShardIdx, resolvedPaths[lp.gate.ShardIdx], shardSizes[lp.gate.ShardIdx], lp.gate.FileOffset+int64(e)*gInfo.expertBytes, gInfo.expertBytes)
				if err != nil {
					return nil, fmt.Errorf("v41offload: layer %d expert %d gate: %w", layer, e, err)
				}
				uSpan, err := ComputeDirectSliceSpan(lp.up.ShardIdx, resolvedPaths[lp.up.ShardIdx], shardSizes[lp.up.ShardIdx], lp.up.FileOffset+int64(e)*uInfo.expertBytes, uInfo.expertBytes)
				if err != nil {
					return nil, fmt.Errorf("v41offload: layer %d expert %d up: %w", layer, e, err)
				}
				dSpan, err := ComputeDirectSliceSpan(lp.down.ShardIdx, resolvedPaths[lp.down.ShardIdx], shardSizes[lp.down.ShardIdx], lp.down.FileOffset+int64(e)*dInfo.expertBytes, dInfo.expertBytes)
				if err != nil {
					return nil, fmt.Errorf("v41offload: layer %d expert %d down: %w", layer, e, err)
				}
				packed := gSpan.ByteLen + uSpan.ByteLen + dSpan.ByteLen
				entry := ExpertCatalogEntry{
					Key: ExpertKey{Layer: int32(layer), ExpertID: int32(e)},
					Gate: ExpertProjSpan{
						Span:     gSpan,
						Type:     lp.gate.Type,
						Rows:     gInfo.rows,
						Cols:     gInfo.cols,
						RowBytes: gInfo.rowBytes,
					},
					Up: ExpertProjSpan{
						Span:     uSpan,
						Type:     lp.up.Type,
						Rows:     uInfo.rows,
						Cols:     uInfo.cols,
						RowBytes: uInfo.rowBytes,
					},
					Down: ExpertProjSpan{
						Span:     dSpan,
						Type:     lp.down.Type,
						Rows:     dInfo.rows,
						Cols:     dInfo.cols,
						RowBytes: dInfo.rowBytes,
					},
					PackedBytes:    packed,
					GatePackOffset: 0,
					UpPackOffset:   gSpan.ByteLen,
					DownPackOffset: gSpan.ByteLen + uSpan.ByteLen,
					Valid:          true,
				}
				cat.experts[layer*numExperts+e] = entry
				if packed > cat.maxExpertBytes {
					cat.maxExpertBytes = packed
				}
				for _, al := range []int64{gSpan.AlignedLen, uSpan.AlignedLen, dSpan.AlignedLen} {
					if al > cat.maxProjAlign {
						cat.maxProjAlign = al
					}
				}
			}
		}
	}

	if err := cat.indexEngramTables(mergedMeta, archPrefix, engramPerLayer, combinedEngram, opts.RequireEngram); err != nil {
		return nil, err
	}

	return cat, nil
}

type batchedExpertMeta struct {
	cols        int64
	rows        int64
	rowBytes    int64
	expertBytes int64
}

func parseBatchedExpertTensor(t *ggufTensorDesc, wantExperts int) (batchedExpertMeta, error) {
	if len(t.Dims) != 3 {
		return batchedExpertMeta{}, fmt.Errorf("%w: tensor %s dims=%v want 3D [in,out,E]", ErrInvalidConfig, t.Name, t.Dims)
	}
	cols := int64(t.Dims[0])
	rows := int64(t.Dims[1])
	experts := int(t.Dims[2])
	if experts != wantExperts {
		return batchedExpertMeta{}, fmt.Errorf("%w: tensor %s experts=%d want %d", ErrInvalidConfig, t.Name, experts, wantExperts)
	}
	rb, err := QuantizedRowBytes(t.Type, cols)
	if err != nil {
		return batchedExpertMeta{}, fmt.Errorf("tensor %s: %w", t.Name, err)
	}
	if rows <= 0 || rb > math.MaxInt64/rows {
		return batchedExpertMeta{}, fmt.Errorf("%w: tensor %s expert byte size overflow", ErrInvalidConfig, t.Name)
	}
	return batchedExpertMeta{
		cols:        cols,
		rows:        rows,
		rowBytes:    rb,
		expertBytes: rows * rb,
	}, nil
}

func (c *GGUFShardCatalog) indexEngramTables(meta map[string]any, archPrefix string, perLayer []*ggufTensorDesc, combined *ggufTensorDesc, requireEngram bool) error {
	declaredLayers := resolveMetaIntSlice(meta, archPrefix+"engram.layer_ids", archPrefix+"ple.layers", archPrefix+"engram_layer_ids")

	for _, t := range perLayer {
		rest := t.Name[4:]
		dot := strings.IndexByte(rest, '.')
		layer, _ := strconv.Atoi(rest[:dot])
		if len(t.Dims) != 2 {
			return fmt.Errorf("%w: engram tensor %s dims=%v want 2D [dim,rows]", ErrInvalidConfig, t.Name, t.Dims)
		}
		rowDim := int64(t.Dims[0])
		numRows := int64(t.Dims[1])
		rb, err := QuantizedRowBytes(t.Type, rowDim)
		if err != nil {
			return fmt.Errorf("engram tensor %s: %w", t.Name, err)
		}
		if numRows <= 0 || rb > math.MaxInt64/numRows {
			return fmt.Errorf("%w: engram tensor %s extent overflow", ErrInvalidConfig, t.Name)
		}
		extent := numRows * rb
		shardSize := c.ShardSizes[t.ShardIdx]
		if t.FileOffset < 0 || extent <= 0 || t.FileOffset > shardSize || extent > shardSize-t.FileOffset {
			return fmt.Errorf("%w: engram tensor %s extent [%d,%d) overruns shard size %d", ErrInvalidConfig, t.Name, t.FileOffset, t.FileOffset+extent, shardSize)
		}
		c.engramByLayer[int32(layer)] = EngramTableCatalog{
			LayerID:         int32(layer),
			ShardIdx:        t.ShardIdx,
			ShardPath:       c.ShardPaths[t.ShardIdx],
			LogicalPath:     c.LogicalShardPaths[t.ShardIdx],
			TensorName:      t.Name,
			Type:            t.Type,
			NumRows:         numRows,
			RowDim:          rowDim,
			EncodedRowBytes: rb,
			BaseFileOffset:  t.FileOffset,
			ShardSize:       shardSize,
			Combined:        false,
		}
	}

	if combined != nil && len(c.engramByLayer) == 0 {
		if len(combined.Dims) != 2 {
			return fmt.Errorf("%w: combined engram %s dims=%v want 2D", ErrInvalidConfig, combined.Name, combined.Dims)
		}
		rowDim := int64(combined.Dims[0])
		totalRows := int64(combined.Dims[1])
		rb, err := QuantizedRowBytes(combined.Type, rowDim)
		if err != nil {
			return fmt.Errorf("combined engram %s: %w", combined.Name, err)
		}
		if totalRows <= 0 || rb > math.MaxInt64/totalRows {
			return fmt.Errorf("%w: combined engram %s extent overflow", ErrInvalidConfig, combined.Name)
		}
		totalExtent := totalRows * rb
		shardSize := c.ShardSizes[combined.ShardIdx]
		if combined.FileOffset < 0 || totalExtent <= 0 || combined.FileOffset > shardSize || totalExtent > shardSize-combined.FileOffset {
			return fmt.Errorf("%w: combined engram extent [%d,%d) overruns shard size %d", ErrInvalidConfig, combined.FileOffset, combined.FileOffset+totalExtent, shardSize)
		}

		layerIDs := declaredLayers
		if len(layerIDs) == 0 {
			layerIDs = []int{1, 14}
		}
		rowCounts := resolveMetaIntSlice(meta, archPrefix+"engram.rows", archPrefix+"engram_num_embeddings")
		if len(rowCounts) != len(layerIDs) {
			primes := resolveMetaIntSlice(meta, archPrefix+"engram.primes", archPrefix+"ple.head_vocab_sizes")
			if len(primes) > 0 && len(primes)%len(layerIDs) == 0 {
				colsPerLayer := len(primes) / len(layerIDs)
				rowCounts = make([]int, len(layerIDs))
				for l := range layerIDs {
					sum := 0
					for cIdx := 0; cIdx < colsPerLayer; cIdx++ {
						sum += primes[l*colsPerLayer+cIdx]
					}
					rowCounts[l] = sum
				}
			}
		}
		if len(rowCounts) != len(layerIDs) {
			if len(layerIDs) == 1 {
				rowCounts = []int{int(totalRows)}
			} else {
				return fmt.Errorf("%w: combined engram %s lacks per-layer row counts for layers %v", ErrInvalidConfig, combined.Name, layerIDs)
			}
		}

		var rowOffset int64
		for i, lid := range layerIDs {
			rc := int64(rowCounts[i])
			if rc <= 0 || rowOffset+rc > totalRows {
				return fmt.Errorf("%w: combined engram layer %d rows=%d exceeds total=%d", ErrInvalidConfig, lid, rc, totalRows)
			}
			c.engramByLayer[int32(lid)] = EngramTableCatalog{
				LayerID:         int32(lid),
				ShardIdx:        combined.ShardIdx,
				ShardPath:       c.ShardPaths[combined.ShardIdx],
				LogicalPath:     c.LogicalShardPaths[combined.ShardIdx],
				TensorName:      combined.Name,
				Type:            combined.Type,
				NumRows:         rc,
				RowDim:          rowDim,
				EncodedRowBytes: rb,
				BaseFileOffset:  combined.FileOffset + rowOffset*rb,
				ShardSize:       shardSize,
				Combined:        true,
			}
			rowOffset += rc
		}
	}

	if len(declaredLayers) > 0 {
		for _, lid := range declaredLayers {
			if _, ok := c.engramByLayer[int32(lid)]; !ok {
				return fmt.Errorf("%w: declared engram layer %d missing from shard catalog", ErrMissingEngramShard, lid)
			}
		}
	}
	if requireEngram && len(c.engramByLayer) == 0 {
		return fmt.Errorf("%w: no engram tables found across %d shards", ErrMissingEngramShard, len(c.ShardPaths))
	}

	if len(c.engramByLayer) > 0 {
		ids := make([]int, 0, len(c.engramByLayer))
		for lid := range c.engramByLayer {
			ids = append(ids, int(lid))
		}
		sort.Ints(ids)
		c.EngramLayerIDs = make([]int32, len(ids))
		for i, lid := range ids {
			c.EngramLayerIDs[i] = int32(lid)
		}
	}
	return nil
}

func (c *GGUFShardCatalog) Expert(key ExpertKey) (ExpertCatalogEntry, bool) {
	if c == nil || key.Layer < 0 || int(key.Layer) >= c.NumLayers || key.ExpertID < 0 || int(key.ExpertID) >= c.NumExperts {
		return ExpertCatalogEntry{}, false
	}
	e := c.experts[int(key.Layer)*c.NumExperts+int(key.ExpertID)]
	return e, e.Valid
}

func (c *GGUFShardCatalog) MaxExpertBytes() int64 {
	if c == nil {
		return 0
	}
	return c.maxExpertBytes
}

func (c *GGUFShardCatalog) MaxProjAlignedBytes() int64 {
	if c == nil {
		return 0
	}
	return c.maxProjAlign
}

func (c *GGUFShardCatalog) EngramTable(layer int32) (EngramTableCatalog, bool) {
	if c == nil {
		return EngramTableCatalog{}, false
	}
	t, ok := c.engramByLayer[layer]
	return t, ok
}

func (c *GGUFShardCatalog) EngramRowSpan(layer int32, rowIdx int64) (DirectSliceSpan, error) {
	tbl, ok := c.EngramTable(layer)
	if !ok {
		return DirectSliceSpan{}, fmt.Errorf("%w: no engram table for layer %d", ErrExpertNotMapped, layer)
	}
	return tbl.RowSpan(rowIdx)
}

func (c *GGUFShardCatalog) MaxEngramRowBytes() int64 {
	if c == nil {
		return 0
	}
	var maxB int64
	for _, t := range c.engramByLayer {
		if t.EncodedRowBytes > maxB {
			maxB = t.EncodedRowBytes
		}
	}
	return maxB
}

func (c *GGUFShardCatalog) EngramDigest() [32]byte {
	if c == nil || len(c.EngramLayerIDs) == 0 {
		return [32]byte{}
	}
	h := sha256.New()
	var buf [12]byte
	for _, lid := range c.EngramLayerIDs {
		t := c.engramByLayer[lid]
		binary.LittleEndian.PutUint32(buf[0:4], uint32(lid))
		binary.LittleEndian.PutUint64(buf[4:12], uint64(t.NumRows*t.EncodedRowBytes))
		h.Write(buf[:])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func (c *GGUFShardCatalog) ModelFingerprint() [32]byte {
	if c == nil {
		return [32]byte{}
	}
	h := sha256.New()
	h.Write([]byte(c.Architecture))
	h.Write([]byte{0})
	var buf [24]byte
	binary.LittleEndian.PutUint32(buf[0:4], uint32(c.NumLayers))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(c.NumExperts))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(c.TopK))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(c.HiddenSize))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(c.MoEInterSize))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(len(c.ShardSizes)))
	h.Write(buf[:])
	for _, sz := range c.ShardSizes {
		binary.LittleEndian.PutUint64(buf[0:8], uint64(sz))
		h.Write(buf[0:8])
	}
	ed := c.EngramDigest()
	h.Write(ed[:])
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

type countingReader struct {
	r *bufio.Reader
	n int64
}

func (cr *countingReader) Read(p []byte) (int, error) {
	n, err := cr.r.Read(p)
	cr.n += int64(n)
	return n, err
}

func (cr *countingReader) readFull(p []byte) error {
	_, err := io.ReadFull(cr, p)
	return err
}

func (cr *countingReader) discard(n int64) error {
	if n <= 0 {
		return nil
	}
	k, err := io.CopyN(io.Discard, cr, n)
	if err != nil {
		return err
	}
	if k != n {
		return io.ErrUnexpectedEOF
	}
	return nil
}

func (cr *countingReader) readU32() (uint32, error) {
	var b [4]byte
	if err := cr.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (cr *countingReader) readU64() (uint64, error) {
	var b [8]byte
	if err := cr.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (cr *countingReader) readString() (string, error) {
	l, err := cr.readU64()
	if err != nil {
		return "", err
	}
	if l > 1<<24 {
		return "", fmt.Errorf("%w: gguf string length %d exceeds cap", ErrInvalidConfig, l)
	}
	b := make([]byte, int(l))
	if err := cr.readFull(b); err != nil {
		return "", err
	}
	return string(b), nil
}

func shouldKeepMetaKey(k string) bool {
	switch k {
	case "general.architecture", "general.alignment", "split.count", "split.no", "split.tensors.count":
		return true
	}
	if strings.HasSuffix(k, ".block_count") ||
		strings.HasSuffix(k, ".embedding_length") ||
		strings.HasSuffix(k, ".expert_count") ||
		strings.HasSuffix(k, ".expert_used_count") ||
		strings.HasSuffix(k, ".expert_feed_forward_length") ||
		strings.Contains(k, ".engram.") ||
		strings.Contains(k, ".engram_") ||
		strings.Contains(k, ".ple.") ||
		strings.HasSuffix(k, ".embedding_length_per_layer_input") {
		return true
	}
	return false
}

func readOrSkipGGUFValue(cr *countingReader, vtype uint32, keep bool) (any, error) {
	switch vtype {
	case ggufValUint8:
		var b [1]byte
		if err := cr.readFull(b[:]); err != nil {
			return nil, err
		}
		return uint64(b[0]), nil
	case ggufValInt8:
		var b [1]byte
		if err := cr.readFull(b[:]); err != nil {
			return nil, err
		}
		return int64(int8(b[0])), nil
	case ggufValUint16:
		var b [2]byte
		if err := cr.readFull(b[:]); err != nil {
			return nil, err
		}
		return uint64(binary.LittleEndian.Uint16(b[:])), nil
	case ggufValInt16:
		var b [2]byte
		if err := cr.readFull(b[:]); err != nil {
			return nil, err
		}
		return int64(int16(binary.LittleEndian.Uint16(b[:]))), nil
	case ggufValUint32:
		v, err := cr.readU32()
		return uint64(v), err
	case ggufValInt32:
		v, err := cr.readU32()
		return int64(int32(v)), err
	case ggufValFloat32:
		v, err := cr.readU32()
		return math.Float32frombits(v), err
	case ggufValBool:
		var b [1]byte
		if err := cr.readFull(b[:]); err != nil {
			return nil, err
		}
		return b[0] != 0, nil
	case ggufValString:
		if !keep {
			l, err := cr.readU64()
			if err != nil {
				return nil, err
			}
			return nil, cr.discard(int64(l))
		}
		return cr.readString()
	case ggufValUint64:
		return cr.readU64()
	case ggufValInt64:
		v, err := cr.readU64()
		return int64(v), err
	case ggufValFloat64:
		v, err := cr.readU64()
		return math.Float64frombits(v), err
	case ggufValArray:
		elemType, err := cr.readU32()
		if err != nil {
			return nil, err
		}
		count, err := cr.readU64()
		if err != nil {
			return nil, err
		}
		if !keep {
			if fixed := ggufFixedScalarSize(elemType); fixed > 0 {
				return nil, cr.discard(int64(count) * int64(fixed))
			}
			for i := uint64(0); i < count; i++ {
				if _, err := readOrSkipGGUFValue(cr, elemType, false); err != nil {
					return nil, err
				}
			}
			return nil, nil
		}
		if count > 1<<20 {
			return nil, fmt.Errorf("%w: gguf array length %d exceeds kept cap", ErrInvalidConfig, count)
		}
		out := make([]any, int(count))
		for i := uint64(0); i < count; i++ {
			v, err := readOrSkipGGUFValue(cr, elemType, true)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: unknown gguf kv value type %d", ErrInvalidConfig, vtype)
	}
}

func ggufFixedScalarSize(vtype uint32) int {
	switch vtype {
	case ggufValUint8, ggufValInt8, ggufValBool:
		return 1
	case ggufValUint16, ggufValInt16:
		return 2
	case ggufValUint32, ggufValInt32, ggufValFloat32:
		return 4
	case ggufValUint64, ggufValInt64, ggufValFloat64:
		return 8
	default:
		return 0
	}
}

func parseGGUFShardHeader(path string) (*ggufParsedShard, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, err
	}

	cr := &countingReader{r: bufio.NewReaderSize(f, 64*1024)}
	var magic [4]byte
	if err := cr.readFull(magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("%w: invalid GGUF magic %q", ErrInvalidConfig, string(magic[:]))
	}
	version, err := cr.readU32()
	if err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("%w: unsupported GGUF version %d", ErrInvalidConfig, version)
	}
	tensorCount, err := cr.readU64()
	if err != nil {
		return nil, err
	}
	if tensorCount > 1<<20 {
		return nil, fmt.Errorf("%w: gguf tensor count %d exceeds cap", ErrInvalidConfig, tensorCount)
	}
	kvCount, err := cr.readU64()
	if err != nil {
		return nil, err
	}
	if kvCount > 1<<20 {
		return nil, fmt.Errorf("%w: gguf kv count %d exceeds cap", ErrInvalidConfig, kvCount)
	}

	meta := make(map[string]any, 32)
	for i := uint64(0); i < kvCount; i++ {
		key, err := cr.readString()
		if err != nil {
			return nil, fmt.Errorf("kv[%d] key: %w", i, err)
		}
		vtype, err := cr.readU32()
		if err != nil {
			return nil, fmt.Errorf("kv[%s] type: %w", key, err)
		}
		keep := shouldKeepMetaKey(key)
		val, err := readOrSkipGGUFValue(cr, vtype, keep)
		if err != nil {
			return nil, fmt.Errorf("kv[%s] val: %w", key, err)
		}
		if keep {
			meta[key] = val
		}
	}

	alignment := uint64(32)
	if a, ok := metaUint64(meta, "general.alignment"); ok && a > 0 {
		alignment = a
	}

	tensors := make([]ggufTensorDesc, int(tensorCount))
	for i := uint64(0); i < tensorCount; i++ {
		name, err := cr.readString()
		if err != nil {
			return nil, fmt.Errorf("tensor[%d] name: %w", i, err)
		}
		nDims, err := cr.readU32()
		if err != nil {
			return nil, fmt.Errorf("tensor[%s] ndims: %w", name, err)
		}
		if nDims > 8 {
			return nil, fmt.Errorf("%w: tensor %s ndims=%d", ErrInvalidConfig, name, nDims)
		}
		dims := make([]uint64, int(nDims))
		for d := uint32(0); d < nDims; d++ {
			v, err := cr.readU64()
			if err != nil {
				return nil, fmt.Errorf("tensor[%s] dim[%d]: %w", name, d, err)
			}
			dims[d] = v
		}
		typ, err := cr.readU32()
		if err != nil {
			return nil, fmt.Errorf("tensor[%s] type: %w", name, err)
		}
		off, err := cr.readU64()
		if err != nil {
			return nil, fmt.Errorf("tensor[%s] offset: %w", name, err)
		}
		tensors[i] = ggufTensorDesc{
			Name:   name,
			Dims:   dims,
			Type:   GGUFTensorType(typ),
			Offset: off,
		}
	}

	dataOffset := alignUp(cr.n, int64(alignment))
	if dataOffset > st.Size() {
		return nil, fmt.Errorf("%w: gguf data offset %d exceeds file size %d", ErrInvalidConfig, dataOffset, st.Size())
	}
	for i := range tensors {
		tensors[i].FileOffset = dataOffset + int64(tensors[i].Offset)
	}

	return &ggufParsedShard{
		Path:      path,
		Size:      st.Size(),
		Alignment: alignment,
		Meta:      meta,
		Tensors:   tensors,
	}, nil
}

func metaUint64(m map[string]any, key string) (uint64, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case uint64:
		return x, true
	case int64:
		if x < 0 {
			return 0, false
		}
		return uint64(x), true
	default:
		return 0, false
	}
}

func metaInt(m map[string]any, key string) int {
	u, ok := metaUint64(m, key)
	if !ok || u > uint64(math.MaxInt) {
		return 0
	}
	return int(u)
}

func resolveMetaIntSlice(m map[string]any, keys ...string) []int {
	for _, k := range keys {
		raw, ok := m[k]
		if !ok {
			continue
		}
		arr, ok := raw.([]any)
		if !ok || len(arr) == 0 {
			continue
		}
		out := make([]int, 0, len(arr))
		valid := true
		for _, item := range arr {
			switch x := item.(type) {
			case uint64:
				out = append(out, int(x))
			case int64:
				out = append(out, int(x))
			default:
				valid = false
			}
			if !valid {
				break
			}
		}
		if valid && len(out) > 0 {
			return out
		}
	}
	return nil
}
