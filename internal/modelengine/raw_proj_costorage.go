package modelengine

import (
	"errors"
	"fmt"
)

var (
	ErrInvalidCoStoredPage = errors.New("modelengine: invalid co-stored page spec")
	ErrPagePosOutOfRange   = errors.New("modelengine: position out of page range")
)

type CoStoredPageSpec struct {
	PageTokens           int
	KVBytesPerToken      int
	RawProjBytesPerToken int
	AlignBytes           int
	kvRegionBytes        int
	rawRegionOffset      int
	totalPageBytes       int
}

func NewCoStoredPageSpec(pageTokens, kvBytesPerToken, rawProjBytesPerToken, alignBytes int) (CoStoredPageSpec, error) {
	if pageTokens <= 0 || kvBytesPerToken < 0 || rawProjBytesPerToken <= 0 {
		return CoStoredPageSpec{}, fmt.Errorf("%w: pageTokens=%d kvBytes=%d rawProjBytes=%d", ErrInvalidCoStoredPage, pageTokens, kvBytesPerToken, rawProjBytesPerToken)
	}
	if alignBytes <= 0 {
		alignBytes = 64
	}
	kvRegion := pageTokens * kvBytesPerToken
	rawOffset := alignUp(kvRegion, alignBytes)
	rawRegion := pageTokens * rawProjBytesPerToken
	total := alignUp(rawOffset+rawRegion, alignBytes)
	return CoStoredPageSpec{
		PageTokens:           pageTokens,
		KVBytesPerToken:      kvBytesPerToken,
		RawProjBytesPerToken: rawProjBytesPerToken,
		AlignBytes:           alignBytes,
		kvRegionBytes:        kvRegion,
		rawRegionOffset:      rawOffset,
		totalPageBytes:       total,
	}, nil
}

func (l CoStoredPageSpec) PageSizeBytes() int {
	return l.totalPageBytes
}

func (l CoStoredPageSpec) RawRegionOffset() int {
	return l.rawRegionOffset
}

func (l CoStoredPageSpec) KVSliceOffset(pos int) (start, end int, err error) {
	if pos < 0 || pos >= l.PageTokens {
		return 0, 0, fmt.Errorf("%w: pos %d not in [0,%d)", ErrPagePosOutOfRange, pos, l.PageTokens)
	}
	start = pos * l.KVBytesPerToken
	return start, start + l.KVBytesPerToken, nil
}

func (l CoStoredPageSpec) RawProjSliceOffset(pos int) (start, end int, err error) {
	if pos < 0 || pos >= l.PageTokens {
		return 0, 0, fmt.Errorf("%w: pos %d not in [0,%d)", ErrPagePosOutOfRange, pos, l.PageTokens)
	}
	start = l.rawRegionOffset + pos*l.RawProjBytesPerToken
	return start, start + l.RawProjBytesPerToken, nil
}

type RAWReadSourceKind uint8

const (
	RAWReadFromPage RAWReadSourceKind = iota
	RAWReadFromBatchRow
)

type ResolvedRAWRead struct {
	Pos      int
	Source   RAWReadSourceKind
	BatchRow int
}

func ResolveRAWForwardedReads(reqPositions []int, batchPosToRow map[int]int) []ResolvedRAWRead {
	out := make([]ResolvedRAWRead, len(reqPositions))
	for i, pos := range reqPositions {
		if row, ok := batchPosToRow[pos]; ok {
			out[i] = ResolvedRAWRead{
				Pos:      pos,
				Source:   RAWReadFromBatchRow,
				BatchRow: row,
			}
			continue
		}
		out[i] = ResolvedRAWRead{
			Pos:      pos,
			Source:   RAWReadFromPage,
			BatchRow: -1,
		}
	}
	return out
}
