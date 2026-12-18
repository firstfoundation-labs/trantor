package ggufload

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	Inkling2OracleZeroEnv         = "TRANTOR_INKLING2_ORACLE_ZERO"
	Inkling2OracleProfileOptInEnv = "TRANTOR_INKLING2_ORACLE_PROFILE"
)

var (
	ErrInkling2OracleProfileDenied   = errors.New("inkling2 oracle profile: non-none TRANTOR_INKLING2_ORACLE_ZERO denied without explicit bench/profile opt-in (set TRANTOR_INKLING2_ORACLE_PROFILE=1)")
	ErrInkling2OracleZeroModeInvalid = errors.New("inkling2 oracle profile: invalid TRANTOR_INKLING2_ORACLE_ZERO mode")
)

type Inkling2OracleZeroMode int32

const (
	Inkling2OracleZeroNone Inkling2OracleZeroMode = iota
	Inkling2OracleZeroRoute
	Inkling2OracleZeroAttn
	Inkling2OracleZeroMoE
	Inkling2OracleZeroDraft
	Inkling2OracleZeroAccept
)

func (m Inkling2OracleZeroMode) String() string {
	switch m {
	case Inkling2OracleZeroNone:
		return "none"
	case Inkling2OracleZeroRoute:
		return "route"
	case Inkling2OracleZeroAttn:
		return "attn"
	case Inkling2OracleZeroMoE:
		return "moe"
	case Inkling2OracleZeroDraft:
		return "draft"
	case Inkling2OracleZeroAccept:
		return "accept"
	default:
		return fmt.Sprintf("unknown(%d)", int(m))
	}
}

func (m Inkling2OracleZeroMode) MarshalText() ([]byte, error) {
	return []byte(m.String()), nil
}

func Inkling2OracleZeroAllModes() []Inkling2OracleZeroMode {
	return []Inkling2OracleZeroMode{
		Inkling2OracleZeroRoute,
		Inkling2OracleZeroAttn,
		Inkling2OracleZeroMoE,
		Inkling2OracleZeroDraft,
		Inkling2OracleZeroAccept,
	}
}

func ParseInkling2OracleZeroMode(raw string) (Inkling2OracleZeroMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "none":
		return Inkling2OracleZeroNone, nil
	case "route":
		return Inkling2OracleZeroRoute, nil
	case "attn":
		return Inkling2OracleZeroAttn, nil
	case "moe":
		return Inkling2OracleZeroMoE, nil
	case "draft":
		return Inkling2OracleZeroDraft, nil
	case "accept":
		return Inkling2OracleZeroAccept, nil
	default:
		return Inkling2OracleZeroNone, fmt.Errorf("%w: %q (want none|route|attn|moe|draft|accept)", ErrInkling2OracleZeroModeInvalid, raw)
	}
}

func inkling2OracleProfileOptedIn(lookup func(string) (string, bool), allowBench bool) bool {
	if allowBench {
		return true
	}
	v, ok := inkling2Lookup(lookup, Inkling2OracleProfileOptInEnv)
	if !ok {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func ParseInkling2OracleZeroFromEnv(lookup func(string) (string, bool), allowBench bool) (Inkling2OracleZeroMode, error) {
	raw, ok := inkling2Lookup(lookup, Inkling2OracleZeroEnv)
	if !ok || strings.TrimSpace(raw) == "" {
		return Inkling2OracleZeroNone, nil
	}
	mode, err := ParseInkling2OracleZeroMode(raw)
	if err != nil {
		return Inkling2OracleZeroNone, err
	}
	if mode != Inkling2OracleZeroNone && !inkling2OracleProfileOptedIn(lookup, allowBench) {
		return Inkling2OracleZeroNone, fmt.Errorf("%w: requested %q", ErrInkling2OracleProfileDenied, mode.String())
	}
	return mode, nil
}

type ink2OracleRouteKey struct {
	k, nExp int
}

type ink2OracleRouteBuf struct {
	ids, wts ink2Ref
}

type ink2OracleSessionState struct {
	mode      Inkling2OracleZeroMode
	routeBufs map[ink2OracleRouteKey]ink2OracleRouteBuf
}

var (
	inkling2OracleZeroGlobal atomic.Int32
	inkling2OracleMu         sync.RWMutex
	inkling2OracleSessions   = map[*inkling2Resident]*ink2OracleSessionState{}
)

func inkling2ActiveOracleZeroMode(s *inkling2Resident) Inkling2OracleZeroMode {
	if inkling2OracleZeroGlobal.Load() == 0 || s == nil {
		return Inkling2OracleZeroNone
	}
	return inkling2LookupOracleZeroMode(s)
}

func inkling2LookupOracleZeroMode(s *inkling2Resident) Inkling2OracleZeroMode {
	inkling2OracleMu.RLock()
	st := inkling2OracleSessions[s]
	inkling2OracleMu.RUnlock()
	if st == nil {
		return Inkling2OracleZeroNone
	}
	return st.mode
}

func setInkling2OracleZeroMode(s *inkling2Resident, mode Inkling2OracleZeroMode, allowBench bool) (func(), error) {
	if mode != Inkling2OracleZeroNone && !allowBench {
		return nil, fmt.Errorf("%w: requested %q", ErrInkling2OracleProfileDenied, mode.String())
	}
	if s == nil {
		return func() {}, nil
	}
	inkling2OracleMu.Lock()
	prev := inkling2OracleSessions[s]
	var prevMode Inkling2OracleZeroMode
	if prev != nil {
		prevMode = prev.mode
	}
	if mode == Inkling2OracleZeroNone {
		if prev != nil {
			prev.mode = Inkling2OracleZeroNone
			if prevMode != Inkling2OracleZeroNone {
				inkling2OracleZeroGlobal.Add(-1)
			}
		}
		inkling2OracleMu.Unlock()
		return func() {
			inkling2OracleMu.Lock()
			if cur := inkling2OracleSessions[s]; cur != nil && prevMode != Inkling2OracleZeroNone {
				if cur.mode == Inkling2OracleZeroNone {
					inkling2OracleZeroGlobal.Add(1)
				}
				cur.mode = prevMode
			}
			inkling2OracleMu.Unlock()
		}, nil
	}
	if prev == nil {
		prev = &ink2OracleSessionState{
			mode:      mode,
			routeBufs: map[ink2OracleRouteKey]ink2OracleRouteBuf{},
		}
		inkling2OracleSessions[s] = prev
		inkling2OracleZeroGlobal.Add(1)
	} else {
		if prevMode == Inkling2OracleZeroNone {
			inkling2OracleZeroGlobal.Add(1)
		}
		prev.mode = mode
	}
	inkling2OracleMu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			inkling2OracleMu.Lock()
			cur := inkling2OracleSessions[s]
			if cur != nil {
				wasActive := cur.mode != Inkling2OracleZeroNone
				if prevMode == Inkling2OracleZeroNone {
					delete(inkling2OracleSessions, s)
					if wasActive {
						inkling2OracleZeroGlobal.Add(-1)
					}
				} else {
					cur.mode = prevMode
					if !wasActive {
						inkling2OracleZeroGlobal.Add(1)
					}
				}
			}
			inkling2OracleMu.Unlock()
		})
	}, nil
}

func (s *inkling2Resident) oracleZeroRouteRefs(k, nExp int) (ink2Ref, ink2Ref) {
	if nExp < 1 {
		nExp = 1
	}
	key := ink2OracleRouteKey{k: k, nExp: nExp}
	inkling2OracleMu.RLock()
	st := inkling2OracleSessions[s]
	if st != nil {
		if buf, ok := st.routeBufs[key]; ok {
			inkling2OracleMu.RUnlock()
			return buf.ids, buf.wts
		}
	}
	inkling2OracleMu.RUnlock()

	ids := s.alloc(k)
	wts := s.alloc(k)
	if s.err == nil {
		idVals := make([]float32, k)
		wtVals := make([]float32, k)
		inv := float32(1.0) / float32(max(1, k))
		for i := 0; i < k; i++ {
			idVals[i] = intBits(i % nExp)
			wtVals[i] = inv
		}
		s.fail(s.dev.Ink2Write(ids, idVals))
		s.fail(s.dev.Ink2Write(wts, wtVals))
	}
	inkling2OracleMu.Lock()
	if st := inkling2OracleSessions[s]; st != nil {
		if st.routeBufs == nil {
			st.routeBufs = map[ink2OracleRouteKey]ink2OracleRouteBuf{}
		}
		st.routeBufs[key] = ink2OracleRouteBuf{ids: ids, wts: wts}
	}
	inkling2OracleMu.Unlock()
	return ids, wts
}
