package modelgraph

import (
	"fmt"
	"slices"
)

// Position counts the tokens successfully executed since reset or restore.
func (s *Session) Position() int { return s.pos }

// CaptureExecution returns a repeatable rewind operation bound to this session.
// The caller serializes capture, restore, reset and token execution. Weights,
// backend selection and dispatch policy are outside the checkpoint.
func (s *Session) CaptureExecution(position int) (func(), error) {
	if position != s.pos {
		return nil, fmt.Errorf("modelgraph: executor position %d differs from resident position %d", s.pos, position)
	}
	saved := s.copyExecution()
	return func() {
		live := saved.copyExecution()
		s.pos = live.pos
		s.kvStates, s.gdnStates, s.loopStates = live.kvStates, live.gdnStates, live.loopStates
	}, nil
}

func (s *Session) copyExecution() *Session {
	cp := &Session{
		pos:        s.pos,
		kvStates:   make(map[string]*kvCacheState, len(s.kvStates)),
		gdnStates:  make(map[string]*gdnRecurrentState, len(s.gdnStates)),
		loopStates: make(map[string]*loopRecurrentState, len(s.loopStates)),
	}
	for id, kv := range s.kvStates {
		// append creates immutable rows. Copy the row lists so appends and
		// sliding-window eviction cannot overwrite the saved window.
		c := *kv
		c.K, c.V = slices.Clone(kv.K), slices.Clone(kv.V)
		cp.kvStates[id] = &c
	}
	for id, state := range s.gdnStates {
		c := *state
		c.Data = slices.Clone(state.Data)
		cp.gdnStates[id] = &c
	}
	for id, loop := range s.loopStates {
		c := *loop
		c.LastState = slices.Clone(loop.LastState)
		cp.loopStates[id] = &c
	}
	return cp
}
