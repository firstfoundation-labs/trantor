package kernel

import "firstfoundation.si/trantor/internal/abi"

func (k *Kernel) Discard(h abi.SubmissionHandle) bool {
	return k.DiscardSubmission(h)
}

// DiscardSubmission removes an unreaped submission without dispatch. It returns
// false if another consumer has already reaped or discarded the handle.
func (k *Kernel) DiscardSubmission(h abi.SubmissionHandle) bool {
	k.mu.Lock()
	p, exists := k.pending[h.Seq]
	delete(k.pending, h.Seq)
	k.mu.Unlock()
	if exists && p != nil {
		if p.stopCancel != nil {
			p.stopCancel()
		}
		if p.ready == nil && !p.denied && p.call != nil {
			k.abortFastPathLookups(p.ctx, p.call)
		}
	}
	return exists
}
