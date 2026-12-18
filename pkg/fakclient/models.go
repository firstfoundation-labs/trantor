package fakclient

import "strings"

type KeyringHeadroom struct {
	TotalKeys         int    `json:"total_keys"`
	UsableKeys        int    `json:"usable_keys"`
	DegradedKeys      int    `json:"degraded_keys,omitempty"`
	ExhaustedKeys     int    `json:"exhausted_keys,omitempty"`
	ActiveLeases      int    `json:"active_leases,omitempty"`
	AdmissionCeiling  int    `json:"admission_ceiling"`
	RemainingHeadroom int    `json:"remaining_headroom"`
	Status            string `json:"status,omitempty"`
	Provider          string `json:"provider,omitempty"`
}

func (h *KeyringHeadroom) CanAdmit(needed int) bool {
	if h == nil {
		return false
	}
	if needed <= 0 {
		needed = 1
	}
	return h.UsableKeys > 0 && h.RemainingHeadroom >= needed && h.Status != "no_headroom"
}

func (r *ModelsResponse) ResolveAlias(alias string) (string, bool) {
	if r == nil {
		return "", false
	}
	trimmed := strings.TrimSpace(alias)
	if trimmed == "" {
		return "", false
	}
	for k, v := range r.Aliases {
		if strings.EqualFold(strings.TrimSpace(k), trimmed) && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v), true
		}
	}
	for _, m := range r.Data {
		if m.IsAlias && strings.EqualFold(strings.TrimSpace(m.ID), trimmed) && strings.TrimSpace(m.TargetModel) != "" {
			return strings.TrimSpace(m.TargetModel), true
		}
	}
	return "", false
}

func (r *ModelsResponse) HeadroomFor(modelID string) *KeyringHeadroom {
	if r == nil {
		return nil
	}
	trimmed := strings.TrimSpace(modelID)
	if trimmed != "" {
		for _, m := range r.Data {
			if strings.EqualFold(strings.TrimSpace(m.ID), trimmed) && m.KeyringHeadroom != nil {
				return m.KeyringHeadroom
			}
		}
		if target, ok := r.ResolveAlias(trimmed); ok {
			for _, m := range r.Data {
				if strings.EqualFold(strings.TrimSpace(m.ID), target) && m.KeyringHeadroom != nil {
					return m.KeyringHeadroom
				}
			}
		}
	}
	return r.KeyringHeadroom
}

func (r *ModelsResponse) HasHeadroom(needed int) bool {
	if r == nil {
		return false
	}
	return r.KeyringHeadroom.CanAdmit(needed)
}

func (r *ModelsResponse) ModelHasHeadroom(modelID string, needed int) bool {
	if r == nil {
		return false
	}
	return r.HeadroomFor(modelID).CanAdmit(needed)
}
