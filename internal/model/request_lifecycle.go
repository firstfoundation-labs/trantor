package model

import "firstfoundation.si/trantor/internal/compute"

func (s *Session) retireRequestResources() {
	if s == nil || s.Backend == nil {
		return
	}
	compute.RetireBackendRequestResources(s.Backend)
}
