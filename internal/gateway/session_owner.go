package gateway

import "net/http"

func (s *Server) sessionOwnerAdmitted(caller, owner string) bool {
	if s.activeKeyset() == nil || caller == "" {
		return true
	}
	return caller == owner
}

func (s *Server) tenantPrincipalOf(r *http.Request) (string, bool) {
	if s.activeKeyset() == nil {
		return "", false
	}
	return principalFromContext(r.Context()), true
}

func (s *Server) foreignTraceRefused(r *http.Request, trace string) bool {
	caller, armed := s.tenantPrincipalOf(r)
	if !armed {
		return false
	}
	owner, _ := s.traceOwnerOf(trace)
	return !s.sessionOwnerAdmitted(caller, owner)
}

func (s *Server) SessionPrincipal(trace string) string {
	if s == nil || s.activeKeyset() == nil || trace == "" {
		return ""
	}
	owner, _ := s.traceOwnerOf(trace)
	return owner
}
