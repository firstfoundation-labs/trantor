package modelroute

import "firstfoundation.si/trantor/pkg/routepolicy"

// The drafter/verifier spec-decode bridge (Plan.SpecRoles, IsSpecEnsemble,
// SpecAccept) lives in pkg/routepolicy.
type (
	SpecRoles  = routepolicy.SpecRoles
	SpecAccept = routepolicy.SpecAccept
	AcceptFunc = routepolicy.AcceptFunc
)
