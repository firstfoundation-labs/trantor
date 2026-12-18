//go:build !(cuda && cgo)

// SPDX-License-Identifier: Apache-2.0

package compute

import "context"

type v41HRStubBackend struct{}

func newDefaultV41HRBackend() v41HRBackend {
	return &v41HRStubBackend{}
}

func (s *v41HRStubBackend) available() bool { return false }

func (s *v41HRStubBackend) compileNVRTC(_ []byte, _ string) ([]byte, error) {
	return nil, ErrV41NVRTCUnavailable
}

func (s *v41HRStubBackend) stagePTX(_ int, _ []byte, _ string, _, _, _ int) error {
	return ErrV41HotReloadUnavailable
}

func (s *v41HRStubBackend) commitStaged(_ int) error {
	return ErrV41HotReloadUnavailable
}

func (s *v41HRStubBackend) discardStaged(_ int) error {
	return ErrV41HotReloadUnavailable
}

func (s *v41HRStubBackend) unload(_ int) error {
	return ErrV41HotReloadUnavailable
}

func (s *v41HRStubBackend) launches(_ int) uint64 { return 0 }

func (s *v41HRStubBackend) graphGeneration() uint64 { return 0 }

func (s *v41HRStubBackend) evalParityAndBench(_ context.Context, _ int, _ V41HotReloadRequest) (V41HotReloadEvalResult, error) {
	return V41HotReloadEvalResult{}, nil
}
