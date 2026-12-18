// SPDX-License-Identifier: Apache-2.0

package enginekit

import (
	"errors"
	"fmt"
	"os"
	"strings"
)

type RuntimeStage string

const (
	StageDev        RuntimeStage = "dev"
	StageStaging    RuntimeStage = "staging"
	StageProdLocked RuntimeStage = "prod-locked"
)

var ErrProdLockedComputeHotSwap = errors.New("PROD_LOCKED_COMPUTE_HOTSWAP_DISABLED")

func (s RuntimeStage) String() string {
	return string(s)
}

func (s RuntimeStage) AllowsLiveComputeHotSwap() bool {
	return s != StageProdLocked
}

func ParseRuntimeStage(raw string) (RuntimeStage, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", string(StageDev):
		return StageDev, nil
	case string(StageStaging):
		return StageStaging, nil
	case string(StageProdLocked):
		return StageProdLocked, nil
	default:
		return "", fmt.Errorf("unknown runtime stage %q (want dev, staging, or prod-locked)", raw)
	}
}

func CurrentRuntimeStage() RuntimeStage {
	for _, envName := range []string{"TRANTOR_RUNTIME_STAGE", "TRANTOR_RUNTIME_STAGE"} {
		raw := strings.TrimSpace(os.Getenv(envName))
		if raw == "" {
			continue
		}
		stage, err := ParseRuntimeStage(raw)
		if err == nil {
			return stage
		}
		return StageDev
	}
	return StageDev
}
