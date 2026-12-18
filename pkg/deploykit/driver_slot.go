package deploykit

import (
	"errors"
	"fmt"
	"strings"
)

var ErrInvalidHostDriverSpec = errors.New("deploykit: invalid host driver spec")

type HostDriverArtifactSpec struct {
	ArtifactPath         string          `json:"artifact_path"`
	DriverImplementation string          `json:"driver_implementation"`
	DurabilityClass      DurabilityClass `json:"durability_class"`
	UpgradeStrategy      UpgradeStrategy `json:"upgrade_strategy"`
	KeepSlots            int             `json:"keep_slots"`
	RequiresReboot       bool            `json:"requires_reboot"`
	ProbeCommand         string          `json:"probe_command,omitempty"`
}

func ValidateHostDriverUpgrade(spec HostDriverArtifactSpec) error {
	if strings.TrimSpace(spec.ArtifactPath) == "" {
		return fmt.Errorf("%w: artifact_path is required", ErrInvalidHostDriverSpec)
	}
	if strings.TrimSpace(spec.DriverImplementation) == "" {
		return fmt.Errorf("%w: driver_implementation is required", ErrInvalidHostDriverSpec)
	}
	if !spec.DurabilityClass.Valid() {
		return fmt.Errorf("%w: invalid durability_class %q", ErrInvalidHostDriverSpec, spec.DurabilityClass)
	}
	if spec.DurabilityClass != DurabilityStatefulDurable {
		return fmt.Errorf("%w: ring-0 host driver requires durability_class %q, got %q", ErrInvalidHostDriverSpec, DurabilityStatefulDurable, spec.DurabilityClass)
	}
	if !spec.UpgradeStrategy.Valid() {
		return fmt.Errorf("%w: invalid upgrade_strategy %q", ErrInvalidHostDriverSpec, spec.UpgradeStrategy)
	}
	switch spec.UpgradeStrategy {
	case UpgradeConvergeInPlace, UpgradeRecreate:
		return fmt.Errorf("%w: ring-0 host driver refuses upgrade_strategy %q", ErrInvalidHostDriverSpec, spec.UpgradeStrategy)
	}
	if spec.KeepSlots < 2 {
		return fmt.Errorf("%w: ring-0 host driver requires keep_slots >= 2, got %d", ErrInvalidHostDriverSpec, spec.KeepSlots)
	}
	if !spec.RequiresReboot {
		return fmt.Errorf("%w: ring-0 host driver requires requires_reboot=true", ErrInvalidHostDriverSpec)
	}
	return nil
}
