package guard

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const (
	EnvCommitHeadroomMinMiB       = "TRANTOR_COMMIT_HEADROOM_MIN_MIB"
	DefaultMinCommitHeadroomBytes = uint64(512 << 20)
)

var ErrInsufficientCommitHeadroom = errors.New("guard: insufficient system commit headroom")

type ErrLowCommitHeadroom struct {
	AvailBytes    uint64
	LimitBytes    uint64
	RequiredBytes uint64
}

func (e *ErrLowCommitHeadroom) Error() string {
	return fmt.Sprintf(
		"guard: insufficient system commit headroom: available=%d MiB required=%d MiB limit=%d MiB (set %s=0 to disable)",
		e.AvailBytes>>20,
		e.RequiredBytes>>20,
		e.LimitBytes>>20,
		EnvCommitHeadroomMinMiB,
	)
}

func (e *ErrLowCommitHeadroom) Is(target error) bool {
	return target == ErrInsufficientCommitHeadroom
}

type CommitHeadroomSnapshot struct {
	CommitLimitBytes uint64
	CommitAvailBytes uint64
	Supported        bool
}

type CommitHeadroomProbe func() (CommitHeadroomSnapshot, error)

var commitHeadroomProbe CommitHeadroomProbe = systemCommitHeadroom

func ResolveMinCommitHeadroomBytes(getenv func(string) string) (uint64, bool) {
	if getenv == nil {
		getenv = os.Getenv
	}
	raw := strings.TrimSpace(getenv(EnvCommitHeadroomMinMiB))
	if raw == "" {
		return DefaultMinCommitHeadroomBytes, true
	}
	switch strings.ToLower(raw) {
	case "0", "off", "false", "no", "disable", "disabled":
		return 0, false
	}
	mib, err := strconv.ParseUint(raw, 10, 64)
	if err != nil || mib == 0 {
		return DefaultMinCommitHeadroomBytes, true
	}
	if mib > (^uint64(0))>>20 {
		return DefaultMinCommitHeadroomBytes, true
	}
	return mib << 20, true
}

func CheckCommitHeadroom(minBytes uint64, probe CommitHeadroomProbe) error {
	if minBytes == 0 {
		return nil
	}
	if probe == nil {
		probe = systemCommitHeadroom
	}
	snap, err := probe()
	if err != nil || !snap.Supported || snap.CommitLimitBytes == 0 {
		return nil
	}
	if snap.CommitAvailBytes < minBytes {
		return &ErrLowCommitHeadroom{
			AvailBytes:    snap.CommitAvailBytes,
			LimitBytes:    snap.CommitLimitBytes,
			RequiredBytes: minBytes,
		}
	}
	return nil
}

func CheckPreLaunchCommitHeadroom() error {
	minBytes, enabled := ResolveMinCommitHeadroomBytes(os.Getenv)
	if !enabled {
		return nil
	}
	return CheckCommitHeadroom(minBytes, commitHeadroomProbe)
}
