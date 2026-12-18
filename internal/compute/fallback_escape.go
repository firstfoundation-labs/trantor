package compute

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

var (
	ErrMPSSharingForbidden       = errors.New("compute: FallbackEscape forbids CUDA MPS sharing")
	ErrFallbackEscapePTXRejected = errors.New("compute: FallbackEscape PTX failed bounded-loop/safety lint")
)

type FallbackEscapeRequest struct {
	BinaryPath      string
	Args            []string
	Env             []string
	PTXSource       []byte
	Timeout         time.Duration
	AllowMPSSharing bool
}

type FallbackEscapeResult struct {
	Stdout         string        `json:"stdout,omitempty"`
	Stderr         string        `json:"stderr,omitempty"`
	ExitCode       int           `json:"exit_code"`
	Elapsed        time.Duration `json:"elapsed"`
	MPSPipeCleared bool          `json:"mps_pipe_cleared"`
}

func SanitizeNonMPSEnv(env []string) []string {
	out := make([]string, 0, len(env)+1)
	for _, kv := range env {
		key := kv
		if idx := strings.IndexByte(kv, '='); idx >= 0 {
			key = kv[:idx]
		}
		switch strings.ToUpper(strings.TrimSpace(key)) {
		case "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY":
			continue
		default:
			out = append(out, kv)
		}
	}
	out = append(out, "CUDA_MPS_PIPE_DIRECTORY=")
	return out
}

func LintFallbackEscapePTX(ptx []byte) error {
	if len(ptx) == 0 {
		return nil
	}
	if stub := cubinelf.DetectPTXTrapStub(ptx); stub != "" {
		return fmt.Errorf("%w: forbidden %s", ErrFallbackEscapePTXRejected, stub)
	}
	seenLabels := make(map[string]struct{})
	for _, rawLine := range strings.Split(string(ptx), "\n") {
		line := strings.TrimSpace(rawLine)
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		if line == "" {
			continue
		}
		if strings.HasSuffix(line, ":") {
			seenLabels[strings.TrimSuffix(line, ":")] = struct{}{}
			continue
		}
		if strings.HasPrefix(line, "bra ") || strings.HasPrefix(line, "bra.uni ") {
			fields := strings.Fields(strings.TrimSuffix(line, ";"))
			if len(fields) >= 2 {
				target := strings.TrimSuffix(fields[1], ";")
				if _, backward := seenLabels[target]; backward {
					return fmt.Errorf("%w: unconditional backward branch to %s", ErrFallbackEscapePTXRejected, target)
				}
			}
		}
	}
	return LintPTXConcurrencyHazards(ptx)
}

func RunFallbackEscapeIsolated(ctx context.Context, req FallbackEscapeRequest) (FallbackEscapeResult, error) {
	if req.AllowMPSSharing {
		return FallbackEscapeResult{}, ErrMPSSharingForbidden
	}
	if strings.TrimSpace(req.BinaryPath) == "" {
		return FallbackEscapeResult{}, errors.New("compute: FallbackEscape binary path is required")
	}
	if err := LintFallbackEscapePTX(req.PTXSource); err != nil {
		return FallbackEscapeResult{}, err
	}

	timeout := req.Timeout
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	baseEnv := req.Env
	if len(baseEnv) == 0 {
		baseEnv = os.Environ()
	}
	cleanEnv := SanitizeNonMPSEnv(baseEnv)

	start := time.Now()
	cmd := exec.CommandContext(runCtx, req.BinaryPath, req.Args...)
	cmd.Env = cleanEnv
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err := cmd.Run()
	res := FallbackEscapeResult{
		Stdout:         stdout.String(),
		Stderr:         stderr.String(),
		Elapsed:        time.Since(start),
		MPSPipeCleared: true,
	}
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			res.ExitCode = exitErr.ExitCode()
		} else {
			res.ExitCode = -1
		}
		return res, err
	}
	return res, nil
}
