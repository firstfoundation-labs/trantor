package bench

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const (
	RigFieldCPU         = "cpu"
	RigFieldPowerLimitW = "power_limit_w"
	RigFieldDriver      = "driver"
	RigFieldRAMMiB      = "ram_mib"
)

const rigProbeTimeout = 2 * time.Second

func RigLockFieldNames() []string {
	return []string{
		RigFieldCPU,
		RigFieldDriver,
		RigFieldPowerLimitW,
		RigFieldRAMMiB,
	}
}

func IsRigLockField(name string) bool {
	switch strings.TrimSpace(name) {
	case RigFieldCPU, RigFieldPowerLimitW, RigFieldDriver, RigFieldRAMMiB:
		return true
	default:
		return false
	}
}

type RigLock struct {
	CPU         string  `json:"cpu"`
	PowerLimitW float64 `json:"power_limit_w"`
	Driver      string  `json:"driver"`
	RAMMiB      int64   `json:"ram_mib"`
}

func (r RigLock) IsZero() bool {
	return strings.TrimSpace(r.CPU) == "" &&
		r.PowerLimitW == 0 &&
		strings.TrimSpace(r.Driver) == "" &&
		r.RAMMiB == 0
}

func (r RigLock) Key() string {
	return fmt.Sprintf(
		"%s|%d|%s|%d",
		strings.TrimSpace(r.CPU),
		int64(math.Round(sanitizePowerLimitW(r.PowerLimitW))),
		strings.TrimSpace(r.Driver),
		sanitizeRAMMiB(r.RAMMiB),
	)
}

func (r RigLock) SetupFields() []SetupField {
	return []SetupField{
		{Name: RigFieldCPU, Value: strings.TrimSpace(r.CPU)},
		{Name: RigFieldPowerLimitW, Value: formatPowerLimitW(r.PowerLimitW)},
		{Name: RigFieldDriver, Value: strings.TrimSpace(r.Driver)},
		{Name: RigFieldRAMMiB, Value: strconv.FormatInt(sanitizeRAMMiB(r.RAMMiB), 10)},
	}
}

func RigLocked(rigs []RigLock) bool {
	if len(rigs) == 0 {
		return false
	}
	want := rigs[0].Key()
	for _, r := range rigs[1:] {
		if r.Key() != want {
			return false
		}
	}
	return true
}

type RigProbe struct {
	GOOS     string
	GOARCH   string
	ReadFile func(path string) ([]byte, error)
	RunCmd   func(ctx context.Context, name string, args ...string) ([]byte, error)
	Env      func(key string) string
}

func DefaultRigProbe() RigProbe {
	return RigProbe{
		GOOS:     runtime.GOOS,
		GOARCH:   runtime.GOARCH,
		ReadFile: os.ReadFile,
		RunCmd:   defaultRigRunCmd,
		Env:      os.Getenv,
	}
}

func defaultRigRunCmd(ctx context.Context, name string, args ...string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	tctx, cancel := context.WithTimeout(ctx, rigProbeTimeout)
	defer cancel()
	return exec.CommandContext(tctx, name, args...).Output()
}

func CaptureRigLock(ctx context.Context) RigLock {
	return CaptureRigLockWithProbe(ctx, DefaultRigProbe())
}

func CaptureRigLockWithProbe(ctx context.Context, probe RigProbe) RigLock {
	if ctx == nil {
		ctx = context.Background()
	}
	if probe.GOOS == "" {
		probe.GOOS = runtime.GOOS
	}
	if probe.GOARCH == "" {
		probe.GOARCH = runtime.GOARCH
	}
	if probe.ReadFile == nil {
		probe.ReadFile = os.ReadFile
	}
	if probe.RunCmd == nil {
		probe.RunCmd = defaultRigRunCmd
	}
	if probe.Env == nil {
		probe.Env = os.Getenv
	}

	powerLimitW, driver := probeNvidiaRig(ctx, probe)
	return RigLock{
		CPU:         probeCPU(ctx, probe),
		PowerLimitW: powerLimitW,
		Driver:      driver,
		RAMMiB:      probeRAMMiB(ctx, probe),
	}
}

func probeNvidiaRig(ctx context.Context, probe RigProbe) (float64, string) {
	out, err := probe.RunCmd(
		ctx,
		"nvidia-smi",
		"--query-gpu=power.limit,driver_version",
		"--format=csv,noheader,nounits",
	)
	if err != nil {
		return 0, ""
	}
	var powerSum float64
	var driver string
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 2 {
			continue
		}
		if w, parseErr := strconv.ParseFloat(strings.TrimSpace(parts[0]), 64); parseErr == nil && !math.IsNaN(w) && !math.IsInf(w, 0) && w > 0 {
			powerSum += w
		}
		if d := strings.TrimSpace(parts[1]); driver == "" && d != "" && !strings.EqualFold(d, "[N/A]") {
			driver = d
		}
	}
	return math.Round(powerSum*10) / 10, driver
}

func probeCPU(ctx context.Context, probe RigProbe) string {
	switch probe.GOOS {
	case "linux":
		if data, err := probe.ReadFile("/proc/cpuinfo"); err == nil {
			if cpu := parseLinuxCPUInfo(string(data)); cpu != "" {
				return cpu
			}
		}
	case "darwin":
		if out, err := probe.RunCmd(ctx, "sysctl", "-n", "machdep.cpu.brand_string"); err == nil {
			if cpu := strings.TrimSpace(string(out)); cpu != "" {
				return cpu
			}
		}
	case "windows":
		if out, err := probe.RunCmd(
			ctx,
			"reg",
			"query",
			`HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0`,
			"/v",
			"ProcessorNameString",
		); err == nil {
			if cpu := parseWindowsRegCPU(string(out)); cpu != "" {
				return cpu
			}
		}
		if out, err := probe.RunCmd(ctx, "wmic", "cpu", "get", "Name", "/value"); err == nil {
			if cpu := parseKeyValueLine(string(out), "Name"); cpu != "" {
				return cpu
			}
		}
		if cpu := strings.TrimSpace(probe.Env("PROCESSOR_IDENTIFIER")); cpu != "" {
			return cpu
		}
	}
	return probe.GOARCH
}

func probeRAMMiB(ctx context.Context, probe RigProbe) int64 {
	switch probe.GOOS {
	case "linux":
		if data, err := probe.ReadFile("/proc/meminfo"); err == nil {
			return parseLinuxMemTotalMiB(string(data))
		}
	case "darwin":
		if out, err := probe.RunCmd(ctx, "sysctl", "-n", "hw.memsize"); err == nil {
			if bytesVal, parseErr := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64); parseErr == nil && bytesVal > 0 {
				return bytesToMiB(bytesVal)
			}
		}
	case "windows":
		if out, err := probe.RunCmd(ctx, "wmic", "ComputerSystem", "get", "TotalPhysicalMemory", "/value"); err == nil {
			if raw := parseKeyValueLine(string(out), "TotalPhysicalMemory"); raw != "" {
				if bytesVal, parseErr := strconv.ParseUint(raw, 10, 64); parseErr == nil && bytesVal > 0 {
					return bytesToMiB(bytesVal)
				}
			}
		}
		if out, err := probe.RunCmd(
			ctx,
			"powershell",
			"-NoProfile",
			"-NonInteractive",
			"-Command",
			"(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
		); err == nil {
			if bytesVal, parseErr := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64); parseErr == nil && bytesVal > 0 {
				return bytesToMiB(bytesVal)
			}
		}
	}
	return 0
}

func parseLinuxCPUInfo(content string) string {
	var fallback string
	for _, line := range strings.Split(content, "\n") {
		idx := strings.IndexByte(line, ':')
		if idx < 0 {
			continue
		}
		key := strings.TrimSpace(line[:idx])
		val := strings.TrimSpace(line[idx+1:])
		if val == "" {
			continue
		}
		if key == "model name" {
			return val
		}
		if fallback == "" && (key == "Model" || key == "Hardware") {
			fallback = val
		}
	}
	return fallback
}

func parseLinuxMemTotalMiB(content string) int64 {
	for _, line := range strings.Split(content, "\n") {
		if !strings.HasPrefix(line, "MemTotal:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		kib, err := strconv.ParseFloat(fields[1], 64)
		if err != nil || kib <= 0 {
			return 0
		}
		return int64(math.Round(kib / 1024.0))
	}
	return 0
}

func parseWindowsRegCPU(out string) string {
	for _, line := range strings.Split(out, "\n") {
		if !strings.Contains(line, "ProcessorNameString") {
			continue
		}
		if idx := strings.Index(line, "REG_SZ"); idx >= 0 {
			return strings.TrimSpace(line[idx+len("REG_SZ"):])
		}
	}
	return ""
}

func parseKeyValueLine(out, key string) string {
	prefix := key + "="
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, prefix) {
			return strings.TrimSpace(line[len(prefix):])
		}
	}
	return ""
}

func bytesToMiB(b uint64) int64 {
	return int64(math.Round(float64(b) / (1024.0 * 1024.0)))
}

func sanitizePowerLimitW(w float64) float64 {
	if math.IsNaN(w) || math.IsInf(w, 0) || w <= 0 {
		return 0
	}
	return math.Round(w*10) / 10
}

func formatPowerLimitW(w float64) string {
	return strconv.FormatFloat(sanitizePowerLimitW(w), 'f', -1, 64)
}

func sanitizeRAMMiB(m int64) int64 {
	if m < 0 {
		return 0
	}
	return m
}
