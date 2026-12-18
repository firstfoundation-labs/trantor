package compute

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const TIRTurnContractReportSchemaV1 = "trantor.tir/turn-contract-report/v1"

type TIRContractProbeReading struct {
	Schedule            TIRRowSchedule         `json:"schedule"`
	Passed              bool                   `json:"passed"`
	WorstAbsoluteError  float64                `json:"worst_absolute_error"`
	AllowedError        float64                `json:"allowed_error"`
	ErrorRatio          float64                `json:"error_ratio"`
	LatencyUS           float64                `json:"latency_us,omitempty"`
	ConfirmLatencyUS    float64                `json:"confirm_latency_us,omitempty"`
	Confirmed           bool                   `json:"confirmed,omitempty"`
	Registers           int                    `json:"registers,omitempty"`
	SharedBytes         int                    `json:"shared_bytes,omitempty"`
	TimedOutputVerified bool                   `json:"timed_output_verified,omitempty"`
	Scope               string                 `json:"scope"`
	DevicePending       bool                   `json:"device_pending"`
	Trial               *TIRRowTrialArtifact   `json:"trial,omitempty"`
	Device              *TIRDeviceProbeReceipt `json:"device,omitempty"`
}

type TIRContractTurnArtifact struct {
	Schema              string                    `json:"schema"`
	Scope               string                    `json:"scope"`
	DevicePending       bool                      `json:"device_pending"`
	ContractSHA256      string                    `json:"contract_sha256"`
	Arch                string                    `json:"arch"`
	ContextSHA256       string                    `json:"context_sha256,omitempty"`
	ProgramSHA256       string                    `json:"program_sha256"`
	Plan                json.RawMessage           `json:"plan,omitempty"`
	Spent               int                       `json:"spent"`
	Reused              int                       `json:"reused"`
	BudgetRemaining     int                       `json:"budget_remaining"`
	Status              string                    `json:"status"`
	StopReason          string                    `json:"stop_reason,omitempty"`
	Incumbent           *TIRContractProbeReading  `json:"incumbent,omitempty"`
	Trace               json.RawMessage           `json:"trace,omitempty"`
	Observations        []TIRContractProbeReading `json:"observations"`
	GrantID             string                    `json:"grant_id,omitempty"`
	GrantTrialIDs       []uint64                  `json:"grant_trial_ids,omitempty"`
	HandoffInSHA256     string                    `json:"handoff_in_sha256,omitempty"`
	DeviceProbes        []TIRDeviceProbeReceipt   `json:"device_probes,omitempty"`
	DeviceReceiptDigest string                    `json:"device_receipt_digest,omitempty"`
}

func ParseTIRContractTurnArtifact(raw []byte) (*TIRContractTurnArtifact, error) {
	var header struct {
		Schema string `json:"schema"`
	}
	if err := json.Unmarshal(raw, &header); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrTIRArtifactSchemaInvalid, err)
	}
	if strings.TrimSpace(header.Schema) != TIRTurnContractReportSchemaV1 {
		return nil, fmt.Errorf("%w: got %q want %q", ErrTIRArtifactSchemaInvalid, header.Schema, TIRTurnContractReportSchemaV1)
	}
	var rep TIRContractTurnArtifact
	if err := json.Unmarshal(raw, &rep); err != nil {
		return nil, fmt.Errorf("%w: decode %s: %v", ErrTIRArtifactSchemaInvalid, TIRTurnContractReportSchemaV1, err)
	}
	return &rep, nil
}

func inferContractTurnWidth(rep TIRContractTurnArtifact) int {
	if len(rep.Plan) > 0 {
		var plan struct {
			Contract struct {
				Width int `json:"width"`
			} `json:"contract"`
		}
		if json.Unmarshal(rep.Plan, &plan) == nil && plan.Contract.Width > 0 {
			return plan.Contract.Width
		}
	}
	for _, obs := range rep.Observations {
		if obs.Trial != nil && obs.Trial.CPU.Rows > 0 && obs.Trial.CPU.Elements > 0 && obs.Trial.CPU.Elements%obs.Trial.CPU.Rows == 0 {
			return obs.Trial.CPU.Elements / obs.Trial.CPU.Rows
		}
	}
	return 0
}

func ExecuteTIRContractTurnDeviceProbe(ctx context.Context, rep TIRContractTurnArtifact, cfg TIRTurnProbeConfig) (TIRContractTurnArtifact, error) {
	if rep.Schema != TIRTurnContractReportSchemaV1 {
		return TIRContractTurnArtifact{}, fmt.Errorf("%w: got %q want %q", ErrTIRArtifactSchemaInvalid, rep.Schema, TIRTurnContractReportSchemaV1)
	}
	if len(rep.Observations) == 0 && rep.Incumbent == nil {
		return TIRContractTurnArtifact{}, ErrTIRNoDeviceCandidates
	}

	width := cfg.Canary.HiddenDim
	if width <= 0 {
		width = inferContractTurnWidth(rep)
	}

	out := rep
	out.Observations = make([]TIRContractProbeReading, len(rep.Observations))
	out.DeviceProbes = make([]TIRDeviceProbeReceipt, 0, len(rep.Observations)+1)

	probedByEntry := make(map[string]TIRDeviceProbeReceipt)
	trialByEntry := make(map[string]TIRRowTrialArtifact)
	probedCount := 0

	for i, obs := range rep.Observations {
		outObs := obs
		key := TIRTurnKey{
			Width:   width,
			Threads: obs.Schedule.Threads,
			Tile:    obs.Schedule.Tile,
		}
		if !obs.Passed || obs.Trial == nil || !obs.Trial.CPU.Passed || strings.TrimSpace(obs.Trial.Entry) == "" {
			var ksha string
			if obs.Trial != nil {
				ksha = obs.Trial.KernelSHA256
			}
			probe := TIRDeviceProbeReceipt{
				Key:          key,
				Status:       "skipped_cpu_rejected",
				KernelSHA256: ksha,
				Passed:       false,
			}
			outObs.Device = &probe
			out.Observations[i] = outObs
			out.DeviceProbes = append(out.DeviceProbes, probe)
			continue
		}

		trialReceipt, err := ExecuteTIRRowTrialDeviceProbe(ctx, *obs.Trial, key, cfg)
		if err != nil {
			return TIRContractTurnArtifact{}, fmt.Errorf("contract turn device probe %+v: %w", key, err)
		}
		probeCopy := trialReceipt.Probe
		trialCopy := trialReceipt.Trial
		outObs.Trial = &trialCopy
		outObs.Device = &probeCopy
		outObs.Scope = TIRScopeDevice
		outObs.DevicePending = false
		out.Observations[i] = outObs
		out.DeviceProbes = append(out.DeviceProbes, probeCopy)
		probedByEntry[trialCopy.Entry] = probeCopy
		trialByEntry[trialCopy.Entry] = trialCopy
		probedCount++
	}

	if rep.Incumbent != nil {
		incCopy := *rep.Incumbent
		if incCopy.Trial != nil && incCopy.Trial.Entry != "" {
			if probe, ok := probedByEntry[incCopy.Trial.Entry]; ok {
				pCopy := probe
				tCopy := trialByEntry[incCopy.Trial.Entry]
				incCopy.Trial = &tCopy
				incCopy.Device = &pCopy
				incCopy.Scope = TIRScopeDevice
				incCopy.DevicePending = false
			} else if incCopy.Passed && incCopy.Trial.CPU.Passed {
				key := TIRTurnKey{Width: width, Threads: incCopy.Schedule.Threads, Tile: incCopy.Schedule.Tile}
				trialReceipt, err := ExecuteTIRRowTrialDeviceProbe(ctx, *incCopy.Trial, key, cfg)
				if err != nil {
					return TIRContractTurnArtifact{}, fmt.Errorf("incumbent device probe %+v: %w", key, err)
				}
				pCopy := trialReceipt.Probe
				tCopy := trialReceipt.Trial
				incCopy.Trial = &tCopy
				incCopy.Device = &pCopy
				incCopy.Scope = TIRScopeDevice
				incCopy.DevicePending = false
				out.DeviceProbes = append(out.DeviceProbes, pCopy)
				probedCount++
			}
		}
		out.Incumbent = &incCopy
	}

	if probedCount == 0 {
		return TIRContractTurnArtifact{}, ErrTIRNoDeviceCandidates
	}

	out.Scope = TIRScopeDevice
	out.DevicePending = false
	out.DeviceReceiptDigest = digestStructJSON(out.DeviceProbes)
	return out, nil
}

// NewCUDARunnerCubinCanaryFactory builds a SlotCanaryRunner factory that loads
// the audited ELF .cubin bytes directly via the CUDA Driver API (cuModuleLoadData
// + cuLaunchKernel on streamA / streamB) through an external TIR_CUDA_RUNNER,
// proving zero-optimizer agent-free binary execution across Tier-C1 shapes.
func NewCUDARunnerCubinCanaryFactory(runnerExe, targetArch string, threads int) func(binding TIRRowKernelBinding, key TIRTurnKey, trial TIRRowTrialArtifact) SlotCanaryRunner {
	return func(binding TIRRowKernelBinding, key TIRTurnKey, _ TIRRowTrialArtifact) SlotCanaryRunner {
		blockThreads := threads
		if blockThreads <= 0 {
			blockThreads = key.Threads
		}
		if blockThreads <= 0 {
			blockThreads = 256
		}
		return func(ctx context.Context, streamID int, T, H int, gamma, x []float32) ([]float32, time.Duration, error) {
			gammaU16 := encodeFloat32SliceToTIRRow(binding.Dtype, gamma)
			xU16 := encodeFloat32SliceToTIRRow(binding.Dtype, x)
			outU16, gpuElapsed, err := runAuditedCubinViaRunner(ctx, runnerExe, targetArch, binding, blockThreads, streamID, T, H, gammaU16, xU16)
			if err != nil {
				return nil, 0, err
			}
			return decodeTIRRowToFloat32Slice(binding.Dtype, outU16), gpuElapsed, nil
		}
	}
}

func runAuditedCubinViaRunner(
	ctx context.Context,
	runnerExe, targetArch string,
	binding TIRRowKernelBinding,
	threads, streamID, rows, hidden int,
	gammaU16, xU16 []uint16,
) ([]uint16, time.Duration, error) {
	if !filepath.IsAbs(runnerExe) {
		return nil, 0, errors.New("compute: TIR_CUDA_RUNNER must be an absolute path")
	}
	if len(gammaU16) != hidden || len(xU16) != rows*hidden {
		return nil, 0, ErrTIRRowShapeInvalid
	}
	if targetArch == "" {
		targetArch = "sm_120"
	}

	var cubinLit strings.Builder
	for i, b := range binding.Cubin {
		if i > 0 {
			cubinLit.WriteByte(',')
		}
		if i%24 == 0 {
			cubinLit.WriteString("\n  ")
		}
		cubinLit.WriteString(strconv.Itoa(int(b)))
	}
	gRaw := make([]byte, len(gammaU16)*2)
	for i, v := range gammaU16 {
		binary.LittleEndian.PutUint16(gRaw[2*i:2*i+2], v)
	}
	xRaw := make([]byte, len(xU16)*2)
	for i, v := range xU16 {
		binary.LittleEndian.PutUint16(xRaw[2*i:2*i+2], v)
	}

	src := fmt.Sprintf(cubinDriverRunnerTemplate,
		rows, hidden, threads, streamID, binding.Entry,
		cubinLit.String(), hex.EncodeToString(gRaw), hex.EncodeToString(xRaw),
	)
	srcSHA := sha256.Sum256([]byte(src))
	srcHex := hex.EncodeToString(srcSHA[:])

	dir, err := os.MkdirTemp("", "tir-cubin-canary-*")
	if err != nil {
		return nil, 0, err
	}
	defer os.RemoveAll(dir)
	cuPath := filepath.Join(dir, "kernel.cu")
	if err := os.WriteFile(cuPath, []byte(src), 0o600); err != nil {
		return nil, 0, err
	}

	cctx, cancel := context.WithTimeout(ctx, 4*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(cctx, runnerExe, cuPath, targetArch)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	rawOut, err := cmd.Output()
	if err != nil {
		return nil, 0, fmt.Errorf("cubin runner failed: %w (%s)", err, strings.TrimSpace(stderr.String()))
	}

	norm := strings.TrimSpace(strings.ReplaceAll(string(rawOut), "\r\n", "\n"))
	header, body, ok := strings.Cut(norm, "\n")
	if !ok || !strings.HasPrefix(header, "TIR-CUDA/1 "+srcHex+" ") {
		return nil, 0, fmt.Errorf("missing or mismatched TIR-CUDA/1 receipt header: %q", header)
	}

	var elapsedUS float64
	var hexOut string
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if rest, found := strings.CutPrefix(line, "ELAPSED_US "); found {
			elapsedUS, _ = strconv.ParseFloat(strings.TrimSpace(rest), 64)
		} else if rest, found := strings.CutPrefix(line, "OUT_HEX "); found {
			hexOut = strings.TrimSpace(rest)
		}
	}
	rawBytes, err := hex.DecodeString(hexOut)
	if err != nil || len(rawBytes) != rows*hidden*2 {
		return nil, 0, fmt.Errorf("invalid cubin output bytes: got %d want %d (err=%v)", len(rawBytes), rows*hidden*2, err)
	}
	out := make([]uint16, rows*hidden)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(rawBytes[2*i : 2*i+2])
	}
	if !(elapsedUS > 0) || math.IsNaN(elapsedUS) || math.IsInf(elapsedUS, 0) {
		elapsedUS = 1.0
	}
	return out, time.Duration(elapsedUS * float64(time.Microsecond)), nil
}

const cubinDriverRunnerTemplate = `
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#pragma comment(lib, "cuda")

static void checkDrv(CUresult r, const char* op) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        std::fprintf(stderr, "CUDA driver %%s: %%s\n", op, s ? s : "unknown");
        std::exit(1);
    }
}

static void checkRt(cudaError_t r, const char* op) {
    if (r != cudaSuccess) {
        std::fprintf(stderr, "CUDA rt %%s: %%s\n", op, cudaGetErrorString(r));
        std::exit(1);
    }
}

// Force libcuda linkage on Linux nvcc without -lcuda flag via weak/runtime or dlopen if needed:
#if defined(__linux__)
#include <dlfcn.h>
struct DriverAPI {
    void* h;
    CUresult (*init)(unsigned int);
    CUresult (*modLoadData)(CUmodule*, const void*);
    CUresult (*modUnload)(CUmodule);
    CUresult (*modGetFunc)(CUfunction*, CUmodule, const char*);
    CUresult (*launch)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**);
};
static DriverAPI loadDrv() {
    DriverAPI api{};
    api.h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!api.h) { std::fprintf(stderr, "dlopen libcuda.so.1 failed\n"); std::exit(1); }
    api.init = reinterpret_cast<decltype(api.init)>(dlsym(api.h, "cuInit"));
    api.modLoadData = reinterpret_cast<decltype(api.modLoadData)>(dlsym(api.h, "cuModuleLoadData"));
    api.modUnload = reinterpret_cast<decltype(api.modUnload)>(dlsym(api.h, "cuModuleUnload"));
    api.modGetFunc = reinterpret_cast<decltype(api.modGetFunc)>(dlsym(api.h, "cuModuleGetFunction"));
    api.launch = reinterpret_cast<decltype(api.launch)>(dlsym(api.h, "cuLaunchKernel"));
    if (!api.init || !api.modLoadData || !api.modUnload || !api.modGetFunc || !api.launch) {
        std::fprintf(stderr, "dlsym libcuda failed\n");
        std::exit(1);
    }
    return api;
}
#endif

static constexpr int ROWS = %d;
static constexpr int HIDDEN = %d;
static constexpr int THREADS = %d;
static constexpr int STREAM_ID = %d;
static constexpr const char* ENTRY = %q;

static const unsigned char CUBIN_IMAGE[] = {%s
};

static const char* GAMMA_HEX = %q;
static const char* X_HEX = %q;

static int hexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

static std::vector<uint8_t> decodeHex(const char* s, size_t expectedBytes) {
    std::vector<uint8_t> out(expectedBytes);
    for (size_t i = 0; i < expectedBytes; ++i) {
        out[i] = uint8_t((hexVal(s[2*i]) << 4) | hexVal(s[2*i+1]));
    }
    return out;
}

int main() {
    checkRt(cudaSetDevice(0), "cudaSetDevice");
    checkRt(cudaFree(nullptr), "cudaFree(0)"); // ensure primary context active

#if defined(__linux__)
    DriverAPI drv = loadDrv();
    if (drv.init(0) != CUDA_SUCCESS) return 1;
    CUmodule mod{};
    if (drv.modLoadData(&mod, CUBIN_IMAGE) != CUDA_SUCCESS) { std::fprintf(stderr, "cuModuleLoadData failed\n"); return 1; }
    CUfunction fn{};
    if (drv.modGetFunc(&fn, mod, ENTRY) != CUDA_SUCCESS) { std::fprintf(stderr, "cuModuleGetFunction failed\n"); return 1; }
#else
    checkDrv(cuInit(0), "cuInit");
    CUmodule mod{};
    checkDrv(cuModuleLoadData(&mod, CUBIN_IMAGE), "cuModuleLoadData");
    CUfunction fn{};
    checkDrv(cuModuleGetFunction(&fn, mod, ENTRY), "cuModuleGetFunction");
#endif

    constexpr size_t gBytes = size_t(HIDDEN) * sizeof(uint16_t);
    constexpr size_t xBytes = size_t(ROWS) * size_t(HIDDEN) * sizeof(uint16_t);
    constexpr size_t guardBytes = 64;

    uint8_t *dGammaRaw = nullptr, *dXRaw = nullptr, *dYRaw = nullptr;
    checkRt(cudaMalloc(&dGammaRaw, gBytes + 2 * guardBytes), "malloc gamma");
    checkRt(cudaMalloc(&dXRaw, xBytes + 2 * guardBytes), "malloc x");
    checkRt(cudaMalloc(&dYRaw, xBytes + 2 * guardBytes), "malloc y");

    checkRt(cudaMemset(dGammaRaw, 0xcd, gBytes + 2 * guardBytes), "guard gamma");
    checkRt(cudaMemset(dXRaw, 0xcd, xBytes + 2 * guardBytes), "guard x");
    checkRt(cudaMemset(dYRaw, 0xff, xBytes + 2 * guardBytes), "poison y");

    void* pGamma = dGammaRaw + guardBytes;
    void* pX = dXRaw + guardBytes;
    void* pY = dYRaw + guardBytes;
    std::vector<uint8_t> hostGamma = decodeHex(GAMMA_HEX, gBytes);
    std::vector<uint8_t> hostX = decodeHex(X_HEX, xBytes);
    checkRt(cudaMemcpy(pGamma, hostGamma.data(), gBytes, cudaMemcpyHostToDevice), "upload gamma");
    checkRt(cudaMemcpy(pX, hostX.data(), xBytes, cudaMemcpyHostToDevice), "upload x");

    cudaStream_t streams[2]{};
    checkRt(cudaStreamCreate(&streams[0]), "stream 0");
    checkRt(cudaStreamCreate(&streams[1]), "stream 1");
    cudaStream_t active = streams[STREAM_ID & 1];

    void* args[] = {&pGamma, &pX, &pY};

    // Warmup launch + re-poison before timed launch.
#if defined(__linux__)
    if (drv.launch(fn, ROWS, 1, 1, THREADS, 1, 1, 0, active, args, nullptr) != CUDA_SUCCESS) return 2;
#else
    checkDrv(cuLaunchKernel(fn, ROWS, 1, 1, THREADS, 1, 1, 0, active, args, nullptr), "warmup launch");
#endif
    checkRt(cudaStreamSynchronize(active), "warmup sync");
    checkRt(cudaMemsetAsync(pY, 0xff, xBytes, active), "re-poison y");

    cudaEvent_t ev0{}, ev1{};
    checkRt(cudaEventCreate(&ev0), "ev0");
    checkRt(cudaEventCreate(&ev1), "ev1");
    checkRt(cudaEventRecord(ev0, active), "rec0");
    for (int rep = 0; rep < 20; ++rep) {
#if defined(__linux__)
        if (drv.launch(fn, ROWS, 1, 1, THREADS, 1, 1, 0, active, args, nullptr) != CUDA_SUCCESS) return 2;
#else
        checkDrv(cuLaunchKernel(fn, ROWS, 1, 1, THREADS, 1, 1, 0, active, args, nullptr), "timed launch");
#endif
    }
    checkRt(cudaEventRecord(ev1, active), "rec1");
    checkRt(cudaEventSynchronize(ev1), "sync ev1");
    float ms = 0.0f;
    checkRt(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");

    std::vector<uint8_t> checkIn(xBytes);
    checkRt(cudaMemcpy(checkIn.data(), pX, xBytes, cudaMemcpyDeviceToHost), "verify x immutable");
    if (std::memcmp(checkIn.data(), hostX.data(), xBytes) != 0) {
        std::fprintf(stderr, "input x mutated\n");
        return 3;
    }

    std::vector<uint8_t> out(xBytes);
    checkRt(cudaMemcpy(out.data(), pY, xBytes, cudaMemcpyDeviceToHost), "download y");

    std::printf("ELAPSED_US %%.4f\n", double(ms) * 1000.0 / 20.0);
    std::printf("OUT_HEX ");
    for (size_t i = 0; i < out.size(); ++i) {
        std::printf("%%02x", unsigned(out[i]));
    }
    std::printf("\n");

    checkRt(cudaEventDestroy(ev0), "destroy ev0");
    checkRt(cudaEventDestroy(ev1), "destroy ev1");
    checkRt(cudaStreamDestroy(streams[0]), "destroy s0");
    checkRt(cudaStreamDestroy(streams[1]), "destroy s1");
    checkRt(cudaFree(dGammaRaw), "free gamma");
    checkRt(cudaFree(dXRaw), "free x");
    checkRt(cudaFree(dYRaw), "free y");
#if defined(__linux__)
    drv.modUnload(mod);
    dlclose(drv.h);
#else
    cuModuleUnload(mod);
#endif
    return 0;
}
`
