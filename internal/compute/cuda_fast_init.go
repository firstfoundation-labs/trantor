package compute

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

var (
	cudaFastInitMu        sync.Mutex
	cudaCompiledBuildArch string
)

const (
	DefaultCUDAModuleLoading  = "LAZY"
	DefaultCUDACacheMaxSize   = "4294967296"
	DefaultCUDAStackSizeBytes = 1024
)

type CUDAFastInitConfig struct {
	ModuleLoading    string
	CachePath        string
	CacheMaxSize     string
	CacheDisabled    bool
	NativeSM103      bool
	KeepDefaultStack bool
}

func parseCUDAFastInitBool(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

func EstimateCUDAStackReclaimBytes(smCount, maxThreadsPerSM int) int64 {
	if smCount <= 0 || maxThreadsPerSM <= 0 {
		return 0
	}
	return int64(smCount) * int64(maxThreadsPerSM) * DefaultCUDAStackSizeBytes
}

func parseCUDABuildArchToken(tok string) (cudaCC, bool) {
	s := strings.ToLower(strings.TrimSpace(tok))
	s = strings.TrimPrefix(s, "sm_")
	s = strings.TrimPrefix(s, "sm")
	s = strings.TrimPrefix(s, "compute_")
	if n := len(s); n > 0 && (s[n-1] == 'a' || s[n-1] == 'f') {
		s = s[:n-1]
	}
	v, err := strconv.Atoi(s)
	if err != nil || v < 10 || strconv.Itoa(v) != s {
		return cudaCC{}, false
	}
	return cudaCC{Major: v / 10, Minor: v % 10}, true
}

func parseCUDABuildArchSpec(spec string) (CUDABuildArches, bool) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return CUDABuildArches{}, false
	}
	fields := strings.FieldsFunc(spec, func(r rune) bool {
		return r == ',' || r == ';' || r == ' ' || r == '\t'
	})
	cubins := make([]cudaCC, 0, len(fields))
	for _, field := range fields {
		cc, ok := parseCUDABuildArchToken(field)
		if !ok {
			return CUDABuildArches{Cubins: []cudaCC{}}, true
		}
		cubins = append(cubins, cc)
	}
	return CUDABuildArches{Cubins: cubins}, true
}

func ResolveCUDABuildArches(getenv func(string) string) CUDABuildArches {
	if getenv == nil {
		getenv = os.Getenv
	}
	if build, ok := parseCUDABuildArchSpec(getenv("TRANTOR_CUDA_ARCH")); ok {
		return build
	}
	if build, ok := parseCUDABuildArchSpec(cudaCompiledBuildArch); ok {
		return build
	}
	ptx := cudaPTXFloor
	return CUDABuildArches{
		Cubins:   append([]cudaCC(nil), cudaEmbeddedArches...),
		PTXFloor: &ptx,
	}
}

func ResolveCUDAFastInitConfig(getenv func(string) string, userCacheDir func() (string, error)) CUDAFastInitConfig {
	if getenv == nil {
		getenv = os.Getenv
	}
	if userCacheDir == nil {
		userCacheDir = os.UserCacheDir
	}
	cfg := CUDAFastInitConfig{
		ModuleLoading:    getenv("CUDA_MODULE_LOADING"),
		CachePath:        getenv("CUDA_CACHE_PATH"),
		CacheMaxSize:     getenv("CUDA_CACHE_MAXSIZE"),
		CacheDisabled:    getenv("CUDA_CACHE_DISABLE") == "1",
		NativeSM103:      IsNativeSM103Build(ResolveCUDABuildArches(getenv)),
		KeepDefaultStack: parseCUDAFastInitBool(getenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK")) || parseCUDAFastInitBool(getenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK")),
	}
	if cfg.ModuleLoading == "" {
		cfg.ModuleLoading = DefaultCUDAModuleLoading
	}
	if !cfg.CacheDisabled {
		if cfg.CachePath == "" {
			if base, err := userCacheDir(); err == nil && base != "" {
				cfg.CachePath = filepath.Join(base, "trantor", "cuda-cache")
			} else {
				cfg.CachePath = filepath.Join(os.TempDir(), "trantor-cuda-cache")
			}
		}
		if cfg.CacheMaxSize == "" {
			cfg.CacheMaxSize = DefaultCUDACacheMaxSize
		}
	}
	if cfg.KeepDefaultStack && os.Getenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK") == "" {
		_ = os.Setenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK", "1")
	}
	return cfg
}

func ApplyCUDAFastInitEnv() CUDAFastInitConfig {
	cudaFastInitMu.Lock()
	defer cudaFastInitMu.Unlock()
	cfg := ResolveCUDAFastInitConfig(os.Getenv, os.UserCacheDir)
	if os.Getenv("CUDA_MODULE_LOADING") == "" && cfg.ModuleLoading != "" {
		_ = os.Setenv("CUDA_MODULE_LOADING", cfg.ModuleLoading)
	}
	if !cfg.CacheDisabled {
		if os.Getenv("CUDA_CACHE_PATH") == "" && cfg.CachePath != "" {
			_ = os.MkdirAll(cfg.CachePath, 0o755)
			_ = os.Setenv("CUDA_CACHE_PATH", cfg.CachePath)
		}
		if os.Getenv("CUDA_CACHE_MAXSIZE") == "" && cfg.CacheMaxSize != "" {
			_ = os.Setenv("CUDA_CACHE_MAXSIZE", cfg.CacheMaxSize)
		}
	}
	if cfg.KeepDefaultStack && os.Getenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK") == "" {
		_ = os.Setenv("TRANTOR_CUDA_KEEP_DEFAULT_STACK", "1")
	}
	return cfg
}

func IsNativeSM103Build(build CUDABuildArches) bool {
	if build.Cubins == nil && build.PTXFloor == nil {
		build = ResolveCUDABuildArches(os.Getenv)
	}
	return build.classify(cudaCC{Major: 10, Minor: 3}) == CUDANative
}
