package engine

import (
	"context"
	"os"

	"firstfoundation.si/trantor/pkg/enginekit"
	"firstfoundation.si/trantor/pkg/enginekit/runtime"
)

func OpenRuntime(ctx context.Context) (*runtime.Runtime, error) {
	cfg := runtime.Config{
		Backend:       runtime.BackendCUDA,
		ModelPath:     os.Getenv("TRANTOR_MODEL_PATH"),
		GGUFPath:      os.Getenv("TRANTOR_GGUF_PATH"),
		ContextWindow: 32768,
		MaxBatchSize:  8,
		KVBudgetMB:    12288,
	}
	rt, err := runtime.Open(ctx, cfg)
	if err != nil {
		cfg.Backend = runtime.BackendAuto
		return runtime.Open(ctx, cfg)
	}
	return rt, nil
}

func NewHooks(ctx context.Context) (enginekit.Hooks, func() error, error) {
	rt, err := OpenRuntime(ctx)
	if err != nil {
		return enginekit.Hooks{}, nil, err
	}
	return rt.Hooks(), rt.Close, nil
}
