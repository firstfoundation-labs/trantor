package gateway

import (
	"time"

	"firstfoundation.si/trantor/internal/metrics"
	"firstfoundation.si/trantor/internal/stepobs"
	"firstfoundation.si/trantor/pkg/phasetime"
)

func attachStepObservation() {
	stepobs.Attach()
	phasetime.SetEngineStepObserver(func(_ string, _ int, d time.Duration) {
		stepobs.Default.ObservePlannerStep(stepobs.StepKindStep, d)
	})
	metrics.SetSpanObserver(func(kind metrics.MicroSpanKind, d time.Duration) {
		stepobs.Default.ObserveEngineStep(string(kind), d)
	})
}
