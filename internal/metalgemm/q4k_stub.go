//go:build !darwin || !arm64 || !cgo

package metalgemm

func UploadQ6KGoOwned(raw []byte, out, in int) *Q6KWeight { return nil }

func FusedMLPWithActivationWithEventsErr(gate, up, down *Q4KWeight, x, y []float32, act FusedActivation, observation *ExecutionObservation) (bool, error) {
	return false, nil
}

func FusedMLPWithActivationWithEvents(gate, up, down *Q4KWeight, x, y []float32, act FusedActivation, observation *ExecutionObservation) bool {
	return false
}

func FusedMLPWithActivation(gate, up, down *Q4KWeight, x, y []float32, act FusedActivation) bool {
	return false
}

func FusedMLPQ6DownWithActivationWithEventsErr(gate, up *Q4KWeight, down *Q6KWeight, x, y []float32, act FusedActivation, observation *ExecutionObservation) (bool, error) {
	return false, nil
}

func FusedMLPQ6DownWithActivationWithEvents(gate, up *Q4KWeight, down *Q6KWeight, x, y []float32, act FusedActivation, observation *ExecutionObservation) bool {
	return false
}

func FusedMLPQ6DownWithActivation(gate, up *Q4KWeight, down *Q6KWeight, x, y []float32, act FusedActivation) bool {
	return false
}
