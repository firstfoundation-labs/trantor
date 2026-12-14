package gateway

import "firstfoundation.si/trantor/pkg/anthropicbridge"

type StopHoldbackBuffer = anthropicbridge.StopHoldbackBuffer

// NewStopHoldbackBuffer creates an incremental holdback buffer for the specified stop sequences.
func NewStopHoldbackBuffer(stops []string) *StopHoldbackBuffer {
	return anthropicbridge.NewStopHoldbackBuffer(stops)
}
