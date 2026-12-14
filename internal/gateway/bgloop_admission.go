package gateway

import (
	"context"

	"firstfoundation.si/trantor/internal/bgloop"
)

func AdmitBackgroundWake(controller *AdmissionController, tokens int) func(context.Context, bgloop.WakeRequest) (func(), error) {
	return func(ctx context.Context, wake bgloop.WakeRequest) (func(), error) {
		if controller == nil {
			return nil, nil
		}
		lease, err := controller.Acquire(ctx, SeqRequest{TraceID: "bgloop-wake:" + wake.Job.JobID(), Tokens: tokens})
		if err != nil {
			return nil, err
		}
		return lease.Release, nil
	}
}
