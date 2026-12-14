package bench

import "os"

func hardwareLabel() string {
	if hw := os.Getenv("TRANTOR_BENCH_HW"); hw != "" {
		return hw
	}
	return "unspecified (set TRANTOR_BENCH_HW to name the host)"
}
