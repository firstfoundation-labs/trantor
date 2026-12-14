//go:build !(cuda && cgo)

package compute

func AuxStreamStats() (forks, joins uint64, active bool) {
	return 0, 0, false
}
