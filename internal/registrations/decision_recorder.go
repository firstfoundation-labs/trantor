package registrations

import (
	"firstfoundation.si/trantor/internal/gitgate"
	"firstfoundation.si/trantor/internal/witness"
)

func init() {
	// Attach the decisions side-ref sink to gitgate in the default trantor binary.
	gitgate.Default.SetRecorder(witness.NewRecorder())
}
