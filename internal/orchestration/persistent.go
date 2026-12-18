package orchestration

const PersistentPlanSchema = "trantor-persistent-plan/1"

const (
	PersistentGeometryDepthFirst = "depth_first"
	PersistentContrastBreadth    = "ultracode"
	PersistentWorkerRoleID       = "persistent-depth-worker"
	PersistentWorkerRolePurpose  = "depth-first iterative solve, verify, critique, and refine under durable deadline"
)

type PersistentPlan struct {
	Schema           string `json:"schema"`
	Geometry         string `json:"geometry"`
	MaxWallSeconds   int64  `json:"max_wall_seconds"`
	MaxPasses        int    `json:"max_passes"`
	CritiquePasses   int    `json:"critique_passes"`
	VerifyRequired   bool   `json:"verify_required"`
	CompactionAnchor bool   `json:"compaction_anchor"`
	ClockTool        bool   `json:"clock_tool"`
	NotesTool        bool   `json:"notes_tool"`
	Resumable        bool   `json:"resumable"`
	ContrastBreadth  string `json:"contrast_breadth"`
}

func DefaultPersistentPlan() *PersistentPlan {
	return &PersistentPlan{
		Schema:           PersistentPlanSchema,
		Geometry:         PersistentGeometryDepthFirst,
		MaxWallSeconds:   1800,
		MaxPasses:        6,
		CritiquePasses:   1,
		VerifyRequired:   true,
		CompactionAnchor: true,
		ClockTool:        true,
		NotesTool:        true,
		Resumable:        true,
		ContrastBreadth:  PersistentContrastBreadth,
	}
}
