package model

type familyAxisResolver struct {
	Name                 string
	Match                func(c *Config, family string) bool
	SkipDefaultHeadDim   bool
	ValidateHeadAndLoop  func(c *Config, h configJSONHints) error
	DefaultBlockTopology func(c *Config, family string) (BlockTopology, bool)
	SlidingWindowPattern func(family string) int
	ApplyAxes            func(c *Config, h configJSONHints, family string)
	ApplyLayerAttention  func(c *Config, family string)
	ResolveRopeThetas    func(c *Config, family string, fullTheta, localTheta *float64)
	ApplyMoEAxes         func(c *Config, h configJSONHints, family string)
}

var familyAxisResolvers = []familyAxisResolver{
	nanbeigeAxisResolver,
	gemmaAxisResolver,
	gptossAxisResolver,
	ergoAxisResolver,
	qwenAxisResolver,
	minimaxAxisResolver,
	olmo2AxisResolver,
	cohereAxisResolver,
	gptneoxAxisResolver,
	falconAxisResolver,
	mptAxisResolver,
	stablelmAxisResolver,
	mixtralAxisResolver,
}

func matchFamilyAxisResolvers(c *Config, family string) []familyAxisResolver {
	var matched []familyAxisResolver
	for _, r := range familyAxisResolvers {
		if r.Match(c, family) {
			matched = append(matched, r)
		}
	}
	return matched
}

func familySlidingWindowPattern(family string) int {
	for _, r := range familyAxisResolvers {
		if r.SlidingWindowPattern == nil {
			continue
		}
		if pattern := r.SlidingWindowPattern(family); pattern > 0 {
			return pattern
		}
	}
	return 0
}
