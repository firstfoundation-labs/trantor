package model

type tensorReq struct {
	canonical string
	aliases   []string
	optional  bool
}

func (r tensorReq) candidates() []string {
	return append([]string{r.canonical}, r.aliases...)
}

// resolve returns the first candidate present in the manifest, or ("", false).
func (r tensorReq) resolve(man map[string]tensorMeta) (string, bool) {
	for _, name := range r.candidates() {
		if _, ok := man[name]; ok {
			return name, true
		}
	}
	return "", false
}

type resolverSpec struct {
	family   string
	globals  []tensorReq
	perLayer func(layer int) []tensorReq
}

type Resolution struct {
	Family   string
	Resolved map[string]string
}

func (r *Resolution) SourceFor(canonical string) string { return r.Resolved[canonical] }

func ResolveTensorNames(cfg Config, manifest map[string]tensorMeta) (*Resolution, error) {
	return ResolveTensorNamesDeclarative(cfg, manifest)
}

func resolveAgainstSpec(spec resolverSpec, numLayers int, manifest map[string]tensorMeta) (*Resolution, error) {
	reqs := append([]tensorReq(nil), spec.globals...)
	if spec.perLayer != nil {
		for l := 0; l < numLayers; l++ {
			reqs = append(reqs, spec.perLayer(l)...)
		}
	}
	return resolveTensorReqList(spec.family, reqs, manifest)
}

func isDeepSeekV4(cfg Config) bool {
	if cfg.archFamilyHas("v4") {
		return true
	}
	_, _, ok := cfg.V4CompressionRates()
	return ok
}
