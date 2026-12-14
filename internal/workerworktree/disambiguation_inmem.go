package workerworktree

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"firstfoundation.si/trantor/internal/conceptcatalog"
	"firstfoundation.si/trantor/internal/conceptcatalog/scorecard"
)

type disambiguationMemCorpus struct {
	files    map[string][]byte
	allPaths map[string]bool
	allDirs  map[string]bool
}

func computeDisambiguationWitnessInMemory(ctx context.Context, repo, treeID string, w DisambiguationWitness, setSubphase func(string)) (DisambiguationWitness, bool) {
	setSubphase("extract-archive")
	corpus, err := readDisambiguationCorpusInMemory(ctx, repo, treeID)
	if err != nil {
		w.Detail = fmt.Sprintf("materialize candidate tree: %v", err)
		return w, false
	}
	setSubphase("concept-invariant")
	inv, err := checkInvariantInMemory(ctx, corpus, setSubphase)
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	w.Fresh = inv.Freshness.Fresh
	w.SemanticValid = inv.SemanticValid
	w.CriticalClean = inv.CriticalClean
	w.ClarityDebt = inv.ClarityDebt
	w.Coverage = inv.Coverage
	w.CoverageDebt = inv.CoverageDebt
	w.FamilyCoverage = inv.FamilyCoverage
	w.Detail = inv.Detail
	return w, true
}

func readDisambiguationCorpusInMemory(ctx context.Context, repo, treeID string) (*disambiguationMemCorpus, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	listing, err := listDisambiguationTree(ctx, repo, treeID)
	if err != nil {
		return nil, err
	}
	entries, err := parseDisambiguationTree(listing)
	if err != nil {
		return nil, err
	}
	out := &disambiguationMemCorpus{
		files:    make(map[string][]byte),
		allPaths: make(map[string]bool, len(entries)),
		allDirs:  make(map[string]bool),
	}
	selected := make([]disambiguationTreeEntry, 0, len(entries))
	for _, entry := range entries {
		p := strings.TrimPrefix(filepath.ToSlash(entry.Path), "./")
		out.allPaths[p] = true
		for dir := filepath.ToSlash(filepath.Dir(p)); dir != "." && dir != "/" && dir != ""; dir = filepath.ToSlash(filepath.Dir(dir)) {
			if out.allDirs[dir] {
				break
			}
			out.allDirs[dir] = true
		}
		if !disambiguationCorpusPath(p, entry.Size) {
			continue
		}
		if _, err := disambiguationTarget("root", p); err != nil {
			return nil, err
		}
		entry.Path = p
		selected = append(selected, entry)
	}
	bodies := make([][]byte, len(selected))
	if err := forEachBounded(ctx, disambiguationWriteWorkers, len(selected), func(ctx context.Context, i int) error {
		entry := selected[i]
		body, err := readDisambiguationObject(ctx, repo, entry.ObjectID)
		if err != nil {
			return fmt.Errorf("read %s: %w", entry.Path, err)
		}
		if int64(len(body)) != entry.Size {
			return fmt.Errorf("read %s: blob size %d, want %d", entry.Path, len(body), entry.Size)
		}
		bodies[i] = body
		return nil
	}); err != nil {
		return nil, err
	}
	for i, entry := range selected {
		out.files[entry.Path] = bodies[i]
	}
	return out, nil
}

func checkInvariantInMemory(ctx context.Context, corpus *disambiguationMemCorpus, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	return checkInvariantInMemoryWithCoalesce(ctx, corpus, nil, setSubphase)
}

// landgate:noreader
func checkInvariantInMemoryWithCoalesce(ctx context.Context, corpus *disambiguationMemCorpus, coalesce map[string]string, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	setSubphase("scorecard-command")
	data, loadErr := loadDisambiguationDataInMemory(corpus)
	var tree *scorecard.Tree
	if loadErr == "" {
		tree = loadDisambiguationTreeInMemoryWithCoalesce(corpus, coalesce)
	}
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	payload := scorecard.BuildPayload("", data, tree, loadErr)
	docFiles, err := payload.DocFolder("")
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	payloadBytes, err := json.Marshal(payload.Summary())
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}

	setSubphase("generated-freshness")
	fresh := conceptcatalog.FreshnessResult{Fresh: true, Regenerate: conceptcatalog.RegenerateCommand}
	for _, artifact := range []struct {
		tracked string
		name    string
	}{
		{tracked: conceptcatalog.GeneratedReadme, name: "README.md"},
		{tracked: conceptcatalog.GeneratedIndex, name: "INDEX.md"},
	} {
		expected, ok := docFiles[artifact.name]
		if !ok {
			return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s", artifact.name)
		}
		actual, ok := corpus.files[artifact.tracked]
		if !ok || !bytes.Equal(normalizeDisambiguationNewlines(actual), normalizeDisambiguationNewlines(expected)) {
			fresh.Fresh = false
			fresh.StalePaths = append(fresh.StalePaths, artifact.tracked)
		}
	}
	sort.Strings(fresh.StalePaths)

	inv := conceptcatalog.InvariantResult{
		Freshness: fresh, SemanticValid: true, CriticalClean: true, FamilyCoverage: map[string]float64{},
	}
	setSubphase("catalog-validation")
	cat, catErr := loadDisambiguationCatalogInMemory(corpus)
	if catErr != nil {
		inv.SemanticValid = false
		inv.Detail = catErr.Error()
	} else if diagnostics := conceptcatalog.Validate(cat); len(diagnostics) > 0 {
		inv.SemanticValid = false
		encoded, _ := json.Marshal(diagnostics)
		inv.Detail = string(encoded)
	}

	setSubphase("scorecard-decode")
	var decoded struct {
		OK     bool   `json:"ok"`
		Reason string `json:"reason"`
		Corpus struct {
			CoverageDebt int `json:"coverage_debt"`
			ClarityDebt  int `json:"clarity_defects"`
			Coverage     struct {
				CoveragePct float64 `json:"coverage_pct"`
				PerFamily   []struct {
					Family     string `json:"family"`
					Discovered int    `json:"discovered"`
					Covered    int    `json:"covered"`
				} `json:"per_family"`
			} `json:"coverage"`
		} `json:"corpus"`
	}
	if err := json.Unmarshal(payloadBytes, &decoded); err != nil {
		return inv, fmt.Errorf("decode scorecard: %w", err)
	}
	inv.ClarityDebt = decoded.Corpus.ClarityDebt
	inv.CriticalClean = inv.SemanticValid && inv.ClarityDebt == 0
	inv.Coverage = decoded.Corpus.Coverage.CoveragePct
	inv.CoverageDebt = decoded.Corpus.CoverageDebt
	for _, family := range decoded.Corpus.Coverage.PerFamily {
		if family.Discovered > 0 {
			inv.FamilyCoverage[family.Family] = 100 * float64(family.Covered) / float64(family.Discovered)
		}
	}
	if !decoded.OK && inv.Detail == "" {
		inv.Detail = decoded.Reason
	}
	return inv, nil
}

func loadDisambiguationDataInMemory(corpus *disambiguationMemCorpus) (*scorecard.Data, string) {
	prefix := conceptcatalog.DataRel + "/"
	if !corpus.allDirs[conceptcatalog.DataRel] {
		return nil, "missing data directory: " + conceptcatalog.DataRel
	}
	metaRaw, ok := corpus.files[prefix+"_meta.json"]
	if !ok {
		return nil, fmt.Sprintf("cannot parse _meta.json: [Errno 2] No such file or directory: '%s_meta.json'", prefix)
	}
	if !utf8.Valid(metaRaw) {
		return nil, "cannot parse _meta.json: 'utf-8' codec can't decode the file"
	}
	metaVal, err := scorecard.DecodeValue(metaRaw)
	if err != nil {
		return nil, fmt.Sprintf("cannot parse _meta.json: %v", err)
	}
	metaDoc, ok := metaVal.(*scorecard.Object)
	if !ok {
		return nil, "_meta.json is not a JSON object"
	}
	metaField, _ := metaDoc.Get("meta")
	if metaField == nil {
		metaField = &scorecard.Object{}
	}
	famField, _ := metaDoc.Get("families")
	if famField == nil {
		famField = []scorecard.Value{}
	}
	out := &scorecard.Data{Meta: metaField, Families: famField, Rows: []*scorecard.Object{}}
	var names []string
	for p := range corpus.files {
		if !strings.HasPrefix(p, prefix) {
			continue
		}
		rest := strings.TrimPrefix(p, prefix)
		if strings.Contains(rest, "/") {
			continue
		}
		if strings.HasSuffix(strings.ToLower(rest), ".json") {
			names = append(names, rest)
		}
	}
	if runtime.GOOS == "windows" {
		sort.SliceStable(names, func(i, j int) bool { return strings.ToLower(names[i]) < strings.ToLower(names[j]) })
	} else {
		sort.Strings(names)
	}
	for _, name := range names {
		if strings.HasPrefix(name, "_") {
			continue
		}
		raw := corpus.files[prefix+name]
		if !utf8.Valid(raw) {
			return nil, fmt.Sprintf("cannot parse %s: 'utf-8' codec can't decode the file", name)
		}
		docVal, err := scorecard.DecodeValue(raw)
		if err != nil {
			return nil, fmt.Sprintf("cannot parse %s: %v", name, err)
		}
		docObj, _ := docVal.(*scorecard.Object)
		if docObj == nil {
			continue
		}
		rowsVal, _ := docObj.Get("rows")
		rowsList, _ := rowsVal.([]scorecard.Value)
		for _, r := range rowsList {
			if o, ok := r.(*scorecard.Object); ok {
				if _, has := o.Get("_source_file"); !has {
					o.Set("_source_file", name)
				}
				out.Rows = append(out.Rows, o)
			}
		}
	}
	return out, ""
}

func loadDisambiguationCatalogInMemory(corpus *disambiguationMemCorpus) (conceptcatalog.Catalog, error) {
	prefix := conceptcatalog.DataRel + "/"
	c := conceptcatalog.Catalog{Dir: conceptcatalog.DataRel}
	metaPath := prefix + "_meta.json"
	metaRaw, ok := corpus.files[metaPath]
	if !ok {
		return c, os.ErrNotExist
	}
	if err := json.Unmarshal(metaRaw, &c.Meta); err != nil {
		return c, fmt.Errorf("%s: %w", metaPath, err)
	}
	var rowPaths []string
	for p := range corpus.files {
		if !strings.HasPrefix(p, prefix) {
			continue
		}
		rest := strings.TrimPrefix(p, prefix)
		if !strings.Contains(rest, "/") && strings.HasPrefix(rest, "rows-") && strings.HasSuffix(rest, ".json") {
			rowPaths = append(rowPaths, p)
		}
	}
	sort.Strings(rowPaths)
	for _, p := range rowPaths {
		var x struct {
			Rows []conceptcatalog.Row `json:"rows"`
		}
		if err := json.Unmarshal(corpus.files[p], &x); err != nil {
			return c, fmt.Errorf("%s: %w", p, err)
		}
		for i := range x.Rows {
			x.Rows[i].Source = p
			x.Rows[i].Index = i
		}
		c.Rows = append(c.Rows, x.Rows...)
	}
	return c, nil
}

func loadDisambiguationTreeInMemory(corpus *disambiguationMemCorpus) *scorecard.Tree {
	return loadDisambiguationTreeInMemoryWithCoalesce(corpus, nil)
}

// landgate:noreader
func loadDisambiguationTreeInMemoryWithCoalesce(corpus *disambiguationMemCorpus, coalesce map[string]string) *scorecard.Tree {
	structural := map[string]bool{}
	for d := range corpus.allDirs {
		if !strings.HasPrefix(d, "internal/") && !strings.HasPrefix(d, "cmd/") {
			continue
		}
		if disambiguationHasSkipPart(d) {
			continue
		}
		structural[disambigNormToken(filepath.Base(d))] = true
	}
	var goPaths []string
	for p := range corpus.files {
		if (!strings.HasPrefix(p, "internal/") && !strings.HasPrefix(p, "cmd/")) || disambiguationHasSkipPart(p) {
			continue
		}
		if strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
			goPaths = append(goPaths, p)
		}
	}
	sort.Strings(goPaths)
	symFiles := map[string]int{}
	var blob bytes.Buffer
	first := true
	if len(coalesce) == 0 {
		for _, p := range goPaths {
			raw := corpus.files[p]
			if len(raw) > disambiguationMaxCorpusBytes {
				continue
			}
			seen := map[string]bool{}
			disambigIdentTokens(raw, func(t string) { seen[t] = true })
			for t := range seen {
				symFiles[t]++
			}
			if !first {
				blob.WriteByte(0)
			}
			first = false
			blob.Write(raw)
		}
	} else {
		groupSeen := make(map[string]map[string]bool, len(goPaths))
		for _, p := range goPaths {
			raw := corpus.files[p]
			if len(raw) > disambiguationMaxCorpusBytes {
				continue
			}
			group := p
			if parent, ok := coalesce[p]; ok && parent != "" {
				group = parent
			}
			seen := groupSeen[group]
			if seen == nil {
				seen = map[string]bool{}
				groupSeen[group] = seen
			}
			disambigIdentTokens(raw, func(t string) { seen[t] = true })
			if !first {
				blob.WriteByte(0)
			}
			first = false
			blob.Write(raw)
		}
		for _, seen := range groupSeen {
			for t := range seen {
				symFiles[t]++
			}
		}
	}
	rootDocs := map[string]bool{
		"CLAIMS.md": true, "ARCHITECTURE.md": true, "README.md": true,
		"AGENTS.md": true, "INDEX.md": true, "GLOSSARY.md": true,
	}
	for p, raw := range corpus.files {
		if len(raw) > disambiguationMaxCorpusBytes {
			continue
		}
		isDoc := rootDocs[p] || (strings.HasPrefix(p, "docs/") && !disambiguationHasSkipPart(p) && strings.HasSuffix(strings.ToLower(p), ".md"))
		if !isDoc {
			continue
		}
		disambigHeadingIdents(raw, func(t string) { structural[t] = true })
	}
	docVerbs := map[string]bool{}
	if cr, ok := corpus.files["docs/cli-reference.md"]; ok {
		i := 0
		for i < len(cr) {
			if !(disambigIsAlnum(cr[i]) || cr[i] == '-') {
				i++
				continue
			}
			j := i
			for j < len(cr) && (disambigIsAlnum(cr[j]) || cr[j] == '-') {
				j++
			}
			docVerbs[disambigNormToken(string(cr[i:j]))] = true
			i = j
		}
	}
	goBlob := blob.Bytes()
	return &scorecard.Tree{
		SymFiles:   symFiles,
		Structural: structural,
		InTree: func(tok string) bool {
			if tok == "" {
				return false
			}
			if _, ok := symFiles[tok]; ok {
				return true
			}
			return structural[tok]
		},
		WirePresent: func(key string) bool {
			return key != "" && !strings.Contains(key, "\x00") && bytes.Contains(goBlob, []byte(key))
		},
		Exists: func(p string) bool {
			if p == "" {
				return false
			}
			clean := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(filepath.FromSlash(p))), "./")
			return corpus.allPaths[clean] || corpus.allDirs[clean]
		},
		DocVerbs: docVerbs,
	}
}

func disambiguationHasSkipPart(p string) bool {
	for _, part := range strings.Split(filepath.ToSlash(p), "/") {
		if disambiguationSkipDir[part] {
			return true
		}
	}
	return false
}

func disambigIsAlnum(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}

func disambigNormToken(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'A' && c <= 'Z':
			b.WriteByte(c + 'a' - 'A')
		case c >= 'a' && c <= 'z' || c >= '0' && c <= '9':
			b.WriteByte(c)
		}
	}
	return b.String()
}

func disambigIdentTokens(b []byte, emit func(string)) {
	i := 0
	for i < len(b) {
		c := b[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z') {
			i++
			continue
		}
		j := i + 1
		for j < len(b) && (disambigIsAlnum(b[j]) || b[j] == '_') {
			j++
		}
		out := make([]byte, 0, j-i)
		for k := i; k < j; k++ {
			ch := b[k]
			switch {
			case ch >= 'A' && ch <= 'Z':
				out = append(out, ch+'a'-'A')
			case ch == '_':
			default:
				out = append(out, ch)
			}
		}
		emit(string(out))
		i = j
	}
}

func disambigHeadingIdents(text []byte, emit func(string)) {
	s := strings.ReplaceAll(string(text), "\r\n", "\n")
	for _, line := range strings.Split(s, "\n") {
		k := 0
		for k < len(line) && line[k] == '#' {
			k++
		}
		if k < 1 || k > 4 || k >= len(line) {
			continue
		}
		r, _ := utf8.DecodeRuneInString(line[k:])
		if !unicode.IsSpace(r) {
			continue
		}
		disambigIdentTokens([]byte(line[k:]), emit)
	}
}
