package scorecard

import (
	"bytes"
	"fmt"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

type MemoryInput struct {
	DataFiles      map[string][]byte
	GoFiles        map[string][]byte
	DocFiles       map[string][]byte
	CLIRef         []byte
	AllPaths       map[string]bool
	StructuralDirs map[string]bool
}

func NewMemoryInput() *MemoryInput {
	return &MemoryInput{
		DataFiles:      map[string][]byte{},
		GoFiles:        map[string][]byte{},
		DocFiles:       map[string][]byte{},
		AllPaths:       map[string]bool{},
		StructuralDirs: map[string]bool{},
	}
}

func NeedsContent(relPath string) bool {
	p := strings.TrimPrefix(path.Clean(filepath.ToSlash(relPath)), "./")
	if p == CLIRefRel {
		return true
	}
	if strings.HasPrefix(p, DataDirRel+"/") && strings.Count(p, "/") == 2 && strings.HasSuffix(p, ".json") {
		return true
	}
	for _, rd := range rootDocs {
		if p == rd {
			return true
		}
	}
	if pathHasSkipPart(p) {
		return false
	}
	if (strings.HasPrefix(p, "internal/") || strings.HasPrefix(p, "cmd/")) &&
		strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
		return true
	}
	return strings.HasPrefix(p, "docs/") && strings.HasSuffix(p, ".md")
}

func (in *MemoryInput) AddPath(relPath string) {
	p := strings.TrimPrefix(path.Clean(filepath.ToSlash(relPath)), "./")
	if p == "" || p == "." {
		return
	}
	in.AllPaths[p] = true
	dir := path.Dir(p)
	for dir != "." && dir != "/" && dir != "" {
		in.AllPaths[dir] = true
		if (strings.HasPrefix(dir, "internal/") || strings.HasPrefix(dir, "cmd/")) && !pathHasSkipPart(dir) {
			in.StructuralDirs[normToken(path.Base(dir))] = true
		}
		dir = path.Dir(dir)
	}
}

func (in *MemoryInput) AddFile(relPath string, data []byte) {
	p := strings.TrimPrefix(path.Clean(filepath.ToSlash(relPath)), "./")
	if p == "" || p == "." {
		return
	}
	in.AddPath(p)
	if p == CLIRefRel {
		in.CLIRef = data
	}
	if strings.HasPrefix(p, DataDirRel+"/") && strings.Count(p, "/") == 2 && strings.HasSuffix(p, ".json") {
		in.DataFiles[path.Base(p)] = data
	}
	if len(data) > maxCorpusBytes {
		return
	}
	for _, rd := range rootDocs {
		if p == rd {
			in.DocFiles[p] = data
			return
		}
	}
	if pathHasSkipPart(p) {
		return
	}
	if (strings.HasPrefix(p, "internal/") || strings.HasPrefix(p, "cmd/")) &&
		strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
		in.GoFiles[p] = data
		return
	}
	if strings.HasPrefix(p, "docs/") && strings.HasSuffix(p, ".md") {
		in.DocFiles[p] = data
	}
}

func decodeMemoryJSON(name string, b []byte) (Value, string) {
	if !utf8.Valid(b) {
		return nil, fmt.Sprintf("cannot parse %s: 'utf-8' codec can't decode the file", name)
	}
	v, err := DecodeValue(b)
	if err != nil {
		return nil, fmt.Sprintf("cannot parse %s: %v", name, err)
	}
	return v, ""
}

func loadDataFromMemory(files map[string][]byte) (*Data, string) {
	if len(files) == 0 {
		return nil, "missing data directory: " + DataDirRel
	}
	metaBytes, ok := files["_meta.json"]
	if !ok {
		return nil, "cannot parse _meta.json: missing _meta.json"
	}
	metaV, msg := decodeMemoryJSON("_meta.json", metaBytes)
	if msg != "" {
		return nil, msg
	}
	metaDoc, ok := metaV.(*Object)
	if !ok {
		return nil, "_meta.json is not a JSON object"
	}
	out := &Data{Meta: orEmptyObject(get(metaDoc, "meta")), Families: orEmptyList(get(metaDoc, "families")), Rows: []*Object{}}
	names := make([]string, 0, len(files))
	for name := range files {
		if hasSuffixGlob(name, ".json") {
			names = append(names, name)
		}
	}
	sortPathNames(names)
	for _, name := range names {
		if strings.HasPrefix(name, "_") {
			continue
		}
		doc, msg := decodeMemoryJSON(name, files[name])
		if msg != "" {
			return nil, msg
		}
		docObj, _ := doc.(*Object)
		for _, r := range iterValue(orEmptyList(get(docObj, "rows"))) {
			if o, ok := r.(*Object); ok {
				if _, has := o.Get("_source_file"); !has {
					o.Set("_source_file", name)
				}
				out.Rows = append(out.Rows, o)
			}
		}
	}
	return out, ""
}

func loadTreeFromMemory(in *MemoryInput) *Tree {
	structural := make(map[string]bool, len(in.StructuralDirs))
	for k := range in.StructuralDirs {
		structural[k] = true
	}

	goPaths := make([]string, 0, len(in.GoFiles))
	for p := range in.GoFiles {
		goPaths = append(goPaths, p)
	}
	sort.Strings(goPaths)

	type fileTokens struct {
		raw    []byte
		tokens map[string]bool
	}
	results := make([]fileTokens, len(goPaths))
	var wg sync.WaitGroup
	next := make(chan int)
	workers := max(1, runtime.NumCPU())
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				raw := in.GoFiles[goPaths[i]]
				seen := map[string]bool{}
				identTokens(raw, func(t string) { seen[t] = true })
				results[i] = fileTokens{raw: raw, tokens: seen}
			}
		}()
	}
	for i := range goPaths {
		next <- i
	}
	close(next)
	wg.Wait()

	symFiles := map[string]int{}
	var blob bytes.Buffer
	first := true
	for _, ft := range results {
		if ft.tokens == nil {
			continue
		}
		for t := range ft.tokens {
			symFiles[t]++
		}
		if !first {
			blob.WriteByte(0)
		}
		first = false
		blob.Write(ft.raw)
	}

	for _, text := range in.DocFiles {
		headingIdents(text, func(t string) { structural[t] = true })
	}

	docVerbs := map[string]bool{}
	if cr := in.CLIRef; len(cr) > 0 {
		i := 0
		for i < len(cr) {
			if !(isAlnumASCII(cr[i]) || cr[i] == '-') {
				i++
				continue
			}
			j := i
			for j < len(cr) && (isAlnumASCII(cr[j]) || cr[j] == '-') {
				j++
			}
			docVerbs[normToken(string(cr[i:j]))] = true
			i = j
		}
	}

	goBlob := blob.Bytes()
	allPaths := in.AllPaths
	return &Tree{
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
			clean := strings.TrimPrefix(path.Clean(filepath.ToSlash(p)), "./")
			return clean == "." || allPaths[clean]
		},
		DocVerbs: docVerbs,
	}
}

func BuildFromMemory(in *MemoryInput) *Payload {
	data, msg := loadDataFromMemory(in.DataFiles)
	tree := loadTreeFromMemory(in)
	return BuildPayload("", data, tree, msg)
}
