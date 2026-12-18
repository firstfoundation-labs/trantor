package compute

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
)

var DefaultEightSeamPackages = []string{
	"cubinelf",
	"cubinjit",
	"layoutcontract",
	"mslaudit",
	"sasscorpus",
	"sassprobe",
	"sassaudit",
	"sassmodel",
}

var antiSiloModelTokens = []string{
	"qwen4",
	"qwen38",
	"qwen35",
	"qwen3",
	"inkling2",
	"inkling",
	"v41",
	"deepseek",
	"glm5",
	"glm",
	"minimax",
	"kimi",
	"gemma4",
	"gemma",
	"llama",
}

var antiSiloCanonicalOpTokens = []string{
	"rmsnorm",
	"swiglu",
	"rope",
	"gemv",
	"gemm",
	"q4k",
	"q4_k",
	"q6k",
	"q6_k",
	"q80",
	"q8_0",
	"nvfp4",
	"fp6",
	"fp8",
	"qmma",
	"gelu",
	"kv6",
	"kv_6bit",
	"attention",
	"attend",
	"flash",
	"argmax",
	"moe",
	"expert",
	"gdn",
	"lm_head",
	"lmhead",
	"prefill",
	"decode",
	"verify_rows",
	"norm",
	"matmul",
}

var antiSiloKernelExtensions = map[string]bool{
	".cu":    true,
	".cuh":   true,
	".comp":  true,
	".glsl":  true,
	".metal": true,
	".m":     true,
	".hip":   true,
	".go":    true,
}

type AntiSiloViolation struct {
	Path        string `json:"path"`
	ModelToken  string `json:"model_token"`
	OpToken     string `json:"op_token"`
	Reason      string `json:"reason"`
	Remediation string `json:"remediation"`
}

type AntiSiloLintOptions struct {
	BaselineFiles map[string]bool
	IncludeDirs   []string
}

type AntiSiloReport struct {
	ScannedFiles       int                 `json:"scanned_files"`
	GrandfatheredCount int                 `json:"grandfathered_count"`
	Violations         []AntiSiloViolation `json:"violations,omitempty"`
	Passed             bool                `json:"passed"`
}

type SeamPackageDrift struct {
	Package    string `json:"package"`
	LabFiles   int    `json:"lab_files"`
	LabLOC     int    `json:"lab_loc"`
	TIRFiles   int    `json:"tir_files"`
	TIRLOC     int    `json:"tir_loc"`
	LOCDelta   int    `json:"loc_delta"`
	LabPresent bool   `json:"lab_present"`
	TIRPresent bool   `json:"tir_present"`
}

type EightSeamDriftReport struct {
	LabRoot          string             `json:"lab_root"`
	TIRRoot          string             `json:"tir_root"`
	TIRAvailable     bool               `json:"tir_available"`
	Packages         []SeamPackageDrift `json:"packages"`
	TotalLabLOC      int                `json:"total_lab_loc"`
	TotalTIRLOC      int                `json:"total_tir_loc"`
	TotalNetDriftLOC int                `json:"total_net_drift_loc"`
}

func normalizeAntiSiloPath(p string) string {
	// Baselines can come from a different host. filepath.ToSlash treats
	// backslashes as ordinary characters on Unix.
	s := strings.ReplaceAll(strings.TrimSpace(p), "\\", "/")
	if s == "" {
		return ""
	}
	return path.Clean(s)
}

func isAntiSiloKernelFile(normalizedPath string) bool {
	base := strings.ToLower(filepath.Base(normalizedPath))
	if strings.HasSuffix(base, "_test.go") {
		return false
	}
	ext := strings.ToLower(filepath.Ext(base))
	return antiSiloKernelExtensions[ext]
}

func isAlphaNumASCII(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')
}

func matchDelimitedToken(stem, tok string) bool {
	if tok == "" || len(tok) > len(stem) {
		return false
	}
	offset := 0
	for {
		idx := strings.Index(stem[offset:], tok)
		if idx < 0 {
			return false
		}
		start := offset + idx
		end := start + len(tok)
		leftOK := start == 0 || !isAlphaNumASCII(stem[start-1])
		rightOK := end == len(stem) || !isAlphaNumASCII(stem[end])
		if leftOK && rightOK {
			return true
		}
		offset = start + 1
		if offset >= len(stem) {
			return false
		}
	}
}

func findFirstToken(stem string, tokens []string) string {
	for _, tok := range tokens {
		if matchDelimitedToken(stem, tok) {
			return tok
		}
	}
	return ""
}

func LintAntiSiloPaths(paths []string, opts AntiSiloLintOptions) AntiSiloReport {
	baseline := make(map[string]bool, len(opts.BaselineFiles))
	for k, v := range opts.BaselineFiles {
		if v {
			baseline[normalizeAntiSiloPath(k)] = true
		}
	}

	normalized := make([]string, 0, len(paths))
	seen := make(map[string]bool, len(paths))
	for _, p := range paths {
		np := normalizeAntiSiloPath(p)
		if np != "" && !seen[np] {
			normalized = append(normalized, np)
			seen[np] = true
		}
	}
	sort.Strings(normalized)

	rep := AntiSiloReport{Passed: true}
	for _, np := range normalized {
		if !isAntiSiloKernelFile(np) {
			continue
		}
		rep.ScannedFiles++
		base := strings.ToLower(filepath.Base(np))
		ext := strings.ToLower(filepath.Ext(base))
		stem := strings.TrimSuffix(base, ext)

		modelTok := findFirstToken(stem, antiSiloModelTokens)
		if modelTok == "" {
			continue
		}
		opTok := findFirstToken(stem, antiSiloCanonicalOpTokens)
		if opTok == "" {
			continue
		}
		if baseline[np] {
			rep.GrandfatheredCount++
			continue
		}
		rep.Violations = append(rep.Violations, AntiSiloViolation{
			Path:       np,
			ModelToken: modelTok,
			OpToken:    opTok,
			Reason: fmt.Sprintf(
				"model-siloed kernel path matches model token %q and canonical op token %q",
				modelTok, opTok,
			),
			Remediation: fmt.Sprintf(
				"rename to a model-agnostic canonical op kernel for %q and register via OpDispatchRegistry / HotReloadGenericBridge",
				opTok,
			),
		})
	}
	rep.Passed = len(rep.Violations) == 0
	return rep
}

func ScanAntiSiloRepo(repoRoot string, opts AntiSiloLintOptions) (AntiSiloReport, error) {
	if strings.TrimSpace(repoRoot) == "" {
		return AntiSiloReport{}, fmt.Errorf("compute: antisilo repo root is empty")
	}
	if info, err := os.Stat(repoRoot); err != nil {
		return AntiSiloReport{}, err
	} else if !info.IsDir() {
		return AntiSiloReport{}, fmt.Errorf("compute: antisilo root %q is not a directory", repoRoot)
	}
	includeDirs := opts.IncludeDirs
	if len(includeDirs) == 0 {
		includeDirs = []string{"internal/compute", "internal/metalgemm"}
	}

	var paths []string
	for _, relDir := range includeDirs {
		dirPath := filepath.Join(repoRoot, filepath.FromSlash(relDir))
		info, err := os.Stat(dirPath)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return AntiSiloReport{}, err
		}
		if !info.IsDir() {
			continue
		}
		err = filepath.WalkDir(dirPath, func(p string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				name := d.Name()
				if strings.HasPrefix(name, ".") && p != dirPath {
					return filepath.SkipDir
				}
				return nil
			}
			rel, relErr := filepath.Rel(repoRoot, p)
			if relErr != nil {
				return relErr
			}
			paths = append(paths, filepath.ToSlash(rel))
			return nil
		})
		if err != nil {
			return AntiSiloReport{}, err
		}
	}
	return LintAntiSiloPaths(paths, opts), nil
}

func countNonTestGoFilesAndLOC(dir string) (int, int, bool, error) {
	info, err := os.Stat(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, 0, false, nil
		}
		return 0, 0, false, err
	}
	if !info.IsDir() {
		return 0, 0, false, nil
	}
	var files int
	var loc int
	err = filepath.WalkDir(dir, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			if strings.HasPrefix(d.Name(), ".") && p != dir {
				return filepath.SkipDir
			}
			return nil
		}
		name := strings.ToLower(d.Name())
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}
		data, readErr := os.ReadFile(p)
		if readErr != nil {
			return readErr
		}
		files++
		if len(data) > 0 {
			n := bytes.Count(data, []byte("\n"))
			if data[len(data)-1] != '\n' {
				n++
			}
			loc += n
		}
		return nil
	})
	if err != nil {
		return 0, 0, true, err
	}
	return files, loc, true, nil
}

func AuditEightSeamDrift(labRoot, tirRoot string) (EightSeamDriftReport, error) {
	if strings.TrimSpace(labRoot) == "" {
		return EightSeamDriftReport{}, fmt.Errorf("compute: lab root is empty")
	}
	rep := EightSeamDriftReport{
		LabRoot:  filepath.ToSlash(labRoot),
		TIRRoot:  filepath.ToSlash(tirRoot),
		Packages: make([]SeamPackageDrift, 0, len(DefaultEightSeamPackages)),
	}
	if strings.TrimSpace(tirRoot) != "" {
		if info, err := os.Stat(tirRoot); err == nil && info.IsDir() {
			rep.TIRAvailable = true
		}
	}

	for _, pkg := range DefaultEightSeamPackages {
		labDir := filepath.Join(labRoot, "internal", "compute", pkg)
		labFiles, labLOC, labPresent, err := countNonTestGoFilesAndLOC(labDir)
		if err != nil {
			return EightSeamDriftReport{}, err
		}

		var tirFiles, tirLOC int
		var tirPresent bool
		if rep.TIRAvailable {
			tirDir := filepath.Join(tirRoot, "pkg", pkg)
			tirFiles, tirLOC, tirPresent, err = countNonTestGoFilesAndLOC(tirDir)
			if err != nil {
				return EightSeamDriftReport{}, err
			}
		}

		delta := labLOC - tirLOC
		rep.Packages = append(rep.Packages, SeamPackageDrift{
			Package:    pkg,
			LabFiles:   labFiles,
			LabLOC:     labLOC,
			TIRFiles:   tirFiles,
			TIRLOC:     tirLOC,
			LOCDelta:   delta,
			LabPresent: labPresent,
			TIRPresent: tirPresent,
		})
		rep.TotalLabLOC += labLOC
		rep.TotalTIRLOC += tirLOC
		rep.TotalNetDriftLOC += delta
	}

	return rep, nil
}
