package conceptcatalog

import (
	"archive/tar"
	"context"
	"errors"
	"fmt"
	"io"
	"path"
	"path/filepath"
	"strings"

	"firstfoundation.si/trantor/internal/committedtree"
	"firstfoundation.si/trantor/internal/conceptcatalog/scorecard"
)

func foldGitTreeInMemory(root, treeish string, overlay map[string][]byte) (rendered map[string][]byte, existing map[string][]byte, err error) {
	resolved, err := resolveTreeish(root, treeish)
	if err != nil {
		return nil, nil, err
	}
	pinned, err := git(root, "rev-parse", "--verify", resolved)
	if err != nil {
		return nil, nil, err
	}
	resolved = strings.TrimSpace(string(pinned))

	var substSet map[string]bool
	var id commitIdentity
	if commit, cerr := peelToCommit(root, resolved); cerr != nil {
		return nil, nil, cerr
	} else if commit != "" {
		paths, perr := exportSubstPaths(root, commit)
		if perr != nil {
			return nil, nil, perr
		}
		if len(paths) > 0 {
			id, err = identityOf(root, commit)
			if err != nil {
				return nil, nil, err
			}
			substSet = make(map[string]bool, len(paths))
			for _, p := range paths {
				substSet[strings.TrimPrefix(path.Clean(filepath.ToSlash(p)), "./")] = true
			}
		}
	}

	var seenPaths []string
	include := func(relPath string) bool {
		clean := strings.TrimPrefix(path.Clean(filepath.ToSlash(relPath)), "./")
		seenPaths = append(seenPaths, clean)
		return clean == GeneratedReadme || clean == GeneratedIndex || scorecard.NeedsContent(clean)
	}

	in := scorecard.NewMemoryInput()
	existing = make(map[string][]byte, len(generatedArtifacts))

	pr, pw := io.Pipe()
	produced := make(chan error, 1)
	go func() {
		perr := committedtree.WriteTarFiltered(context.Background(), root, resolved, pw, include)
		_ = pw.CloseWithError(perr)
		produced <- perr
	}()

	var extractErr error
	tr := tar.NewReader(pr)
	for {
		h, e := tr.Next()
		if errors.Is(e, io.EOF) {
			break
		}
		if e != nil {
			extractErr = e
			break
		}
		clean := strings.TrimPrefix(path.Clean(filepath.ToSlash(h.Name)), "./")
		if filepath.IsAbs(filepath.FromSlash(clean)) || clean == ".." || strings.HasPrefix(clean, "../") {
			extractErr = fmt.Errorf("unsafe archive path %q", h.Name)
			break
		}
		if h.Typeflag != tar.TypeReg && h.Typeflag != tar.TypeRegA {
			continue
		}
		data, rerr := io.ReadAll(tr)
		if rerr != nil {
			extractErr = rerr
			break
		}
		if substSet[clean] {
			data, rerr = expandExportSubst(data, id)
			if rerr != nil {
				extractErr = fmt.Errorf("export-subst %s: %w", clean, rerr)
				break
			}
		}
		if clean == GeneratedReadme || clean == GeneratedIndex {
			existing[clean] = data
		}
		if scorecard.NeedsContent(clean) {
			in.AddFile(clean, data)
		}
	}
	var drainErr error
	if extractErr == nil {
		_, drainErr = io.Copy(io.Discard, pr)
	}
	_ = pr.Close()
	var produceErr error
	if perr := <-produced; perr != nil {
		produceErr = fmt.Errorf("committed tree %s: %w", resolved, perr)
	}
	if err := errors.Join(extractErr, drainErr, produceErr); err != nil {
		return nil, nil, err
	}

	for _, p := range seenPaths {
		in.AddPath(p)
	}
	for rel, b := range overlay {
		in.AddFile(rel, b)
	}

	payload := scorecard.BuildFromMemory(in)
	docs, err := payload.DocFolder("")
	if err != nil {
		return nil, nil, fmt.Errorf("generate scorecard: %w", err)
	}
	rendered = make(map[string][]byte, len(generatedArtifacts))
	for _, art := range generatedArtifacts {
		b, ok := docs[art.Name]
		if !ok {
			return nil, nil, fmt.Errorf("missing generated %s", art.Name)
		}
		rendered[art.Tracked] = b
	}
	return rendered, existing, nil
}
