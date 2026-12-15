package enginecli

import (
	"flag"
	"fmt"
	"io"
	"os"

	"firstfoundation.si/trantor/internal/enginepkg"
	"firstfoundation.si/trantor/pkg/enginekit"
)

func runSearch(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine search", flag.ContinueOnError)
	fs.SetOutput(stderr)
	indexPath := fs.String("index", "", "catalog index JSON path or URL (defaults to built-in)")
	plane := fs.String("plane", "", "filter by engine plane")
	kind := fs.String("kind", "", "filter by package kind")
	target := fs.String("target", "", "filter by hardware target")
	witness := fs.String("witness", "", "filter by witness class (SW-VERIFIED|HW-WITNESSED)")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	idx, err := enginepkg.LoadIndex(*indexPath)
	if err != nil {
		fmt.Fprintf(stderr, "engine search: %v\n", err)
		return 1
	}
	query := ""
	if fs.NArg() > 0 {
		query = fs.Arg(0)
	}
	hits := enginepkg.Search(idx, enginepkg.SearchOptions{
		Query:        query,
		Plane:        *plane,
		Kind:         *kind,
		Target:       *target,
		WitnessClass: *witness,
	})
	if *jsonOut {
		return encodeJSON(stdout, stderr, hits)
	}
	for _, h := range hits {
		fmt.Fprintf(stdout, "%s\t%s\t%s\t%s\t%s\n", h.Name, h.Version, h.Kind, h.Plane, h.WitnessClass)
	}
	return 0
}

func runAdd(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine add", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "engine module directory")
	ref := fs.String("ref", "", "package ref, @scope/name, or oci:// source")
	layout := fs.String("layout", "", "local OCI layout directory")
	receiptLayout := fs.String("receipt-layout", "", "local OCI receipt referrer layout directory")
	indexPath := fs.String("index", "", "catalog index JSON path or URL")
	registry := fs.String("registry", "", "OCI registry base URL")
	repo := fs.String("repo", "", "OCI repository path")
	verifyKey := fs.String("verify-key", "", "Ed25519/ECDSA public key file for signature verification")
	allowCompiled := fs.Bool("allow-compiled", false, "allow trusted-compiled Go plane packages")
	create := fs.Bool("init", false, "create engine.lock.json v2 if missing")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	targetRef := *ref
	if targetRef == "" && fs.NArg() > 0 {
		targetRef = fs.Arg(0)
	}
	keyPEM := ""
	if *verifyKey != "" {
		raw, err := os.ReadFile(*verifyKey)
		if err != nil {
			fmt.Fprintf(stderr, "engine add: read verify key: %v\n", err)
			return 1
		}
		keyPEM = string(raw)
	}
	res, err := enginepkg.Add(enginepkg.AddOptions{
		Dir:             *dir,
		Ref:             targetRef,
		LayoutDir:       *layout,
		ReceiptLayout:   *receiptLayout,
		IndexPath:       *indexPath,
		Registry:        *registry,
		Repo:            *repo,
		VerifyKey:       keyPEM,
		AllowCompiled:   *allowCompiled,
		CreateIfMissing: *create,
	})
	if err != nil {
		fmt.Fprintf(stderr, "engine add: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "added %s plane=%s digest=%s\n", res.ID, res.Plane, res.Digest)
	return 0
}

func runInstall(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine install", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "engine module directory")
	bundle := fs.String("bundle", "", "airgap .fakpack engine bundle path")
	registry := fs.String("registry", "", "OCI registry base URL")
	frozen := fs.Bool("frozen-lockfile", false, "fail if lockfile spec_digest drifts")
	offline := fs.Bool("offline", false, "refuse remote downloads (airgap mode)")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	res, err := enginepkg.Install(enginepkg.InstallOptions{
		Dir:            *dir,
		BundlePath:     *bundle,
		Registry:       *registry,
		FrozenLockfile: *frozen,
		Offline:        *offline,
	})
	if err != nil {
		fmt.Fprintf(stderr, "engine install: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "installed=%d cached=%d offline=%t spec_digest=%s\n", res.Installed, res.Cached, res.Offline, res.SpecDigest)
	return 0
}

func runPublish(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine publish", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "package payload directory")
	name := fs.String("name", "", "package name (e.g. @trantor/preset-foo)")
	version := fs.String("version", "0.1.0", "package version")
	kind := fs.String("kind", "", "package kind (preset|policy-floor|profile|cybernetics|kernel-bundle|plane-component|deployment)")
	plane := fs.String("plane", "", "target engine plane")
	trust := fs.String("trust-class", "", "trust class (data|ptx|trusted-compiled)")
	targetAccel := fs.String("target-accelerator", "", "target accelerator (e.g. cuda:sm_120)")
	receipt := fs.String("receipt", "", "parity/hardware receipt JSON path")
	outLayout := fs.String("out-layout", "", "export OCI layout directory")
	signKey := fs.String("sign-key", "", "Ed25519/ECDSA private key file for signing")
	registry := fs.String("registry", "", "OCI registry base URL")
	repo := fs.String("repo", "", "OCI repository path")
	tag := fs.String("tag", "", "OCI tag (defaults to version)")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	var tgt *enginekit.PackageTarget
	if *targetAccel != "" {
		tgt = &enginekit.PackageTarget{Accelerator: *targetAccel}
	}
	keyPEM := ""
	if *signKey != "" {
		raw, err := os.ReadFile(*signKey)
		if err != nil {
			fmt.Fprintf(stderr, "engine publish: read sign key: %v\n", err)
			return 1
		}
		keyPEM = string(raw)
	}
	res, err := enginepkg.Publish(enginepkg.PublishOptions{
		Dir:         *dir,
		Name:        *name,
		Version:     *version,
		Kind:        *kind,
		Plane:       *plane,
		TrustClass:  *trust,
		Target:      tgt,
		ReceiptPath: *receipt,
		OutLayout:   *outLayout,
		SignKey:     keyPEM,
		Registry:    *registry,
		Repo:        *repo,
		Tag:         *tag,
	})
	if err != nil {
		fmt.Fprintf(stderr, "engine publish: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "published %s@%s digest=%s\n", res.Name, res.Version, res.ManifestDigest)
	return 0
}

func runVerify(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine verify", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "engine module directory")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	res, err := enginepkg.Verify(enginepkg.VerifyOptions{Dir: *dir})
	if err != nil {
		fmt.Fprintf(stderr, "engine verify: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "verified schema=%s checked=%d spec_digest=%s\n", res.Schema, res.Checked, res.SpecDigest)
	return 0
}

func runDiff(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine diff", flag.ContinueOnError)
	fs.SetOutput(stderr)
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: engine diff [--json] <old-lock.json> <new-lock.json>")
		return 2
	}
	res, err := enginepkg.Diff(fs.Arg(0), fs.Arg(1))
	if err != nil {
		fmt.Fprintf(stderr, "engine diff: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "added=%d removed=%d changed=%d floor_weakened=%t\n", len(res.Added), len(res.Removed), len(res.Changed), res.FloorWeakened)
	return 0
}

func runBundle(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine bundle", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "engine module directory")
	out := fs.String("out", "engine.fakpack", "output .fakpack bundle path")
	_ = fs.Bool("airgap", true, "produce airgap bundle")
	jsonOut := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	res, err := enginepkg.Bundle(enginepkg.BundleOptions{Dir: *dir, OutPath: *out})
	if err != nil {
		fmt.Fprintf(stderr, "engine bundle: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "bundled %s layers=%d digest=%s\n", res.OutPath, res.Layers, res.BundleDigest)
	return 0
}
