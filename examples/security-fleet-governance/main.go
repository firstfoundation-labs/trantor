package main

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func main() {
	root, err := repoRoot()
	must(err)
	cli, err := resolveKernelCLI(root)
	must(err)
	demo := filepath.Join(root, "examples", "security-fleet-governance")
	floor := filepath.Join(demo, "central-floor.json")
	narrow := filepath.Join(demo, "identity-narrowing.json")
	tmp, err := os.MkdirTemp("", "trantor-security-fleet-governance-")
	must(err)
	defer os.RemoveAll(tmp)
	reload := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNoContent) }))
	defer reload.Close()
	active := filepath.Join(tmp, "active-policy.json")
	must(copyFile(floor, active))

	cli.run("policy", "--check", floor)
	cli.run("attest", "--policy", floor, "--quiet")
	cli.want("ALLOW", "preflight", "--policy", floor, "--tool", "read_corp_kb", "--args", `{"uri":"corp://security/identity/runbook"}`)
	cli.want("DENY", "preflight", "--policy", floor, "--tool", "read_corp_kb", "--args", `{"uri":"https://unapproved.example/runbook"}`)
	cli.want("DENY", "preflight", "--policy", floor, "--tool", "rotate_credentials", "--args", `{}`)

	preview := cli.run("policy", "land-rule", "--policy", active, "--candidate", narrow)
	contains(preview, `"allow_glob": "corp://security/identity/**"`)
	landed := cli.run("policy", "land-rule", "--policy", active, "--candidate", narrow, "--land", "--reload-url", reload.URL)
	contains(landed, "landed")
	cli.want("ALLOW", "preflight", "--policy", active, "--tool", "read_corp_kb", "--args", `{"uri":"corp://security/identity/runbook"}`)
	cli.want("DENY", "preflight", "--policy", active, "--tool", "read_corp_kb", "--args", `{"uri":"corp://security/payments/runbook"}`)

	rolled := cli.run("policy", "land-rule", "--policy", active, "--rollback", "--reload-url", reload.URL)
	contains(rolled, "restored")
	cli.want("ALLOW", "preflight", "--policy", active, "--tool", "read_corp_kb", "--args", `{"uri":"corp://security/payments/runbook"}`)
	fmt.Println("PASS security-fleet-governance: floor, attestation, canonical references, narrowing, read-back, and rollback")
}

// repoRoot walks up from the working directory to the checkout holding this
// demo; under -trimpath the caller's source path is module-relative, not on disk.
func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		_, modErr := os.Stat(filepath.Join(dir, "go.mod"))
		_, demoErr := os.Stat(filepath.Join(dir, "examples", "security-fleet-governance", "central-floor.json"))
		if modErr == nil && demoErr == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("no trantor-deploy checkout above the working directory; run from inside the repo")
		}
		dir = parent
	}
}

type kernelCLI struct {
	dir        string
	name       string
	prefixArgs []string
}

func resolveKernelCLI(root string) (kernelCLI, error) {
	if bin := strings.TrimSpace(os.Getenv("TRANTOR_CLI_BIN")); bin != "" {
		return kernelCLI{dir: root, name: bin}, nil
	}
	if bin := strings.TrimSpace(os.Getenv("TRANTOR_CLI_BIN")); bin != "" {
		return kernelCLI{dir: root, name: bin}, nil
	}
	inTree := filepath.Join(root, "cmd", "trantor")
	if _, err := os.Stat(inTree); err == nil {
		return kernelCLI{dir: root, name: "go", prefixArgs: []string{"run", inTree}}, nil
	}
	siblingDir := filepath.Join(filepath.Dir(root), "trantor-lab")
	if _, err := os.Stat(filepath.Join(siblingDir, "cmd", "trantor")); err == nil {
		return kernelCLI{dir: siblingDir, name: "go", prefixArgs: []string{"run", "./cmd/trantor"}}, nil
	}
	if bin, err := exec.LookPath("trantor"); err == nil {
		return kernelCLI{dir: root, name: bin}, nil
	}
	return kernelCLI{}, fmt.Errorf("unable to locate kernel CLI: set TRANTOR_CLI_BIN, install trantor on PATH, or place a sibling ../trantor-lab checkout next to %s", root)
}

func (k kernelCLI) run(args ...string) string {
	return run(k.dir, k.name, append(append([]string{}, k.prefixArgs...), args...)...)
}

func (k kernelCLI) want(verdict string, args ...string) {
	out := k.run(args...)
	contains(out, verdict)
}

func run(dir, name string, args ...string) string {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "$ %s %s\n%s", name, strings.Join(args, " "), out.String())
		must(err)
	}
	return out.String()
}

func want(dir, verdict, name string, args ...string) {
	out := run(dir, name, args...)
	contains(out, verdict)
}

func contains(out, needle string) {
	if !strings.Contains(out, needle) {
		must(fmt.Errorf("output does not contain %q:\n%s", needle, out))
	}
}

func copyFile(src, dst string) error {
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o600)
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "FAIL security-fleet-governance:", err)
		os.Exit(1)
	}
}
