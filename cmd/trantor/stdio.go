package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	internalabi "firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/adjudicator"
	_ "firstfoundation.si/trantor/internal/blob"
	_ "firstfoundation.si/trantor/internal/ctxmmu"
	"firstfoundation.si/trantor/internal/gateway"
	"firstfoundation.si/trantor/internal/parentwatch"
	"firstfoundation.si/trantor/internal/pathutil"
	"firstfoundation.si/trantor/internal/policy"
	"firstfoundation.si/trantor/internal/session"
	"firstfoundation.si/trantor/internal/snapshot"
	_ "firstfoundation.si/trantor/internal/vdso"
)

const (
	trantorSessionStateEnv  = "TRANTOR_SESSION_STATE"
	trantorSessionStateOff  = "off"
	trantorSessionStateFile = "session-state.snap"
)

func defaultTrantorSessionStatePath() string {
	if dir, err := os.UserConfigDir(); err == nil && strings.TrimSpace(dir) != "" {
		return filepath.Join(dir, "trantor", trantorSessionStateFile)
	}
	return filepath.Join(".trantor", trantorSessionStateFile)
}

func resolveTrantorSessionStatePath(flagValue string, getenv func(string) string) string {
	raw := strings.TrimSpace(flagValue)
	if raw == "" && getenv != nil {
		raw = strings.TrimSpace(getenv(trantorSessionStateEnv))
	}
	if raw == "" {
		raw = defaultTrantorSessionStatePath()
	}
	if strings.EqualFold(raw, trantorSessionStateOff) {
		return ""
	}
	return pathutil.ExpandTilde(raw)
}

func restoreTrantorSessions(tbl *session.Table, path string, stderr io.Writer) error {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil
	}
	snap, err := snapshot.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		if errors.Is(err, snapshot.ErrCorrupt) {
			return quarantineTrantorSessionState(path, err, stderr)
		}
		return fmt.Errorf("--session-state %s: %w", path, err)
	}
	n, err := snap.RestoreFleet(tbl)
	if err != nil {
		if errors.Is(err, snapshot.ErrCorrupt) {
			return quarantineTrantorSessionState(path, err, stderr)
		}
		return fmt.Errorf("--session-state %s: %w", path, err)
	}
	if n > 0 && stderr != nil {
		fmt.Fprintf(stderr, "trantor: cold resume — re-attached %d session(s) from %s\n", n, path)
	}
	return nil
}

func quarantineTrantorSessionState(path string, cause error, stderr io.Writer) error {
	dst := fmt.Sprintf("%s.corrupt-%d", path, time.Now().Unix())
	if err := os.Rename(path, dst); err != nil {
		return fmt.Errorf("--session-state %s: %w (quarantine to %s failed: %v)", path, cause, dst, err)
	}
	if stderr != nil {
		fmt.Fprintf(stderr, "trantor serve: warning SESSION_STATE_CORRUPT: %s: %v; moved to %s\n", path, cause, dst)
	}
	return nil
}

func dumpTrantorSessions(tbl *session.Table, path string, stderr io.Writer) {
	path = strings.TrimSpace(path)
	if path == "" {
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		if stderr != nil {
			fmt.Fprintf(stderr, "trantor: create session-state dir for %s failed: %v\n", path, err)
		}
		return
	}
	body := snapshot.FleetBody{Sessions: tbl.Snapshot()}
	if err := snapshot.WriteFile(path, snapshot.KindFleet, "trantor-serve", body, nil, 0); err != nil {
		if stderr != nil {
			fmt.Fprintf(stderr, "trantor: persist session state to %s failed: %v\n", path, err)
		}
		return
	}
	if stderr != nil {
		fmt.Fprintf(stderr, "trantor: persisted session state -> %s\n", path)
	}
}

func runServeStdio(ctx context.Context, stdin io.Reader, stdout, stderr io.Writer, policyPath, posture, sessionStateFlag string, watchParent bool) int {
	statePath := resolveTrantorSessionStatePath(sessionStateFlag, os.Getenv)
	tbl := session.NewTable()
	if err := restoreTrantorSessions(tbl, statePath, stderr); err != nil {
		fmt.Fprintf(stderr, "trantor serve: %v\n", err)
		return 1
	}

	cfg := gateway.Config{
		Table:      tbl,
		ServerName: gateway.DefaultMCPServerName,
		Version:    version,
		VDSO:       true,
	}
	if p := strings.TrimSpace(policyPath); p != "" {
		rt, err := policy.LoadRuntime(p)
		if err != nil {
			fmt.Fprintf(stderr, "trantor serve: load policy %s: %v\n", p, err)
			return 1
		}
		cfg.PolicyRuntime = &rt
		cfg.Adjudicators = []internalabi.Adjudicator{adjudicator.New(rt.Adjudicator)}
	} else {
		cfg.Adjudicators = []internalabi.Adjudicator{adjudicator.New(defaultPolicyForPosture(posture))}
	}

	srv, err := gateway.New(cfg)
	if err != nil {
		fmt.Fprintf(stderr, "trantor serve: gateway init: %v\n", err)
		return 1
	}
	wctx := ctx
	if watchParent {
		var stopWatch func()
		wctx, stopWatch = parentwatch.Watch(ctx, os.Getppid())
		defer stopWatch()
	}
	if err := srv.ServeStdio(wctx, stdin, stdout); err != nil && !errors.Is(err, context.Canceled) {
		fmt.Fprintf(stderr, "trantor serve: stdio: %v\n", err)
		return 1
	}
	dumpTrantorSessions(tbl, statePath, stderr)
	return 0
}
