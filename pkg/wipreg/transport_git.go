package wipreg

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

func sanitizeRefSegment(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "unknown"
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func GitRefFor(machineID string, id WIPID) string {
	return GitRefNamespace + sanitizeRefSegment(machineID) + "/" + id.Hex()
}

func hashGitBlob(ctx context.Context, repoDir string, data []byte) (string, error) {
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "hash-object", "-w", "--stdin")
	cmd.Stdin = bytes.NewReader(data)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("git hash-object: %s: %w", strings.TrimSpace(stderr.String()), err)
	}
	return strings.TrimSpace(stdout.String()), nil
}

func PushGitRegistry(ctx context.Context, repoDir, remote, machineID string, records []Record) error {
	if remote == "" {
		remote = "origin"
	}
	if machineID == "" {
		machineID = DetectMachine().ID
	}
	targetRepo := ResolveRepoIdentity(ctx, repoDir)
	if targetRepo.Fingerprint == "" {
		return fmt.Errorf("resolve git repo identity for %q: not a git repository", repoDir)
	}
	seg := sanitizeRefSegment(machineID)
	wrote := 0
	for _, r := range records {
		if r.Repo.Fingerprint != targetRepo.Fingerprint {
			continue
		}
		if machineID != "" && r.Machine.ID != machineID {
			continue
		}
		if err := r.ID.Validate(); err != nil {
			return err
		}
		clean := RedactRecord(r)
		clean.Normalize()
		data, err := json.Marshal(clean)
		if err != nil {
			return err
		}
		oid, err := hashGitBlob(ctx, repoDir, data)
		if err != nil {
			return err
		}
		ref := GitRefFor(seg, clean.ID)
		if _, err := runGit(ctx, repoDir, "update-ref", ref, oid); err != nil {
			return err
		}
		wrote++
	}
	if wrote == 0 {
		out, err := runGit(ctx, repoDir, "for-each-ref", "--format=%(refname)", GitRefNamespace+seg+"/")
		if err != nil || strings.TrimSpace(out) == "" {
			return nil
		}
	}
	refspec := fmt.Sprintf("+%s%s/*:%s%s/*", GitRefNamespace, seg, GitRefNamespace, seg)
	_, err := runGit(ctx, repoDir, "push", remote, refspec)
	return err
}

func FetchGitRegistry(ctx context.Context, repoDir, remote string, store *Store) ([]Record, error) {
	if remote == "" {
		remote = "origin"
	}
	rSeg := sanitizeRefSegment(remote)
	refspec := fmt.Sprintf("+%s*:%s%s/*", GitRefNamespace, GitRemoteRefNamespace, rSeg)
	if _, err := runGit(ctx, repoDir, "fetch", remote, refspec); err != nil {
		return nil, err
	}
	prefix := GitRemoteRefNamespace + rSeg + "/"
	out, err := runGit(ctx, repoDir, "for-each-ref", "--format=%(refname) %(objectname)", prefix)
	if err != nil {
		return nil, err
	}
	var records []Record
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 {
			continue
		}
		blob, err := runGit(ctx, repoDir, "cat-file", "blob", fields[1])
		if err != nil {
			continue
		}
		var r Record
		if err := json.Unmarshal([]byte(blob), &r); err != nil {
			continue
		}
		if r.ID.Validate() != nil {
			continue
		}
		r = RedactRecord(r)
		r.Normalize()
		if r.Replication == nil {
			r.Replication = make(map[string]ReplicaStatus)
		}
		r.Replication["git:"+remote] = ReplicaStatus{
			State:     "synced",
			UpdatedAt: time.Now().UTC(),
			RemoteRef: fields[0],
		}
		if store != nil {
			if merged, _, err := store.Upsert(r); err == nil {
				r = merged
			}
		}
		records = append(records, r)
	}
	return records, nil
}

func IngestLegacyWipRefs(ctx context.Context, repoDir, remote string, store *Store) ([]Record, error) {
	repoID := ResolveRepoIdentity(ctx, repoDir)
	fp := repoID.Fingerprint
	remoteURL := repoID.RemoteURL
	rootCommit := repoID.RootCommit

	prefixes := []string{"refs/trantor/wip/"}
	if remote != "" {
		prefixes = append(prefixes, "refs/trantor/remotewip/"+remote+"/")
	} else {
		prefixes = append(prefixes, "refs/trantor/remotewip/")
	}

	var records []Record
	for _, prefix := range prefixes {
		out, err := runGit(ctx, repoDir, "for-each-ref", "--format=%(refname)%00%(objectname)%00%(committerdate:unix)%00%(subject)", prefix)
		if err != nil {
			continue
		}
		for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
			if line == "" {
				continue
			}
			parts := strings.SplitN(line, "\x00", 4)
			if len(parts) < 2 {
				continue
			}
			refName, oid := strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1])
			if refName == "" || oid == "" {
				continue
			}
			rel := strings.TrimPrefix(refName, prefix)
			session := rel
			if prefix == "refs/trantor/remotewip/" && remote == "" {
				if _, after, ok := strings.Cut(rel, "/"); ok {
					session = after
				}
			}
			ts := time.Now().UTC()
			if len(parts) >= 3 {
				if sec, err := strconv.ParseInt(strings.TrimSpace(parts[2]), 10, 64); err == nil && sec > 0 {
					ts = time.Unix(sec, 0).UTC()
				}
			}
			subject := ""
			if len(parts) == 4 {
				subject = strings.TrimSpace(parts[3])
			}
			rec := Record{
				Schema:    RecordSchema,
				ID:        DeterministicWIPID(fp, "legacy", "trantor", session, session),
				Rev:       1,
				CreatedAt: ts,
				UpdatedAt: ts,
				Machine:   MachineIdentity{ID: "legacy"},
				Repo: RepoIdentity{
					Fingerprint:  fp,
					RemoteURL:    remoteURL,
					RootCommit:   rootCommit,
					Name:         repoID.Name,
					WorktreePath: repoID.WorktreePath,
					WorktreeKey:  repoID.WorktreeKey,
				},
				Harness: HarnessIdentity{
					Kind:      "trantor",
					SessionID: session,
				},
				State:    StateCheckpointed,
				Liveness: LivenessUnknown,
				Understanding: Understanding{
					Title:       subject,
					ResumeBrief: fmt.Sprintf("legacy wip ref %s (%s)", refName, oid),
				},
				Artifact: Artifact{
					CheckpointRef: refName,
					CheckpointOID: oid,
				},
				SourceSurface: "legacy_git_wip_ref",
			}
			rec = RedactRecord(rec)
			rec.Normalize()
			if store != nil {
				if merged, _, err := store.Upsert(rec); err == nil {
					rec = merged
				}
			}
			records = append(records, rec)
		}
	}
	return records, nil
}
