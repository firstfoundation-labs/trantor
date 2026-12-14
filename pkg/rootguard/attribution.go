package rootguard

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const maxRootWritesBytes int64 = 2 * 1024 * 1024

type WriteRecord struct {
	Timestamp time.Time `json:"timestamp"`
	Actor     string    `json:"actor,omitempty"`
	Tool      string    `json:"tool,omitempty"`
	Op        string    `json:"op"`
	Path      string    `json:"path"`
	RepoRoot  string    `json:"repo_root,omitempty"`
	Reason    string    `json:"reason,omitempty"`
	Allowed   bool      `json:"allowed"`
}

func rootWritesPath(commonDir string) string {
	return filepath.Join(commonDir, "trantor", "root-writes.jsonl")
}

func AppendWriteRecord(commonDir string, rec WriteRecord) error {
	if strings.TrimSpace(commonDir) == "" {
		return errors.New("commonDir is required")
	}
	if rec.Timestamp.IsZero() {
		rec.Timestamp = time.Now().UTC()
	}
	p := rootWritesPath(commonDir)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	if st, err := os.Stat(p); err == nil && st.Size() >= maxRootWritesBytes {
		_ = os.Rename(p, p+".1")
	}
	line, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(line, '\n'))
	return err
}

func ReadActiveWriteRecords(commonDir string, maxAge time.Duration) ([]WriteRecord, error) {
	if strings.TrimSpace(commonDir) == "" {
		return nil, errors.New("commonDir is required")
	}
	p := rootWritesPath(commonDir)
	f, err := os.Open(p)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()

	now := time.Now().UTC()
	var out []WriteRecord
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		raw := strings.TrimSpace(scanner.Text())
		if raw == "" {
			continue
		}
		var rec WriteRecord
		if err := json.Unmarshal([]byte(raw), &rec); err != nil {
			continue
		}
		if maxAge > 0 && now.Sub(rec.Timestamp) > maxAge {
			continue
		}
		out = append(out, rec)
	}
	if err := scanner.Err(); err != nil {
		return out, err
	}
	return out, nil
}
