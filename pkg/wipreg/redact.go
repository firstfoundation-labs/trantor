package wipreg

import (
	"path/filepath"
	"regexp"
	"strings"
)

var secretPathAllowlist = map[string]bool{
	".env.example":  true,
	".env.template": true,
	".env.sample":   true,
}

var secretExactBasenames = map[string]bool{
	".env":             true,
	"credentials.json": true,
	"secrets.json":     true,
	"secrets.yaml":     true,
	"secrets.yml":      true,
	".npmrc":           true,
	".netrc":           true,
	".pypirc":          true,
	"kubeconfig":       true,
}

var secretExts = map[string]bool{
	".pem":  true,
	".key":  true,
	".p12":  true,
	".pfx":  true,
	".jks":  true,
	".kdbx": true,
}

func IsSecretPath(relPath string) bool {
	norm := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(relPath), "\\", "/"))
	if norm == "" {
		return false
	}
	base := filepath.Base(norm)
	if secretPathAllowlist[base] {
		return false
	}
	if secretExactBasenames[base] || strings.HasPrefix(base, ".env.") {
		return true
	}
	if secretExts[filepath.Ext(base)] {
		return true
	}
	if strings.HasPrefix(base, "id_rsa") || strings.HasPrefix(base, "id_ed25519") || strings.HasPrefix(base, "id_ecdsa") {
		return true
	}
	if strings.HasPrefix(base, "service-account") && strings.HasSuffix(base, ".json") {
		return true
	}
	return false
}

var (
	pemBlockRE    = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----`)
	tokenPrefixRE = regexp.MustCompile(`\b(sk-ant-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35})\b`)
	bearerRE      = regexp.MustCompile(`(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}`)
	urlCredsRE    = regexp.MustCompile(`(https?|ssh|git)://([^/\s:@]+):([^/\s@]+)@`)
	kvSecretRE    = regexp.MustCompile(`(?i)\b(password|passwd|secret|api_key|apikey|access_token|auth_token|private_key)\s*([:=])\s*("[^"]+"|'[^']+'|[^\s,;]+)`)
)

func RedactText(s string) string {
	if s == "" {
		return ""
	}
	out := pemBlockRE.ReplaceAllString(s, "[REDACTED_PRIVATE_KEY]")
	out = urlCredsRE.ReplaceAllString(out, "$1://$2:[REDACTED]@")
	out = bearerRE.ReplaceAllString(out, "Bearer [REDACTED]")
	out = tokenPrefixRE.ReplaceAllString(out, "[REDACTED]")
	out = kvSecretRE.ReplaceAllString(out, "$1$2[REDACTED]")
	return out
}

func RedactRecord(r Record) Record {
	r.Repo.RemoteURL = RedactText(r.Repo.RemoteURL)
	r.Harness.ConversationURI = RedactText(r.Harness.ConversationURI)
	if len(r.Harness.AdapterMeta) > 0 {
		meta := make(map[string]string, len(r.Harness.AdapterMeta))
		for k, v := range r.Harness.AdapterMeta {
			meta[k] = RedactText(v)
		}
		r.Harness.AdapterMeta = meta
	}
	r.Understanding.Title = RedactText(r.Understanding.Title)
	r.Understanding.Objective = RedactText(r.Understanding.Objective)
	r.Understanding.Witness = RedactText(r.Understanding.Witness)
	r.Understanding.Blocker = RedactText(r.Understanding.Blocker)
	r.Understanding.NextAction = RedactText(r.Understanding.NextAction)
	r.Understanding.ResumeBrief = RedactText(r.Understanding.ResumeBrief)
	return r
}
