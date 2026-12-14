// Package machineid is a hostname-independent machine identity. The hostname
// drifts with the network (one Mac appeared under five host strings), so a
// lock or record that must say "this machine" carries this id instead.
package machineid

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"sync"
)

var (
	once   sync.Once
	cached string
	// source is the seam tests replace.
	source = Source
)

// ID is this machine's hashed identity, resolved once, or "" when none can be
// read.
func ID() string {
	once.Do(func() { cached = Hash(source()) })
	return cached
}

// Hash is 16 hex of sha256 over the trimmed, uppercased raw platform id, or ""
// for an empty one.
func Hash(raw string) string {
	raw = strings.ToUpper(strings.TrimSpace(raw))
	if raw == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:8])
}

// Source is the raw platform id: IOPlatformUUID on macOS, the systemd machine
// id on Linux, MachineGuid on Windows, else "".
func Source() string {
	return sourcePlatform()
}
