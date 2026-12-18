package ctxmmu

import "firstfoundation.si/trantor/internal/cachelayout"

const (
	GDNCodecVersion    = cachelayout.GDNCodecVersion
	GDNCodecHeaderSize = cachelayout.GDNCodecHeaderSize
)

var (
	ErrGDNCodecCorrupt  = cachelayout.ErrGDNCodecCorrupt
	EncodedGDNStateSize = cachelayout.EncodedGDNStateSize
	EncodeGDNState      = cachelayout.EncodeGDNState
	EncodeGDNStateTo    = cachelayout.EncodeGDNStateTo
	DecodeGDNState      = cachelayout.DecodeGDNState
)
