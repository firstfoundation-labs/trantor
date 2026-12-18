package ctxmmu

import "firstfoundation.si/trantor/internal/cachelayout"

type GDNStateHandle = cachelayout.GDNStateHandle
type GDNLayerView = cachelayout.GDNLayerView
type GDNStatePoolStats = cachelayout.GDNStatePoolStats
type GDNStatePool = cachelayout.GDNStatePool

const InvalidGDNStateHandle = cachelayout.InvalidGDNStateHandle

var (
	ErrInvalidGDNHandle  = cachelayout.ErrInvalidGDNHandle
	ErrGDNHandleReleased = cachelayout.ErrGDNHandleReleased
	ErrGDNLayerNotFound  = cachelayout.ErrGDNLayerNotFound
	NewGDNStatePool      = cachelayout.NewGDNStatePool
)
