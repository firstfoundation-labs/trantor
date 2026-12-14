package gateway

import (
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
)

type WireCodec interface {
	Name() string
	Aliases() []string
	Routes() []string
	Mount(s *Server, mux *http.ServeMux) error
}

var (
	ErrNilWireCodecRegistry = errors.New("wire codec registry is nil")
	ErrNilWireCodec         = errors.New("wire codec is nil")
	ErrEmptyWireCodecName   = errors.New("wire codec name must not be empty")
	ErrDuplicateWireCodec   = errors.New("duplicate wire codec")
	ErrUnknownWireCodec     = errors.New("unknown wire codec")
	ErrNilWireCodecServer   = errors.New("wire codec server is nil")
	ErrNilWireCodecMux      = errors.New("wire codec mux is nil")
)

type WireCodecRegistry struct {
	mu      sync.RWMutex
	codecs  map[string]WireCodec
	aliases map[string]string
}

func NewWireCodecRegistry() *WireCodecRegistry {
	return &WireCodecRegistry{
		codecs:  make(map[string]WireCodec),
		aliases: make(map[string]string),
	}
}

var defaultWireCodecRegistry = NewWireCodecRegistry()

func DefaultWireCodecRegistry() *WireCodecRegistry {
	return defaultWireCodecRegistry
}

func (r *WireCodecRegistry) Register(codec WireCodec) error {
	if r == nil {
		return ErrNilWireCodecRegistry
	}
	if codec == nil {
		return ErrNilWireCodec
	}
	key := normalizeWireCodecKey(codec.Name())
	if key == "" {
		return ErrEmptyWireCodecName
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.codecs == nil {
		r.codecs = make(map[string]WireCodec)
	}
	if r.aliases == nil {
		r.aliases = make(map[string]string)
	}
	if _, exists := r.codecs[key]; exists {
		return fmt.Errorf("wire codec %q: %w", key, ErrDuplicateWireCodec)
	}
	if _, exists := r.aliases[key]; exists {
		return fmt.Errorf("wire codec %q: %w", key, ErrDuplicateWireCodec)
	}

	rawAliases := codec.Aliases()
	validAliases := make([]string, 0, len(rawAliases))
	seenAliases := make(map[string]struct{}, len(rawAliases))
	for _, raw := range rawAliases {
		alias := normalizeWireCodecKey(raw)
		if alias == "" || alias == key {
			continue
		}
		if _, dup := seenAliases[alias]; dup {
			return fmt.Errorf("wire codec alias %q: %w", alias, ErrDuplicateWireCodec)
		}
		if _, exists := r.codecs[alias]; exists {
			return fmt.Errorf("wire codec alias %q: %w", alias, ErrDuplicateWireCodec)
		}
		if _, exists := r.aliases[alias]; exists {
			return fmt.Errorf("wire codec alias %q: %w", alias, ErrDuplicateWireCodec)
		}
		seenAliases[alias] = struct{}{}
		validAliases = append(validAliases, alias)
	}

	r.codecs[key] = codec
	for _, alias := range validAliases {
		r.aliases[alias] = key
	}
	return nil
}

func (r *WireCodecRegistry) Resolve(name string) (WireCodec, error) {
	if r == nil {
		return nil, ErrNilWireCodecRegistry
	}
	key := normalizeWireCodecKey(name)
	if key == "" {
		return nil, fmt.Errorf("wire codec %q: %w", name, ErrUnknownWireCodec)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if codec, ok := r.codecs[key]; ok {
		return codec, nil
	}
	if canonical, ok := r.aliases[key]; ok {
		if codec, ok := r.codecs[canonical]; ok {
			return codec, nil
		}
	}
	return nil, fmt.Errorf("wire codec %q: %w", name, ErrUnknownWireCodec)
}

func (r *WireCodecRegistry) List() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]string, 0, len(r.codecs))
	for k := range r.codecs {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

func (r *WireCodecRegistry) MountAll(s *Server, mux *http.ServeMux) error {
	if r == nil {
		return ErrNilWireCodecRegistry
	}
	if s == nil {
		return ErrNilWireCodecServer
	}
	if mux == nil {
		return ErrNilWireCodecMux
	}
	r.mu.RLock()
	keys := make([]string, 0, len(r.codecs))
	for k := range r.codecs {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	ordered := make([]WireCodec, 0, len(keys))
	for _, k := range keys {
		ordered = append(ordered, r.codecs[k])
	}
	r.mu.RUnlock()

	for _, codec := range ordered {
		if err := codec.Mount(s, mux); err != nil {
			return fmt.Errorf("mount wire codec %q: %w", codec.Name(), err)
		}
	}
	return nil
}

func RegisterWireCodec(codec WireCodec) error {
	return defaultWireCodecRegistry.Register(codec)
}

func ResolveWireCodec(name string) (WireCodec, error) {
	return defaultWireCodecRegistry.Resolve(name)
}

func ListWireCodecs() []string {
	return defaultWireCodecRegistry.List()
}

func normalizeWireCodecKey(name string) string {
	return strings.ToLower(strings.TrimSpace(name))
}

func mustRegisterWireCodec(codec WireCodec) {
	if err := RegisterWireCodec(codec); err != nil {
		panic(err)
	}
}

type routeWireCodec struct {
	name    string
	aliases []string
	routes  []string
	mount   func(s *Server, mux *http.ServeMux) error
}

func (c routeWireCodec) Name() string { return c.name }

func (c routeWireCodec) Aliases() []string { return append([]string(nil), c.aliases...) }

func (c routeWireCodec) Routes() []string { return append([]string(nil), c.routes...) }

func (c routeWireCodec) Mount(s *Server, mux *http.ServeMux) error {
	if s == nil {
		return ErrNilWireCodecServer
	}
	if mux == nil {
		return ErrNilWireCodecMux
	}
	if c.mount == nil {
		return nil
	}
	return c.mount(s, mux)
}

func init() {
	registerBuiltinWireCodecs()
}

func registerBuiltinWireCodecs() {
	mustRegisterWireCodec(routeWireCodec{
		name:    "openai_chat",
		aliases: []string{"openai", "openai-chat", "chat_completions"},
		routes:  []string{"/v1/chat/completions", "/v1/completions"},
		mount: func(s *Server, mux *http.ServeMux) error {
			mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
			mux.HandleFunc("/v1/completions", s.handleCompletions)
			return nil
		},
	})
	mustRegisterWireCodec(routeWireCodec{
		name:    "anthropic_messages",
		aliases: []string{"anthropic", "anthropic-messages", "messages"},
		routes:  []string{"/v1/messages", "/v1/messages/count_tokens"},
		mount: func(s *Server, mux *http.ServeMux) error {
			s.RegisterAnthropicMessagesRoutes(mux)
			return nil
		},
	})
	mustRegisterWireCodec(routeWireCodec{
		name:    "gemini_generate_content",
		aliases: []string{"gemini", "gemini-generate-content", "generate_content"},
		routes:  []string{"/v1beta/"},
		mount: func(s *Server, mux *http.ServeMux) error {
			mux.HandleFunc("/v1beta/", s.handleGeminiGenerateContent)
			return nil
		},
	})
	mustRegisterWireCodec(routeWireCodec{
		name:    "deepseek_anthropic",
		aliases: []string{"deepseek-anthropic", "deepseek_messages"},
		routes:  []string{"/anthropic/v1/messages", "/anthropic/v1/messages/count_tokens"},
		mount: func(s *Server, mux *http.ServeMux) error {
			mux.HandleFunc("/anthropic/v1/messages", s.HandleAnthropicMessages)
			mux.HandleFunc("/anthropic/v1/messages/count_tokens", s.HandleAnthropicCountTokens)
			return nil
		},
	})
}
