package servingwire

import (
	"fmt"
	"net/http"
	"strings"
)

const (
	Schema       = "trantor.serving-wire/v1"
	CompatWindow = "dual-accept-waves-0-4"

	EndpointMessages        = "/v1/messages"
	EndpointChatCompletions = "/v1/chat/completions"
	EndpointTrantorMCP      = "/v1/trantor/mcp"

	HeaderTrantorSaturation = "X-Trantor-Saturation"
	HeaderFakSaturation     = "X-Trantor-Saturation"
	HeaderTrantorRequestID  = "X-Trantor-Request-Id"
	HeaderFakRequestID      = "X-Trantor-Request-Id"
)

type HeaderPair struct {
	Primary string `json:"primary"`
	Legacy  string `json:"legacy"`
}

type ContractManifest struct {
	Schema       string       `json:"schema"`
	CompatWindow string       `json:"compat_window"`
	Endpoints    []string     `json:"endpoints"`
	Headers      []HeaderPair `json:"headers"`
	ABIFrozen    bool         `json:"abi_frozen,omitempty"`
}

func DefaultManifest() ContractManifest {
	return ContractManifest{
		Schema:       Schema,
		CompatWindow: CompatWindow,
		Endpoints: []string{
			EndpointMessages,
			EndpointChatCompletions,
			EndpointTrantorMCP,
		},
		Headers: []HeaderPair{
			{Primary: HeaderTrantorSaturation, Legacy: HeaderFakSaturation},
			{Primary: HeaderTrantorRequestID, Legacy: HeaderFakRequestID},
		},
		ABIFrozen: true,
	}
}

func (m ContractManifest) Validate() error {
	if m.Schema != Schema {
		return fmt.Errorf("servingwire: schema %q != %q", m.Schema, Schema)
	}
	if strings.TrimSpace(m.CompatWindow) == "" {
		return fmt.Errorf("servingwire: compat_window required")
	}
	if len(m.Endpoints) == 0 {
		return fmt.Errorf("servingwire: endpoints required")
	}
	return nil
}

func DualHeader(h http.Header, primary, legacy string) string {
	if v := strings.TrimSpace(h.Get(primary)); v != "" {
		return v
	}
	return strings.TrimSpace(h.Get(legacy))
}
