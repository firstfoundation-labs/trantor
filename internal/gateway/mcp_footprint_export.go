package gateway

import (
	"encoding/json"

	"firstfoundation.si/trantor/internal/chatabi"
)

func MCPFloorToolDefs() []chatabi.ToolDef {
	descs := toolDescriptors()
	out := make([]chatabi.ToolDef, 0, len(descs))
	for _, d := range descs {
		name, _ := d["name"].(string)
		desc, _ := d["description"].(string)
		var params json.RawMessage
		switch s := d["inputSchema"].(type) {
		case json.RawMessage:
			params = s
		case []byte:
			params = s
		case nil:
			// tool with no declared inputSchema — priced as zero parameter bytes
		default:
			if b, err := json.Marshal(s); err == nil {
				params = b
			}
		}
		out = append(out, chatabi.ToolDef{
			Type: "function",
			Function: chatabi.ToolDefFunction{
				Name:        name,
				Description: desc,
				Parameters:  params,
			},
		})
	}
	return out
}
