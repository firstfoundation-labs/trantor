package computetrace

import (
	"strconv"
	"strings"
)

const qwen3Next = "Qwen3NextForCausalLM"

// The added residual feeds RMSNorm even though the tuple returns it second.
// FirstDivergence uses reference encounter order within each layer.
var qwen3NextOrder = []string{"gdn_core_normed", "attention_projected", "attn_residual", "attn_post_norm"}

// TorchStageMap classifies module outputs for one engine/HF architecture pair.
// Layered keys are module suffixes after model.layers.<n>.
type TorchStageMap struct {
	Engine, Architecture string
	Layered, Pre, Post   map[string]string
	Unmapped             map[string]string
}

// TorchStageMapFor returns a fresh map so callers cannot mutate the registry.
func TorchStageMapFor(engine, arch string) (TorchStageMap, bool) {
	if engine != "sglang" && engine != "vllm" {
		return TorchStageMap{}, false
	}
	m := TorchStageMap{Engine: engine, Architecture: arch, Layered: map[string]string{}, Pre: map[string]string{}, Post: map[string]string{}, Unmapped: map[string]string{}}
	switch arch {
	case "LlamaForCausalLM":
		m.Layered["output"] = "residual_streams"
		m.Layered["self_attn.o_proj.output"] = "attention_projected"
		m.Layered["mlp.output"] = "moe_sum"
	case qwen3Next:
		// SGLang 2cf8a1f43f6b and vLLM 77a7e5479aa4 flatten the gated
		// readout before out_proj. Its input survives fused norm paths
		// that have no norm hook. Only plain, single-rank tensors apply.
		m.Layered["linear_attn.out_proj.inputs.0"] = "gdn_core_normed"
		m.Layered["linear_attn.output"] = "attention_projected"
		m.Layered["post_attention_layernorm.output"] = "attn_post_norm"
		m.Layered["post_attention_layernorm.output.1"] = "attn_residual"
		m.Unmapped["linear_attn.in_proj_qkvz.output"] = "packed, possibly sharded QKVZ is not the recurrent readout"
		m.Unmapped["linear_attn.attn.output"] = "pre-gate readout does not expose convolution or recurrent state"
		m.Unmapped["linear_attn.out_proj.output"] = "use the enclosing linear_attn output once"
		m.Unmapped["output"] = "decoder output may defer the residual addition"
		m.Unmapped["output.1"] = "decoder residual is not the completed layer output"
	case "DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM":
		attn, mlp := "self_attn", "mlp"
		if engine == "vllm" {
			attn, mlp = "attn", "ffn"
		}
		m.Layered = map[string]string{"output": "residual_streams", attn + ".q_norm.output": "q_latent", attn + ".kv_norm.output": "kv_latent", attn + ".wo_b.output": "attention_projected", mlp + ".output": "moe_sum"}
		m.Unmapped[attn+".wq_b.output"] = "column-parallel shards require concatenation"
		m.Unmapped[attn+".wo_a.output"] = "column-parallel shards require concatenation"
	default:
		return TorchStageMap{}, false
	}
	return m, true
}

func (m TorchStageMap) classify(name string) (stage string, layer int, reason string) {
	if !strings.HasPrefix(name, "non_intrusive__") {
		return "", 0, "core field has no activation-stage contract"
	}
	path := strings.TrimPrefix(name, "non_intrusive__")
	if stage = m.Pre[path]; stage != "" {
		return stage, -1, ""
	}
	if stage = m.Post[path]; stage != "" {
		return stage, llamaCppPostLayer, ""
	}
	parts := strings.Split(path, ".")
	if len(parts) < 4 || parts[0] != "model" || parts[1] != "layers" {
		return "", 0, "module has no registered stage"
	}
	n, e := strconv.Atoi(parts[2])
	if e != nil || n < 0 {
		return "", 0, "module has no decoder-layer index"
	}
	suffix := strings.Join(parts[3:], ".")
	if strings.HasSuffix(suffix, ".output.0") {
		suffix = strings.TrimSuffix(suffix, ".0")
	}
	if suffix == "output.0" {
		suffix = "output"
	}
	if stage = m.Layered[suffix]; stage != "" {
		return stage, n, ""
	}
	if reason = m.Unmapped[suffix]; reason != "" {
		return "", n, reason
	}
	return "", n, "module output has no registered stage"
}
