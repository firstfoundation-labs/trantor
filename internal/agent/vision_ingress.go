package agent

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"strings"

	"firstfoundation.si/trantor/internal/chatabi"
	"firstfoundation.si/trantor/internal/model"
)

var (
	ErrNativeVisionIngress = errors.New("native vision ingress")
)

const maxNativeVisionImageBytes = 10 << 20

type visionPrefillKey struct{}

type nativeVisionPrefill struct {
	request        *model.MultimodalRequest
	imageTokenID   int
	sequenceTokens int
}

func (p *InKernelPlanner) withNativeVisionPrefill(ctx context.Context, prepared preparedPrompt) (context.Context, error) {
	if prepared.multimodal == nil {
		return ctx, nil
	}
	if p.backend != nil || p.dflash2 != nil || p.quant || p.q4k || p.metal || p.requireDeviceExecution ||
		(p.kvPrecision != "" && p.kvPrecision != model.KVPrecisionFP32) {
		return nil, fmt.Errorf("%w: native vision completion requires the CPU session path", model.ErrMultimodalDenied)
	}
	padID, ok := p.tok.ImagePadID()
	if !ok {
		return nil, fmt.Errorf("%w: tokenizer has no image pad token", model.ErrMultimodalDenied)
	}
	carrier := &nativeVisionPrefill{
		request: prepared.multimodal, imageTokenID: padID, sequenceTokens: prepared.promptTokens(),
	}
	return context.WithValue(ctx, visionPrefillKey{}, carrier), nil
}

type VisionImageInput = chatabi.VisionImageInput

func decodeVisionDataURL(rawURL string) (model.MultimodalImage, error) {
	if !strings.HasPrefix(rawURL, "data:") {
		return model.MultimodalImage{}, fmt.Errorf("%w: image_url must be an inline data URL", ErrNativeVisionIngress)
	}
	meta, payload, ok := strings.Cut(strings.TrimPrefix(rawURL, "data:"), ",")
	if !ok || !strings.HasSuffix(strings.ToLower(meta), ";base64") {
		return model.MultimodalImage{}, fmt.Errorf("%w: image data URL must use base64", ErrNativeVisionIngress)
	}
	mediaType := strings.ToLower(strings.TrimSpace(strings.TrimSuffix(meta, ";base64")))
	if mediaType == "" || strings.Contains(mediaType, ";") {
		return model.MultimodalImage{}, fmt.Errorf("%w: invalid image media type", ErrNativeVisionIngress)
	}
	if len(payload) > ((maxNativeVisionImageBytes+2)/3)*4 {
		return model.MultimodalImage{}, fmt.Errorf("%w: image payload exceeds %d bytes", ErrNativeVisionIngress, maxNativeVisionImageBytes)
	}
	data, err := base64.StdEncoding.Strict().DecodeString(payload)
	if err != nil || len(data) == 0 {
		return model.MultimodalImage{}, fmt.Errorf("%w: invalid base64 image payload", ErrNativeVisionIngress)
	}
	if len(data) > maxNativeVisionImageBytes {
		return model.MultimodalImage{}, fmt.Errorf("%w: image payload exceeds %d bytes", ErrNativeVisionIngress, maxNativeVisionImageBytes)
	}
	w, h, ok := sniffImageDimensions(data)
	if !ok {
		return model.MultimodalImage{}, fmt.Errorf("%w: unsupported or malformed image container", ErrNativeVisionIngress)
	}
	return model.MultimodalImage{MediaType: mediaType, Bytes: data, Width: w, Height: h}, nil
}

func (p *InKernelPlanner) visionTemplateAssociation() model.VisionTemplateAssociation {
	if p != nil && p.m != nil && p.m.Cfg.IsDeepSeekV41() && p.deepSeekV41ChatProfile == DeepSeekV411017GGUFTextProfile {
		return model.VisionTemplateAssociationDeepInfer
	}
	return model.VisionTemplateAssociationStrict
}

func prepareVisionMessages(messages []Message) ([]Message, []model.MultimodalImage, error) {
	var images []model.MultimodalImage
	var out []Message
	for i := range messages {
		if len(messages[i].VisionImages) == 0 {
			continue
		}
		if out == nil {
			out = append([]Message(nil), messages...)
		}
		out[i].Content = messages[i].VisionPrompt
		for _, input := range messages[i].VisionImages {
			image, err := decodeVisionDataURL(input.URL)
			if err != nil {
				return nil, nil, err
			}
			images = append(images, image)
		}
	}
	if out == nil {
		return messages, nil, nil
	}
	return out, images, nil
}

func visionEmbeddingTokens(req model.MultimodalRequest) int {
	var n int
	for _, part := range req.Parts {
		if part.Image != nil {
			n += len(part.Image.Vectors)
		}
	}
	return n
}

func visionSequenceTokens(req model.MultimodalRequest) int {
	var n int
	for _, part := range req.Parts {
		n += len(part.TokenIDs)
		if part.Image != nil {
			n += len(part.Image.Vectors)
		}
	}
	return n
}

func (p *InKernelPlanner) encodeVisionPrompt(ids []int, images []model.MultimodalImage, sp SampleParams) (*model.MultimodalRequest, *PromptMultimodalEncoding, error) {
	if len(images) == 0 {
		return nil, nil, nil
	}
	padID, ok := p.tok.ImagePadID()
	if !ok {
		padID = -1
	}
	association := p.visionTemplateAssociation()
	policy := model.MultimodalPolicy{Mode: sp.MultimodalMode, TemplateAssociation: association}
	req, verdict, err := p.m.EncodeImagePrompt(ids, padID, images, policy)
	if err != nil {
		return nil, nil, err
	}
	return &req, &PromptMultimodalEncoding{
		Decision: verdict.Decision, TemplateAssociation: association,
		Images: verdict.Images, ImageBytes: verdict.ImageBytes,
		EmbeddingTokens: visionEmbeddingTokens(req),
		TemplateTokens:  len(ids), SequenceTokens: visionSequenceTokens(req),
	}, nil
}
