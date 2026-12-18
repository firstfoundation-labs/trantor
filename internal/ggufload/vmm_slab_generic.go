package ggufload

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute"
)

type genericSlabUploadItem struct {
	entry      SlabDeviceEntry
	mainBytes  []byte
	scaleBytes []byte
}

func OpenModelToVMMSlab(path string, be compute.Backend) (*LoadedSlabModel, int, unsafe.Pointer, int64, *GGUFTensorSlabManifest, error) {
	vmm, ok := be.(compute.VMMSlabBackend)
	if !ok || !vmm.VMMAvailable() {
		return nil, -1, nil, 0, nil, fmt.Errorf("vmm slab: backend does not support CUDA VMM")
	}
	ws, err := OpenWeights(path)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	arch, _ := ws.File.String("general.architecture")
	if arch == inkling2ArchLoop || arch == inkling2ArchBase {
		_ = ws.Close()
		ink2, exportFD, base, slabBytes, ink2Manifest, err := OpenInkling2LoopDeviceToVMMSlab(path, be)
		if err != nil {
			return nil, -1, nil, 0, nil, err
		}
		manifest := ink2Manifest.ToGeneric()
		return &LoadedSlabModel{
			Manifest:    manifest,
			ModelFamily: manifest.ModelFamily,
			Arch:        manifest.Arch,
			Inkling2:    ink2,
		}, exportFD, base, slabBytes, manifest, nil
	}
	defer ws.Close()

	sz, mt, sum, err := GGUFIdentity(path)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}

	var items []genericSlabUploadItem
	var hostVecs []SlabHostVec
	var hostMats []SlabHostMat
	var hostExperts []SlabHostExperts
	var arena []float32
	var totalBytes int64
	maxLayer := -1

	for _, info := range ws.File.Tensors {
		raw, _, err := ws.TensorBytes(info.Name)
		if err != nil {
			return nil, -1, nil, 0, nil, err
		}
		layer, role := parseGenericSlabTensorName(info.Name)
		if layer > maxLayer {
			maxLayer = layer
		}
		switch len(info.Dims) {
		case 1:
			vec, err := dequantF32(info, raw)
			if err != nil {
				return nil, -1, nil, 0, nil, fmt.Errorf("vmm slab: dequant %s: %w", info.Name, err)
			}
			off := len(arena)
			arena = append(arena, vec...)
			hostVecs = append(hostVecs, SlabHostVec{
				Role:   role,
				Layer:  layer,
				SubIdx: 0,
				Offset: off,
				Len:    len(vec),
			})
		case 2, 3:
			cols := int(info.Dims[0])
			rows := int(info.Dims[1])
			experts := 0
			isExpert := false
			totalRows := rows
			if len(info.Dims) == 3 {
				isExpert = true
				experts = int(info.Dims[2])
				totalRows = experts * rows
			}
			prep, perr := PrepareSlabTensorPayload(info.Type, raw, totalRows, cols)
			if perr != nil {
				var unsupported *UnsupportedInkling2LoopTensorTypeError
				if errors.As(perr, &unsupported) {
					if isExpert {
						hostExperts = append(hostExperts, SlabHostExperts{
							Role:    role,
							Layer:   layer,
							Typ:     info.Type,
							Rows:    rows,
							Cols:    cols,
							Experts: experts,
							Raw:     raw,
						})
					} else {
						hostMats = append(hostMats, SlabHostMat{
							Role:     role,
							Layer:    layer,
							Name:     info.Name,
							Typ:      info.Type,
							Rows:     rows,
							Cols:     cols,
							RowBytes: genericHostMatRowBytes(raw, rows),
							Raw:      raw,
						})
					}
					continue
				}
				return nil, -1, nil, 0, nil, fmt.Errorf("vmm slab: prepare %s: %w", info.Name, perr)
			}
			entry := prep.Entry
			entry.IsExpert = isExpert
			entry.Role = role
			entry.TensorName = info.Name
			entry.Layer = layer
			entry.Rows = rows
			entry.Cols = cols
			entry.Experts = experts
			entry.Offset = totalBytes
			entry.Bytes = int64(len(prep.MainBytes))
			totalBytes = align256(totalBytes + entry.Bytes)
			if len(prep.ScaleBytes) > 0 {
				entry.ScaleOffset = totalBytes
				entry.ScaleBytes = int64(len(prep.ScaleBytes))
				totalBytes = align256(totalBytes + entry.ScaleBytes)
			}
			items = append(items, genericSlabUploadItem{
				entry:      entry,
				mainBytes:  prep.MainBytes,
				scaleBytes: prep.ScaleBytes,
			})
		default:
			vec, err := dequantF32(info, raw)
			if err != nil {
				return nil, -1, nil, 0, nil, fmt.Errorf("vmm slab: dequant %s: %w", info.Name, err)
			}
			off := len(arena)
			arena = append(arena, vec...)
			hostVecs = append(hostVecs, SlabHostVec{
				Role:   role,
				Layer:  layer,
				SubIdx: 0,
				Offset: off,
				Len:    len(vec),
			})
		}
	}

	reqBytes := totalBytes
	if reqBytes <= 0 {
		reqBytes = 256
	}
	tvmm, useTransient := be.(compute.TransientVMMSlabBackend)
	useTransient = useTransient && tvmm.TransientVMMAvailable()

	var (
		base         unsafe.Pointer
		alignedBytes int64
		exportFD     int
	)
	if useTransient {
		sess, cerr := tvmm.CreateTransientVMMSlab(reqBytes)
		if cerr != nil {
			return nil, -1, nil, 0, nil, &vmmSlabCreateError{err: cerr}
		}
		alignedBytes = sess.AlignedBytes()
		exportFD = sess.ExportFD()
		for _, it := range items {
			if len(it.mainBytes) > 0 {
				if err := sess.CopyToSlab(it.entry.Offset, it.mainBytes); err != nil {
					_ = sess.Detach()
					closeInkling2VMMSlabExportFD(be, exportFD)
					return nil, -1, nil, 0, nil, err
				}
			}
			if len(it.scaleBytes) > 0 {
				if err := sess.CopyToSlab(it.entry.ScaleOffset, it.scaleBytes); err != nil {
					_ = sess.Detach()
					closeInkling2VMMSlabExportFD(be, exportFD)
					return nil, -1, nil, 0, nil, err
				}
			}
		}
		if err := sess.Detach(); err != nil {
			closeInkling2VMMSlabExportFD(be, exportFD)
			return nil, -1, nil, 0, nil, err
		}
	} else {
		base, alignedBytes, exportFD, err = vmm.CreateVMMSlab(reqBytes)
		if err != nil {
			return nil, -1, nil, 0, nil, &vmmSlabCreateError{err: err}
		}
		for _, it := range items {
			if len(it.mainBytes) > 0 {
				if err := vmm.CopyToVMMSlab(unsafe.Add(base, it.entry.Offset), it.mainBytes); err != nil {
					closeInkling2VMMSlabExportFD(be, exportFD)
					_ = vmm.ReleaseVMMSlab(base, alignedBytes)
					return nil, -1, nil, 0, nil, err
				}
			}
			if len(it.scaleBytes) > 0 {
				if err := vmm.CopyToVMMSlab(unsafe.Add(base, it.entry.ScaleOffset), it.scaleBytes); err != nil {
					closeInkling2VMMSlabExportFD(be, exportFD)
					_ = vmm.ReleaseVMMSlab(base, alignedBytes)
					return nil, -1, nil, 0, nil, err
				}
			}
		}
	}

	var arenaBytes []byte
	if len(arena) > 0 {
		arenaBytes = make([]byte, len(arena)*4)
		copy(arenaBytes, unsafe.Slice((*byte)(unsafe.Pointer(&arena[0])), len(arena)*4))
	}
	entries := make([]SlabDeviceEntry, len(items))
	for i, it := range items {
		entries[i] = it.entry
	}
	hp := extractGenericSlabHParams(ws.File, arch, maxLayer+1)
	placement := Inkling2DevicePlacement{
		ResidentLayers:   hp.Layers,
		DenseBytes:       totalBytes,
		ResidentBytes:    alignedBytes,
		MappedHostStacks: len(hostExperts),
	}
	manifest := &GGUFTensorSlabManifest{
		Version:            TensorSlabLayoutVersion,
		ModelFamily:        hp.ModelFamily,
		Arch:               hp.Arch,
		GGUFPath:           path,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		HParams:            hp,
		Placement:          placement,
		SlabBytes:          alignedBytes,
		Float32ArenaBytes:  arenaBytes,
		HostVecs:           hostVecs,
		HostMats:           hostMats,
		HostExperts:        hostExperts,
		FullLayers:         hp.Layers,
		DeviceEntries:      entries,
	}
	if useTransient {
		return &LoadedSlabModel{
			Manifest:    manifest,
			ModelFamily: manifest.ModelFamily,
			Arch:        manifest.Arch,
		}, exportFD, nil, alignedBytes, manifest, nil
	}
	loaded := bindGenericLoadedSlabModel(be, vmm, base, alignedBytes, manifest, arena)
	return loaded, exportFD, base, alignedBytes, manifest, nil
}

func bindGenericLoadedSlabModel(be compute.Backend, vmm compute.VMMSlabBackend, base unsafe.Pointer, slabBytes int64, manifest *GGUFTensorSlabManifest, arena []float32) *LoadedSlabModel {
	tensors := make(map[string]compute.Tensor, len(manifest.DeviceEntries))
	var layerTensors []map[string]compute.Tensor
	if manifest.HParams.Layers > 0 {
		layerTensors = make([]map[string]compute.Tensor, manifest.HParams.Layers)
	}
	for _, e := range manifest.DeviceEntries {
		ptr := unsafe.Add(base, e.Offset)
		var scales unsafe.Pointer
		if e.ScaleBytes > 0 {
			scales = unsafe.Add(base, e.ScaleOffset)
		}
		rows := e.Rows
		if e.IsExpert && e.Experts > 0 {
			rows = e.Experts * e.Rows
		}
		t := vmm.NewSlabTensor(ptr, int(e.Bytes), scales, int(e.ScaleBytes), []int{rows, e.PadK}, e.Dtype, e.Layout, slabQuantSpecForEntry(e))
		tensors[slabEntryKey(e)] = t
		if e.Layer >= 0 && e.Layer < len(layerTensors) {
			if layerTensors[e.Layer] == nil {
				layerTensors[e.Layer] = make(map[string]compute.Tensor)
			}
			layerTensors[e.Layer][e.Role] = t
		}
	}
	hostVecs := make(map[string][]float32, len(manifest.HostVecs))
	for _, hv := range manifest.HostVecs {
		v := make([]float32, hv.Len)
		copy(v, arena[hv.Offset:hv.Offset+hv.Len])
		hostVecs[slabHostVecKey(hv)] = v
	}
	hostMats := make(map[string]*inkling2QuantMatrix, len(manifest.HostMats))
	for _, hm := range manifest.HostMats {
		key := hm.Name
		if key == "" {
			key = hm.Role
		}
		hostMats[key] = &inkling2QuantMatrix{
			name: hm.Name, typ: hm.Typ, raw: hm.Raw,
			rows: hm.Rows, cols: hm.Cols, rowBytes: hm.RowBytes,
		}
	}
	closer := &inkling2VMMSlabCloser{
		vmm:       vmm,
		be:        be,
		base:      base,
		slabBytes: slabBytes,
		placement: manifest.Placement,
	}
	return &LoadedSlabModel{
		Manifest:     manifest,
		ModelFamily:  manifest.ModelFamily,
		Arch:         manifest.Arch,
		Tensors:      tensors,
		LayerTensors: layerTensors,
		HostVecs:     hostVecs,
		HostMats:     hostMats,
		HostExperts:  append([]SlabHostExperts(nil), manifest.HostExperts...),
		closer:       closer,
	}
}

func extractGenericSlabHParams(f *File, arch string, inferredLayers int) TensorSlabHParams {
	family := arch
	if family == "" {
		family = "generic"
	}
	hp := TensorSlabHParams{
		Arch:        arch,
		ModelFamily: family,
	}
	if cfg, err := f.Config(); err == nil {
		hp.Layers = cfg.NumLayers
		hp.HiddenDim = cfg.HiddenSize
		hp.Heads = cfg.NumHeads
		hp.KVHeads = cfg.NumKVHeads
		hp.HeadDim = cfg.HeadDim
		hp.VocabSize = cfg.VocabSize
		hp.Experts = cfg.NumExperts
		hp.ExpertsUsed = cfg.NumExpertsPerTok
	} else if arch != "" {
		if v, ok := f.Uint64(arch + ".block_count"); ok {
			hp.Layers = int(v)
		}
		if v, ok := f.Uint64(arch + ".embedding_length"); ok {
			hp.HiddenDim = int(v)
		}
		if v, ok := f.Uint64(arch + ".attention.head_count"); ok {
			hp.Heads = int(v)
		}
		if v, ok := f.Uint64(arch + ".attention.head_count_kv"); ok {
			hp.KVHeads = int(v)
		}
		if v, ok := f.Uint64(arch + ".attention.key_length"); ok {
			hp.HeadDim = int(v)
		}
		if v, ok := f.Uint64(arch + ".expert_count"); ok {
			hp.Experts = int(v)
		}
		if v, ok := f.Uint64(arch + ".expert_used_count"); ok {
			hp.ExpertsUsed = int(v)
		}
	}
	if hp.Layers <= 0 && inferredLayers > 0 {
		hp.Layers = inferredLayers
	}
	return hp
}

func parseGenericSlabTensorName(name string) (int, string) {
	if strings.HasPrefix(name, "blk.") {
		rest := name[len("blk."):]
		if dot := strings.IndexByte(rest, '.'); dot > 0 {
			if idx, err := strconv.Atoi(rest[:dot]); err == nil && idx >= 0 {
				role := strings.TrimSuffix(rest[dot+1:], ".weight")
				return idx, role
			}
		}
	}
	return -1, strings.TrimSuffix(name, ".weight")
}

func genericHostMatRowBytes(raw []byte, rows int) int {
	if rows <= 0 {
		return len(raw)
	}
	return len(raw) / rows
}
