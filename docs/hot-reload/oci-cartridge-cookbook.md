# Stage-1 GHCR OCI Kernel Cartridge Cookbook

> **Scope:** Package, sign, push, pull, verify, and hot-reload CUDA PTX kernel cartridges over standard **GHCR (GitHub Container Registry)** OCI Distribution using existing `internal/enginepkg/manager.go` — with **zero custom hosted registry backend**, a frozen `<=8`-field `SlotDescriptor` (`FakSlotArgPack` 60-byte) ABI, and canonical RFC 8785 JCS v2 receipts.

---

## 1. Architecture & Canonical `SlotDescriptor` ABI (Slot `#24+` Freeze)

Legacy hot-reload slots `0..22` (`MaxFrozenLegacySlotCount = 23` in `internal/compute/slot_descriptor.go`) are **frozen** at the existing `hotReloadCatalog` ceiling. No new bespoke 10–25+ positional C-ABI slots may be added.

Every new cartridge slot (`slot_id >= 23`, i.e., slot `#24+`) **MUST** use the canonical 8-parameter, 60-byte `FakSlotArgPack` ABI verified statically by `internal/compute/cubinelf/slotabi.go` (`VerifyImageSlotABI`) and packed/validated by `internal/compute/slot_descriptor.go`:

```c
// CanonicalSlotABISignature (60 bytes little-endian, 7x uint64 + 1x uint32)
extern "C" __global__ void k_cartridge_entry(
    uint64_t output_ptr,   // offset  0, size 8 (required non-zero)
    uint64_t input_ptr,    // offset  8, size 8 (required non-zero)
    uint64_t weight_ptr,   // offset 16, size 8
    uint64_t aux_ptr,      // offset 24, size 8 (required when SlotFlagHasAux)
    uint64_t scratch_ptr,  // offset 32, size 8 (required when SlotFlagHasScratch)
    uint64_t dims_pack,    // offset 40, size 8 (PackSlotDims(m, n): low32=m, high32=n)
    uint64_t params_ptr,   // offset 48, size 8 (device pointer to op-specific param struct; required when SlotFlagHasParams or legacy >8 args)
    uint32_t flags         // offset 56, size 4 (bitmask: SlotFlagHasAux | SlotFlagHasScratch | SlotFlagHasParams | SlotFlagAsyncStream | SlotFlagDeterministic)
);
```

Launch geometry and stream binding travel out-of-band in `SlotLaunchSidecar` (`GridX/Y/Z`, `BlockX/Y/Z`, `SharedMemBytes`, `StreamHandle`), keeping the kernel parameter pack fixed at 60 bytes regardless of op complexity:

- `ValidateSlotCatalogFreeze(catalog)` rejects any `slot_id >= 23` that does not match `CanonicalSlotABISignature` (`<= 8` params).
- `AdaptCatalogSlotToDescriptor(op, binding)` bridges existing high-Amdahl catalog ops (`q4k_mmvq`, `flash_attention`, `gdn_decode` / `gdn_ssm_decode`) into a validated `SlotDescriptor` + `SlotLaunchSidecar` + `[60]byte` `PackedArgs`.
- `cubinelf.VerifyImageSlotABI(image, entry)` rejects CUDA Dynamic Parallelism (`cudaLaunchDevice*`, `cudaDeviceSynchronize`) and parameter layout mismatches before any driver `cuModuleLoadData` call.

---

## 2. Stage-1 GHCR OCI Workflow (Zero Hosted Registry Backend)

All OCI packaging, signing, pushing, pulling, lockfile pinning, and offline airgap bundling use the existing `internal/enginepkg/manager.go` + `internal/ociartifact` client directly against `ghcr.io` (or any OCI 1.1 registry supporting Referrers API).

### Step 1: Compile & Verify Cartridge PTX Locally

```sh
# Compile cartridge CUDA source to sm_120 PTX (or let NVRTC compile in-process)
nvcc --ptx -arch=sm_120 -O3 -o ./cartridge/k_q4k_mmvq.ptx ./cartridge/k_q4k_mmvq.cu
```

Prepare a canonical hardware receipt JSON (`receipt.json`, `schema: "trantor.engine.receipt/v1"`, `witness_class: "HW-WITNESSED"`). Note that `enginepkg.Publish` **enforces fail-closed `RECEIPT_REQUIRED`** for `kind=kernel-bundle`: publishing a kernel bundle without `--receipt` is rejected.

### Step 2: Package, Sign, and Push to GHCR (with OCI Receipt Referrer)

```sh
# Authenticate standard OCI credentials (GHCR token with write:packages)
# Export local OCI layout, sign manifest, push cartridge + OCI Referrers receipt to GHCR:
trantor engine publish \
  --dir ./cartridge \
  --name @trantor/q4k-mmvq-sm120 \
  --version 0.1.0 \
  --kind kernel-bundle \
  --plane hardware \
  --trust-class ptx \
  --target-accelerator cuda:sm_120 \
  --receipt ./receipt.json \
  --sign-key ./keys/cartridge-ed25519.pem \
  --out-layout ./out/q4k-mmvq-oci \
  --registry https://ghcr.io \
  --repo firstfoundation-labs/trantor-cartridges/q4k-mmvq-sm120 \
  --tag v0.1.0 \
  --json
```

What `enginepkg.Publish` does:
1. Builds an OCI image manifest with annotations `io.trantor.package.kind=kernel-bundle`, `io.trantor.package.plane=hardware`, `io.trantor.package.trust_class=ptx`, and `io.trantor.package.target.accelerator=cuda:sm_120`.
2. Signs `manifest.json` when `--sign-key` is supplied (`ociartifact.SignArtifact`).
3. Pushes the cartridge manifest & blobs to `ghcr.io/<repo>:<tag>` via `ociartifact.Client.Push`.
4. Attaches the hardware receipt as an OCI 1.1 Referrer (`ociartifact.BuildEngineReceiptReferrer` + `client.PushReferrer`) bound to `subject_digest == art.Manifest.Digest`.

### Step 3: Pull, Verify Receipt Referrer, and Pin in `engine.lock.json`

```sh
# Pull by immutable digest (or tag resolved to digest), verify OCI receipt referrer,
# cache blobs under .trantor/cache/oci/, and pin SHA in engine.lock.json v2:
trantor engine add \
  --dir ./my-engine \
  --init \
  --registry https://ghcr.io \
  --repo firstfoundation-labs/trantor-cartridges/q4k-mmvq-sm120 \
  --ref sha256:cbf49a9b762e8a80071cfe238dd08a287b80859a239c15dd565e72d94ae13253 \
  --verify-key ./keys/cartridge-ed25519.pub \
  --json

# Verify frozen lockfile & local blob digests:
trantor engine verify --dir ./my-engine --json

# Optional: install offline from an airgap .fakpack bundle:
trantor engine bundle --dir ./my-engine --out ./q4k-mmvq.fakpack --json
trantor engine install --dir ./my-engine --bundle ./q4k-mmvq.fakpack --frozen-lockfile --offline --json
```

### Step 4: Live Parity-Gated Hot-Reload (and O(1) Rollback)

```sh
# Dry-run parity check without committing:
trantor engine reload \
  --url http://127.0.0.1:8081 \
  --component q4k_mmvq \
  --plane hardware \
  --artifact ./cartridge/k_q4k_mmvq.ptx \
  --parity \
  --dry-run \
  --json

# Commit with parity gate + automatic rollback on regression:
trantor engine reload \
  --url http://127.0.0.1:8081 \
  --component q4k_mmvq \
  --plane hardware \
  --artifact ./cartridge/k_q4k_mmvq.ptx \
  --parity \
  --rollback-on-regression \
  --json

# Instant O(1) rollback to built-in generation 0:
trantor engine rollback --url http://127.0.0.1:8081 --component q4k_mmvq --generation 0 --json
```

---

## 3. PR-Ready 3-Line Receipt (`pkg/enginekit.FormatReceiptMarkdown`)

Generated directly via `enginekit.ComputeCartridgeReceiptSummaryDigest` + `enginekit.FormatReceiptMarkdown` from the `[HW-WITNESSED]` RTX 5080 proof below:

```markdown
**PIVOT_P4** [HW-WITNESSED] | op=`Q4KMMVQ` | cartridge=`ghcr.io/firstfoundation-labs/trantor-cartridges/q4k-mmvq-sm120@sha256:cbf49a9b762e8a80071cfe238dd08a287b80859a239c15dd565e72d94ae13253` | target=`rtx5080-sm_120-aegis-trantor`
s_o=68.1% | ABAB(N=100) speedup=-0.06% (95% CI [-0.16%, +0.04%]) | max_kl=0.00e+00 | tokens=64
weight_reupload=0B | inactive_overhead=3.342% | receipt=`sha256:da57a20c548fdf3604f75dffcf4e6186fa5fe30706ce0bf2aaa73f21b6a42fac`
```

---

## 4. Verbatim `[HW-WITNESSED]` High-Amdahl Proof Results (`owned-rtx5080-aegis`)

### Hardware & Lease Provenance

| Field | Observed Value |
| :--- | :--- |
| **Node / Host** | `owned-rtx5080-aegis` (`host=aegis-trantor`) |
| **GPU** | `NVIDIA GeForce RTX 5080` (`sm_120`, compute capability `12.0`, 16,303 MiB / 17,094,934,528 B VRAM) |
| **GPU UUID** | `GPU-3e9fda0a-061a-6eb7-26c3-541bf8489090` |
| **Driver / CUDA** | NVIDIA Driver `615.78.08` / CUDA `13.4` (`V13.4.92`) |
| **Exclusive `nvlease` ID** | `hwl-b7761ae0a0a705f8` (`kind=measure`, `holder=agy-p3-oci`, `purpose=prog-inf-p3-high-amdahl-oci-cartridge`, `epoch=10`) |
| **VRAM Isolation** | `trantor-inkling2-mini-128k.service` stopped during measurement (`10 MiB` used / `15,916 MiB` free) |
| **`hil --probe` Summary** | `trantor-serve hil --probe --json`: `kind="cuda"`, `device_name="NVIDIA GeForce RTX 5080"`, `architecture="sm_120"`, `physical_available=true`, `execution_mode="cuda_physical"`, `memory_total_bytes=17094934528` |
| **Decode-Slot Parity Smoke** | `go test -tags cuda -v ./internal/compute -run TestCUDAHotReloadDecodeSlotsParityAndRollback -count=1`: `PASS` (`0.62s`, covering `argmax`, `q4k_gemv`, `q8_0_gemv`, `rope`, `flash_attention`, `q4k_mmvq`, `q6k_lm_head`, `gdn_ssm_decode`) |

### `N=100` Interleaved ABAB Measurement (`Q4KMMVQ`, Slot `#12`)

Workload: Qwen/LLaMA-scale single-token decode step (`hidden=4096`, `kv_dim=1024`, `intermediate=11008`, `n_heads=32`, `n_kv_heads=8`, `head_dim=128`, `ctx_len=2048`, `vocab=4096`, `109,117,440 B` = `104.06 MiB` Q4_K weights pinned in VRAM; 200-step steady-state GPU warmup; `N=100` counterbalanced AB/BA pairs, 4 decode steps per arm).

| Metric | Gate | Measured (`[HW-WITNESSED]`) | Status |
| :--- | :--- | :--- | :--- |
| **Target Op & Slot** | `s_o >= 15%` | `Q4KMMVQ` (`q4k_mmvq`, slot `#12`) | — |
| **Op Wall Share (`op_wall_share_pct`)** | `>= 15.0%` | **`68.10%`** (`161.74 µs / 237.49 µs` per decode step) | **PASS** |
| **ABAB `N=100` Speedup** | — | **`-0.06%`** (`984.41 µs` Arm A built-in vs `985.00 µs` Arm B `__dp4a` PTX cartridge) | Parity (BW-bound) |
| **ABAB 95% CI (`df=99`)** | — | **`[-0.16%, +0.04%]`** (`sd = 0.49%`) | — |
| **Max Logit KL (`max_logit_kl`)** | `<= 1e-4` | **`0.00e+00`** (`parity_max_abs_diff = 0`) | **PASS** |
| **Non-Vacuous Tokens (`tokens_verified`)** | `>= 64` | **`64 / 64`** exact greedy match (`baseline_greedy_sha256 == rollback_greedy_sha256 == sha256:d5ff8dd093bc100c9cc0e1f1a1838b5cb2aae6a86c7a42406706deb9c0078e52`) | **PASS** |
| **Live Cartridge GPU Launches (64 tok)** | `> 0` | **`512`** (`8 Q4KMMVQ projections x 64 tokens`) | **PASS** |
| **Weight Re-upload (`weight_reupload_bytes`)** | `0 B` | **`0 B`** (`0 GiB`; `109,117,440 B` pinned device pointers unchanged) | **PASS** |
| **PTX Compile Latency (NVRTC `sm_120`)** | — | **`212.25 ms`** cold / **`0.043 ms`** warm cache (`ptx_sha256=sha256:cbf49a9b762e8a80071cfe238dd08a287b80859a239c15dd565e72d94ae13253`) | — |
| **Inactive Overhead (`inactive_overhead_pct`)** | `<= 0.2%` | **`3.342%`** (`951.95 µs` pre-reload vs `983.77 µs` post-rollback; replicated at `3.907%` on cold warmup) | **FAIL (`>2%` drift -> `PIVOT_P4`)** |
| **Canonical JCS v2 Receipt SHA-256** | non-vacuous | `sha256:da57a20c548fdf3604f75dffcf4e6186fa5fe30706ce0bf2aaa73f21b6a42fac` | **VERIFIED** |
| **Gate Evaluation (`EvaluateHighAmdahlGates`)** | all pass | `pass=false` (`[inactive_overhead_pct=3.342% > 0.2%]`) -> Verdict **`PIVOT_P4`** | **`PIVOT_P4`** |

### Service Restore & Lease Release Confirmation

- **Service restored:** `trantor-inkling2-mini-128k.service` restarted on `aegis-trantor` (`systemctl is-active` = `active`, `13,030 MiB` VRAM resident / `2,896 MiB` free).
- **Health endpoint verified:** `GET http://127.0.0.1:8081/healthz` returned **`HTTP 200`**.
- **Lease released:** `trantor-run trantor-sync nvlease release --id hwl-b7761ae0a0a705f8 --holder agy-p3-oci --apply --json` succeeded (`verdict="ok"`), and `trantor-run trantor-sync nvlease status --json` confirmed `owned-rtx5080-aegis` is **`free=true`**.

---

## 5. Honest Verdict & P4 Coarsened Graph-Bank Swap Pivot (`PIVOT_P4`)

Although `Q4KMMVQ` satisfies the high-Amdahl wall-share gate (`s_o = 68.10% >= 15%`), achieves bit-exact 64-token logit parity (`max_logit_kl = 0.00e+00`, `64/64` exact greedy tokens), executes 512 live GPU launches with `0 B` weight re-upload, and matches built-in throughput within noise (`-0.06%`, 95% CI `[-0.16%, +0.04%]`), the physical RTX 5080 measurement revealed a **repeatable `+3.342%` post-reload/post-rollback latency drift** (`951.95 µs -> 983.77 µs` on a 4-step decode burst, even after a 200-step GPU clock stabilization warmup and rollback to generation `0` with `g_hr_active_mask == 0`).

### Root Cause
Per-op hot-reload via `cuModuleLoadData` / `cuModuleUnload` + `fcuda_graph_reset()` perturbs the CUDA driver context and decode-graph residency state on the hot path. Because `+3.342%` violates both the `<= 0.2%` inactive-overhead gate and the `> 2%` drift ceiling, per-op live kernel swaps on decode-critical `sm_120` paths trigger the **P4 Coarsened Graph-Bank Swap Pivot**:

1. **Pre-captured immutable graph banks:** Instead of calling `cuModuleLoadData` and `fcuda_graph_reset()` on individual op slots during decode, build and validate candidate PTX cartridges on an auxiliary stream/context into an immutable `cudaGraphExec_t` bank (whole-layer or whole-step coarsened graph).
2. **Epoch-RCU bank pointer swap:** Publish the verified graph-bank handle atomically through `graphswapc.EpochRCURing` (already wired in `internal/compute/cuda_hotreload_cuda.go:AttachCUDAHotReloadEpochRCU`) and retire the superseded graph bank only after all in-flight decode epochs drain.
3. **Zero inactive overhead:** When no cartridge bank is active, decode launches the baseline `cudaGraphExec_t` directly with zero per-op dispatch branches and zero driver module churn on the decode thread.
4. **Stage-1 OCI packaging remains unchanged:** The GHCR OCI cartridge format (`internal/enginepkg/manager.go`), `<=8`-field `SlotDescriptor` (`FakSlotArgPack` 60B) ABI, and 3-line JCS v2 receipts (`pkg/enginekit/receipt_markdown.go`) carry forward unmodified into P4 graph-bank cartridges.
