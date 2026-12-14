# internal/ctxmmu — Context MMU, Paged KV & COW Map

Context Memory Management Unit (`MMU`), decoupled paged `KVPool`, copy-on-write (`COW`) subagent/speculation trees, epoch-scoped `PromptTrie`, sliding-window `Compactor`, and zero-copy observation admission.

## Concerns & Entry Points

| Concern | Entry Points | Key Symbols |
|---|---|---|
| `kv-cache` | `internal/ctxmmu/kv_pool.go`, `internal/ctxmmu/paged_store.go`, `internal/ctxmmu/prefix_trie.go`, `internal/ctxmmu/compactor.go` | `KVPool`, `KVPoolConfig`, `PagedStore`, `PromptTrie`, `Compactor` |
| `cuda-hotreload` | `internal/ctxmmu/prefix_trie.go` | `PromptEpochKey`, `NewPromptTrie` |
| `speculative` | `internal/ctxmmu/cow.go` | `MaxCandidateTreeDepth`, `ForkCOWSession`, `AppendCOWTokens`, `ReleaseCOWSession` |
| `scheduler` | `internal/ctxmmu/admission.go`, `internal/ctxmmu/mmu.go` | `ZeroCopyAdmission`, `NewZeroCopyAdmission`, `MMU`, `DefaultAdmissionAlign` |

## Key Invariants

- `PromptEpochKey` keys prefix trie subtrees by `(ModelRev, AdapterID, AdapterEpoch)` so kernel or adapter hot-swaps invalidate stale KV fail-closed.
- `KVPool` refuses swapping shared physical blocks (`ErrBlockShared`) and surfaces swapped blocks explicitly (`ErrBlockSwapped`).
- COW candidate speculation tree depth is bounded by `MaxCandidateTreeDepth = 8` (`ErrMaxTreeDepth`); `VerifyPrefixWarmth` ensures compaction preserves shared prefixes.
- `ZeroCopyAdmission` falls back explicitly on empty payloads, non-4096-aligned buffers, or compressed MIMEs.

## Fast Test (<10s)

```sh
go test -count=1 -short ./internal/ctxmmu -run "TestDecoupledKVPoolPaging|TestKVPoolCopyOnWriteSharing|TestCOWPageTable_ForkSession|TestCOWTreeSpeculation|TestPrefixCacheWarmthPreserved|TestAdmitZeroCopyFastPath|TestTieredPromptCache_PrefixTrie"
```
