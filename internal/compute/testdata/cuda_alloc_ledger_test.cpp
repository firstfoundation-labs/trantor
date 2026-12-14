// Fake-allocator harness for cuda/alloc_ledger.h. Host malloc stands in for
// cudaMalloc; the Go test parses each "read" line and asserts the contract.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "alloc_ledger.h"

static void print_read(int label) {
  int64_t cells[TRANTOR_ALLOC_CELLS * 5] = {};
  int64_t untracked = -1;
  assert(fcuda_alloc_ledger_read(cells, TRANTOR_ALLOC_CELLS, &untracked) == TRANTOR_ALLOC_CELLS);
  std::printf("read %d %lld", label, (long long)untracked);
  for (int64_t v : cells) std::printf(" %lld", (long long)v);
  std::printf("\n");
}

int main() {
  int w = trantor_alloc_site_intern("weights-site");
  assert(w > 0 && trantor_alloc_site_intern("weights-site") == w);
  int kv = trantor_alloc_site_intern("kv-site");
  assert(kv > 0 && kv != w);

  void *a = std::malloc(1000), *b = std::malloc(500), *c = std::malloc(300);
  void *d = std::malloc(64), *e = std::malloc(32), *f = std::malloc(200);
  trantor_alloc_track(a, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, w, 1000);
  trantor_alloc_track(b, TRANTOR_ALLOC_KV_CACHE, TRANTOR_ALLOC_DEVICE_LOCAL, kv, 500);
  trantor_alloc_track(c, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_MANAGED, w, 300);
  trantor_alloc_track(d, -1, TRANTOR_ALLOC_DEVICE_LOCAL, -7, 64); // untagged -> other / overflow site
  trantor_alloc_track(e, 99, TRANTOR_ALLOC_DEVICE_LOCAL, 9999, 32);
  print_read(1);

  trantor_alloc_retag(b, TRANTOR_ALLOC_IDLE_POOL, TRANTOR_ALLOC_SITE("device-pool")); // pool return
  assert(trantor_alloc_untrack(a));
  int stray = 0;
  assert(!trantor_alloc_untrack(&stray));
  print_read(2);

  trantor_alloc_track(f, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, w, 200);
  trantor_alloc_track(f, TRANTOR_ALLOC_WEIGHTS, TRANTOR_ALLOC_DEVICE_LOCAL, w, 200); // re-track never double-counts
  print_read(3);

  // Concurrent alloc/free pairs conserve the sums.
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([t]() {
      int site = trantor_alloc_site_intern(t % 2 ? "thread-odd" : "thread-even");
      for (int i = 0; i < 2000; ++i) {
        void *p = std::malloc(16);
        trantor_alloc_track(p, TRANTOR_ALLOC_ACTIVATIONS_SCRATCH, TRANTOR_ALLOC_DEVICE_LOCAL, site, 16);
        bool ok = trantor_alloc_untrack(p);
        assert(ok);
        (void)ok;
        std::free(p);
      }
    });
  }
  for (auto &t : workers) t.join();
  print_read(4);

  trantor_alloc_untrack(b);
  trantor_alloc_untrack(c);
  trantor_alloc_untrack(d);
  trantor_alloc_untrack(e);
  trantor_alloc_untrack(f);
  print_read(5);
  for (void *p : {a, b, c, d, e, f}) std::free(p);
  return 0;
}
