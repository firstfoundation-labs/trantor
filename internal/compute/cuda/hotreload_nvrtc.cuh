#ifndef TRANTOR_CUDA_HOTRELOAD_NVRTC_CUH
#define TRANTOR_CUDA_HOTRELOAD_NVRTC_CUH

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

typedef int trantor_nvrtcResult;
typedef void *trantor_nvrtcProgram;

typedef trantor_nvrtcResult (*fn_nvrtcCreateProgram)(trantor_nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef trantor_nvrtcResult (*fn_nvrtcDestroyProgram)(trantor_nvrtcProgram *);
typedef trantor_nvrtcResult (*fn_nvrtcCompileProgram)(trantor_nvrtcProgram, int, const char *const *);
typedef trantor_nvrtcResult (*fn_nvrtcGetPTXSize)(trantor_nvrtcProgram, size_t *);
typedef trantor_nvrtcResult (*fn_nvrtcGetPTX)(trantor_nvrtcProgram, char *);
typedef trantor_nvrtcResult (*fn_nvrtcGetProgramLogSize)(trantor_nvrtcProgram, size_t *);
typedef trantor_nvrtcResult (*fn_nvrtcGetProgramLog)(trantor_nvrtcProgram, char *);
typedef const char *(*fn_nvrtcGetErrorString)(trantor_nvrtcResult);

static void *g_nvrtc_handle = nullptr;
static fn_nvrtcCreateProgram p_nvrtcCreateProgram = nullptr;
static fn_nvrtcDestroyProgram p_nvrtcDestroyProgram = nullptr;
static fn_nvrtcCompileProgram p_nvrtcCompileProgram = nullptr;
static fn_nvrtcGetPTXSize p_nvrtcGetPTXSize = nullptr;
static fn_nvrtcGetPTX p_nvrtcGetPTX = nullptr;
static fn_nvrtcGetProgramLogSize p_nvrtcGetProgramLogSize = nullptr;
static fn_nvrtcGetProgramLog p_nvrtcGetProgramLog = nullptr;
static fn_nvrtcGetErrorString p_nvrtcGetErrorString = nullptr;
static int g_nvrtc_init_done = 0;
static int g_nvrtc_available = 0;

extern "C" int fcuda_nvrtc_init(void) {
#if !defined(__linux__)
  return 0;
#else
  if (g_nvrtc_init_done) return g_nvrtc_available;
  g_nvrtc_init_done = 1;
  const char *candidates[] = {
      "libnvrtc.so",
      "libnvrtc.so.13",
      "libnvrtc.so.12",
      "/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so",
      "/usr/local/cuda/lib64/libnvrtc.so",
      nullptr,
  };
  for (int i = 0; candidates[i] != nullptr; i++) {
    g_nvrtc_handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
    if (g_nvrtc_handle) break;
  }
  if (!g_nvrtc_handle) return 0;
  p_nvrtcCreateProgram = (fn_nvrtcCreateProgram)dlsym(g_nvrtc_handle, "nvrtcCreateProgram");
  p_nvrtcDestroyProgram = (fn_nvrtcDestroyProgram)dlsym(g_nvrtc_handle, "nvrtcDestroyProgram");
  p_nvrtcCompileProgram = (fn_nvrtcCompileProgram)dlsym(g_nvrtc_handle, "nvrtcCompileProgram");
  p_nvrtcGetPTXSize = (fn_nvrtcGetPTXSize)dlsym(g_nvrtc_handle, "nvrtcGetPTXSize");
  p_nvrtcGetPTX = (fn_nvrtcGetPTX)dlsym(g_nvrtc_handle, "nvrtcGetPTX");
  p_nvrtcGetProgramLogSize = (fn_nvrtcGetProgramLogSize)dlsym(g_nvrtc_handle, "nvrtcGetProgramLogSize");
  p_nvrtcGetProgramLog = (fn_nvrtcGetProgramLog)dlsym(g_nvrtc_handle, "nvrtcGetProgramLog");
  p_nvrtcGetErrorString = (fn_nvrtcGetErrorString)dlsym(g_nvrtc_handle, "nvrtcGetErrorString");
  if (!p_nvrtcCreateProgram || !p_nvrtcDestroyProgram || !p_nvrtcCompileProgram ||
      !p_nvrtcGetPTXSize || !p_nvrtcGetPTX) {
    return 0;
  }
  g_nvrtc_available = 1;
  return 1;
#endif
}

extern "C" int fcuda_nvrtc_compile(
    const char *src,
    const char *arch_opt,
    char **out_ptx,
    size_t *out_ptx_len,
    char **out_log) {
  *out_ptx = nullptr;
  *out_ptx_len = 0;
  *out_log = nullptr;
  if (!fcuda_nvrtc_init()) return -1;

  trantor_nvrtcProgram prog = nullptr;
  trantor_nvrtcResult rc = p_nvrtcCreateProgram(&prog, src, "kernel.cu", 0, nullptr, nullptr);
  if (rc != 0) {
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    return rc;
  }

  const char *opts[16];
  int nopts = 0;
  opts[nopts++] = "-std=c++17";
  if (arch_opt && arch_opt[0] != '\0') {
    opts[nopts++] = arch_opt;
  }
#if defined(__linux__)
  char env_inc_buf[2][512];
  const char *probe_dirs[8];
  int nprobe = 0;
  probe_dirs[nprobe++] = "/opt/cuda/include";
  probe_dirs[nprobe++] = "/opt/cuda/targets/x86_64-linux/include";
  probe_dirs[nprobe++] = "/usr/local/cuda/include";
  probe_dirs[nprobe++] = "/usr/local/cuda/targets/x86_64-linux/include";
  const char *cuda_home = getenv("CUDA_HOME");
  if (cuda_home && cuda_home[0] != '\0') {
    snprintf(env_inc_buf[0], sizeof(env_inc_buf[0]), "%s/include", cuda_home);
    probe_dirs[nprobe++] = env_inc_buf[0];
  }
  const char *cuda_path = getenv("CUDA_PATH");
  if (cuda_path && cuda_path[0] != '\0') {
    snprintf(env_inc_buf[1], sizeof(env_inc_buf[1]), "%s/include", cuda_path);
    probe_dirs[nprobe++] = env_inc_buf[1];
  }
  char inc_opts[8][520];
  const char *added_dirs[8];
  int ninc = 0;
  for (int i = 0; i < nprobe && ninc < 8 && nopts < 16; i++) {
    const char *dir = probe_dirs[i];
    if (!dir || dir[0] == '\0') continue;
    int dup = 0;
    for (int j = 0; j < ninc; j++) {
      if (strcmp(added_dirs[j], dir) == 0) {
        dup = 1;
        break;
      }
    }
    if (dup) continue;
    if (access(dir, R_OK) == 0) {
      snprintf(inc_opts[ninc], sizeof(inc_opts[ninc]), "-I%s", dir);
      added_dirs[ninc] = dir;
      opts[nopts++] = inc_opts[ninc];
      ninc++;
    }
  }
#endif

  rc = p_nvrtcCompileProgram(prog, nopts, nopts > 0 ? opts : nullptr);
  if (rc != 0) {
    size_t log_sz = 0;
    if (p_nvrtcGetProgramLogSize && p_nvrtcGetProgramLog &&
        p_nvrtcGetProgramLogSize(prog, &log_sz) == 0 && log_sz > 1) {
      char *buf = (char *)malloc(log_sz);
      if (buf) {
        p_nvrtcGetProgramLog(prog, buf);
        *out_log = buf;
      }
    } else if (p_nvrtcGetErrorString) {
      *out_log = strdup(p_nvrtcGetErrorString(rc));
    }
    p_nvrtcDestroyProgram(&prog);
    return rc;
  }

  size_t ptx_sz = 0;
  rc = p_nvrtcGetPTXSize(prog, &ptx_sz);
  if (rc != 0 || ptx_sz == 0) {
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    p_nvrtcDestroyProgram(&prog);
    return rc != 0 ? rc : -2;
  }
  char *ptx = (char *)malloc(ptx_sz);
  if (!ptx) {
    p_nvrtcDestroyProgram(&prog);
    return -3;
  }
  rc = p_nvrtcGetPTX(prog, ptx);
  p_nvrtcDestroyProgram(&prog);
  if (rc != 0) {
    free(ptx);
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    return rc;
  }
  while (ptx_sz > 0 && ptx[ptx_sz - 1] == '\0') ptx_sz--;
  *out_ptx = ptx;
  *out_ptx_len = ptx_sz;
  return 0;
}

extern "C" void fcuda_nvrtc_free(void *p) {
  free(p);
}

#endif
