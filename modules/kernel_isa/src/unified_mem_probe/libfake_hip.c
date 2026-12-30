/*
 * Unified Call-Stack Virtual HIP / HSA / RSMI / KFD-Sysfs Runtime Interceptor
 *
 * Runs inside the target ROCm container (CPU-only, zero GPU) so the REAL
 * Python -> C++ .so -> HIP -> .co kernel launch call stack executes in ONE
 * unified virtual address space.
 *
 * Captures in a single pass:
 *   1. Python-layer semantic scopes (pushed via fake_hip_push_scope /
 *      fake_hip_register_named_region) linked directly to every C++ allocation.
 *   2. Exact HIP allocation API & hardware PTE mtype flags:
 *        hipExtMallocWithFlags(0x3=Uncached -> "uc", 0x1=Finegrained -> "cc", 0 -> "rw"),
 *        hipMalloc -> "rw", hipHostMalloc -> "host/uc",
 *        hipIpcGetMemHandle / hipIpcOpenMemHandle -> "xgmi" + rw->nc / cc->uc + peer alias tracking,
 *        hipMemCreate / hipMemMap / hipMemSetAccess (VMM).
 *   3. Device module globals (hipModuleGetGlobal + hipMemcpy content scan) so
 *      .co s_getpc_b64 global loads (e.g. MoRI shmem::globalGpuStates) carry T1 provenance.
 *   4. Kernel launches (hipLaunchKernel, hipExtLaunchKernel, hipModuleLaunchKernel,
 *      hipExtModuleLaunchKernel) with 1-level & 2-level pointer-table dereference
 *      (SymmMemObj* -> peerPtrs[0..W-1], RankData*, dbuffer_list) and self-vs-peer split.
 *   5. Virtual 8x MI300X KFD sysfs path redirect (HSIM_FAKE_KFD_SYSFS) inside the
 *      container so sysfs-reading libraries such as librccl.so can initialize cleanly.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

/* -------------------------------------------------------------------------
 * Configuration & Data Structures
 * ------------------------------------------------------------------------- */

#define MAX_REGIONS 32768
#define MAX_TENSOR_TAGS 8192
#define MAX_FUNCS 262144
#define MAX_MOD_FUNCS 4096
#define MAX_SCHEMAS 65536
#define MAX_SCHEMA_ARGS 64
#define MAX_VMM_HANDLES 4096
#define MAX_CALL_STACK 64
#define MAX_SCOPE_DEPTH 16
#define IPC_MAGIC 0x4853494D49504332ULL /* "HSIMIPC2" */

typedef struct {
    uintptr_t base;
    size_t size;
    char role[64];       /* local_act | local_weight | moe_weight | kv_cache | meta_scale | symm_data | flag_sync | host_io */
    char name[128];
    char domain[16];     /* local | xgmi | rdma | host */
    char mtype[16];      /* rw | cc | nc | uc */
    int active;
} TensorTagRec;

typedef struct {
    int id;
    int gpu;
    uintptr_t base;
    size_t size;
    size_t mapped_size;
    char component[64];
    char scope_path[192];
    char name[128];
    char role[64];
    char domain[16];     /* "local" | "xgmi" | "host" */
    char mtype[16];      /* "rw" | "nc" | "cc" | "uc" */
    char api[48];
    unsigned int hip_flags;
    int ipc_shared;
    int peer_of_id;      /* >0 if opened via hipIpcOpenMemHandle (remote peer alias) */
    int is_module_global;
    int is_virtual_only; /* 1 for giant model weight/KV reservations (no mmap needed) */
    int freed;
    int is_vmm;
    char caller_so[160];
    char caller_sym[256];
    char bt_summary[384];
} RegionRec;

typedef struct {
    const void* handle;
    char name[512];
    char source_module[256];
} FuncRec;

typedef struct {
    int offset;
    int size;
    char value_kind[32];
} ArgSpec;

typedef struct {
    char name[512];
    int num_args;
    int kernarg_size;
    ArgSpec args[MAX_SCHEMA_ARGS];
} KernelSchema;

typedef struct {
    uint64_t magic;
    int region_id;
    int gpu;
    uint64_t base;
    uint64_t size;
    char mtype[16];
    char component[16];
} FakeIpcPayload;

typedef struct {
    int id;
    int gpu;
    size_t size;
    unsigned int flags;
    uintptr_t mapped_va;
    int shared_fd;
    char component[64];
} VmmHandleRec;

typedef struct {
    dim3 grid;
    dim3 block;
    size_t sharedMem;
    hipStream_t stream;
} CallConfig;

static pthread_mutex_t g_mu = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static RegionRec g_regions[MAX_REGIONS];
static int g_num_regions = 0;

static TensorTagRec g_tensor_tags[MAX_TENSOR_TAGS];
static int g_num_tensor_tags = 0;

static uint64_t g_next_stream_id = 1;
static uint64_t g_next_event_id = 1;
static uint64_t g_launch_seq = 0;

static FuncRec* g_funcs = NULL;
static int g_num_funcs = 0;

static FuncRec g_mod_funcs[MAX_MOD_FUNCS];
static int g_num_mod_funcs = 0;

static KernelSchema* g_schemas = NULL;
static int g_num_schemas = 0;
static int g_schemas_loaded = 0;

static void ensure_tables_locked(void) {
    if (!g_funcs) g_funcs = (FuncRec*)calloc(MAX_FUNCS, sizeof(FuncRec));
    if (!g_schemas) g_schemas = (KernelSchema*)calloc(MAX_SCHEMAS, sizeof(KernelSchema));
}

static VmmHandleRec g_vmm[MAX_VMM_HANDLES];
static int g_num_vmm = 0;

static FILE* g_log_fp = NULL;
static int g_log_inited = 0;
static int g_world_size = 8;
static char g_component[64] = "init";
static char g_scope_stack[MAX_SCOPE_DEPTH][64];
static int g_scope_depth = 0;
static uintptr_t g_virtual_va_cursor = 0x200000000000ULL; /* 32 TiB mark for symbolic weight/KV reservations */

static __thread int t_device = 0;
static __thread hipError_t t_last_err = hipSuccess;
static __thread CallConfig t_call_stack[MAX_CALL_STACK];
static __thread int t_call_sp = 0;

/* Virtual KFD sysfs redirection lives in unversioned libfake_kfd.so so glibc
 * versioned symbols (opendir/open/fopen) intercept cleanly in librccl.so. */

/* -------------------------------------------------------------------------
 * Helpers: JSON Escaping, Logging, Scope Path, Backtrace, Schema Loader
 * ------------------------------------------------------------------------- */

static void json_escape_fputs(FILE* fp, const char* s) {
    fputc('"', fp);
    if (s) {
        for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
            if (*p == '"') fputs("\\\"", fp);
            else if (*p == '\\') fputs("\\\\", fp);
            else if (*p == '\n') fputs("\\n", fp);
            else if (*p == '\r') fputs("\\r", fp);
            else if (*p == '\t') fputs("\\t", fp);
            else if (*p < 0x20) fprintf(fp, "\\u%04x", *p);
            else fputc(*p, fp);
        }
    }
    fputc('"', fp);
}

static void format_scope_path_locked(char* out, size_t out_sz) {
    if (g_scope_depth <= 0) {
        snprintf(out, out_sz, "%s", g_component);
        return;
    }
    size_t pos = 0;
    out[0] = '\0';
    for (int i = 0; i < g_scope_depth && pos + 2 < out_sz; ++i) {
        int w = snprintf(out + pos, out_sz - pos, "%s%s", i ? "/" : "", g_scope_stack[i]);
        if (w > 0) {
            pos += (size_t)w;
            if (pos >= out_sz) pos = out_sz - 1;
        }
    }
}

static void init_logging_locked(void) {
    if (g_log_inited) return;
    g_log_inited = 1;
    const char* ws = getenv("HSIM_FAKE_HIP_WORLD_SIZE");
    if (ws && atoi(ws) > 0 && atoi(ws) <= 64) {
        g_world_size = atoi(ws);
    }
    const char* log_path = getenv("HSIM_FAKE_HIP_LOG");
    if (log_path && log_path[0]) {
        static FILE* (*real_fopen)(const char*, const char*) = NULL;
        if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
        g_log_fp = real_fopen ? real_fopen(log_path, "a") : NULL;
    }
}

static void load_schemas_locked(void) {
    ensure_tables_locked();
    if (g_schemas_loaded || !g_schemas) return;
    g_schemas_loaded = 1;
    const char* path = getenv("HSIM_KERNEL_ARG_SCHEMA");
    if (!path || !path[0]) return;
    static FILE* (*real_fopen)(const char*, const char*) = NULL;
    if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
    FILE* fp = real_fopen ? real_fopen(path, "r") : NULL;
    if (!fp) return;
    char line[4096];
    while (fgets(line, sizeof(line), fp) && g_num_schemas < MAX_SCHEMAS) {
        char* nl = strchr(line, '\n');
        if (nl) *nl = '\0';
        if (line[0] == '\0' || line[0] == '#') continue;
        char* t1 = strchr(line, '\t');
        if (!t1) continue;
        *t1 = '\0';
        char* t2 = strchr(t1 + 1, '\t');
        if (!t2) continue;
        *t2 = '\0';

        KernelSchema* sc = &g_schemas[g_num_schemas++];
        memset(sc, 0, sizeof(*sc));
        snprintf(sc->name, sizeof(sc->name), "%.511s", line);
        sc->kernarg_size = atoi(t1 + 1);
        char* cur = t2 + 1;
        while (cur && *cur && sc->num_args < MAX_SCHEMA_ARGS) {
            char* comma = strchr(cur, ',');
            if (comma) *comma = '\0';
            int off = 0, sz = 0;
            char kind[32] = "by_value";
            if (sscanf(cur, "%d:%d:%31[^,]", &off, &sz, kind) >= 2) {
                ArgSpec* a = &sc->args[sc->num_args++];
                a->offset = off;
                a->size = sz;
                snprintf(a->value_kind, sizeof(a->value_kind), "%.31s", kind);
            }
            cur = comma ? (comma + 1) : NULL;
        }
    }
    fclose(fp);
}

static const KernelSchema* find_schema_locked(const char* name) {
    load_schemas_locked();
    if (!name || !name[0]) return NULL;
    for (int i = 0; i < g_num_schemas; ++i) {
        if (strcmp(g_schemas[i].name, name) == 0) return &g_schemas[i];
    }
    size_t nlen = strlen(name);
    for (int i = 0; i < g_num_schemas; ++i) {
        if (strncmp(g_schemas[i].name, name, nlen) == 0) return &g_schemas[i];
    }
    /* Match FlyDSL/MLIR suffixed kernel names (e.g. ep_dispatch_intranode_1 -> ep_dispatch_intranode_0) */
    const char* last_us = strrchr(name, '_');
    if (last_us && last_us[1] >= '0' && last_us[1] <= '9') {
        size_t pfx = (size_t)(last_us - name) + 1;
        for (int i = 0; i < g_num_schemas; ++i) {
            if (strncmp(g_schemas[i].name, name, pfx) == 0) return &g_schemas[i];
        }
    }
    return NULL;
}

static void capture_caller(char* so_out, size_t so_sz, char* sym_out, size_t sym_sz,
                           char* bt_out, size_t bt_sz) {
    so_out[0] = '\0';
    sym_out[0] = '\0';
    bt_out[0] = '\0';
    void* frames[20];
    int n = backtrace(frames, 20);
    size_t bt_pos = 0;
    int picked = 0;
    for (int i = 1; i < n; ++i) {
        Dl_info info;
        if (!dladdr(frames[i], &info)) continue;
        const char* fname = info.dli_fname ? info.dli_fname : "";
        const char* base = strrchr(fname, '/');
        base = base ? (base + 1) : fname;
        const char* sname = info.dli_sname ? info.dli_sname : "<anon>";
        if (strstr(base, "libfake_hip.so") != NULL) continue;
        if (!picked) {
            snprintf(so_out, so_sz, "%.159s", base);
            snprintf(sym_out, sym_sz, "%.255s", sname);
            picked = 1;
        }
        if (bt_pos + 8 < bt_sz && i < 8) {
            int w = snprintf(bt_out + bt_pos, bt_sz - bt_pos, "%s%s:%s",
                             bt_pos ? " <- " : "", base, sname);
            if (w > 0) {
                bt_pos += (size_t)w;
                if (bt_pos >= bt_sz) bt_pos = bt_sz - 1;
            }
        }
    }
}

static RegionRec* find_region_locked(uintptr_t addr) {
    if (addr == 0) return NULL;
    for (int i = g_num_regions - 1; i >= 0; --i) {
        RegionRec* r = &g_regions[i];
        if (r->freed) continue;
        size_t span = r->size > 0 ? r->size : 1;
        if (addr >= r->base && addr < r->base + span) {
            return r;
        }
    }
    return NULL;
}

static const TensorTagRec* find_tensor_tag_locked(uintptr_t addr) {
    if (addr == 0) return NULL;
    for (int i = g_num_tensor_tags - 1; i >= 0; --i) {
        const TensorTagRec* t = &g_tensor_tags[i];
        if (!t->active) continue;
        size_t span = t->size > 0 ? t->size : 1;
        if (addr >= t->base && addr < t->base + span) {
            return t;
        }
    }
    return NULL;
}

static uint64_t stream_ptr_to_id(hipStream_t s) {
    uintptr_t v = (uintptr_t)s;
    if (v == 0 || v == 1 || v == 2) return 0; /* default/null stream */
    if (v >= 0x55000000ULL && v < 0x56000000ULL) return (uint64_t)(v - 0x55000000ULL);
    return (uint64_t)(v & 0xFFFFULL);
}

static uint64_t event_ptr_to_id(hipEvent_t e) {
    uintptr_t v = (uintptr_t)e;
    if (v >= 0xEE000000ULL && v < 0xEF000000ULL) return (uint64_t)(v - 0xEE000000ULL);
    return (uint64_t)(v & 0xFFFFULL);
}

static void log_region_event_locked(const char* ev_type, const RegionRec* r) {
    init_logging_locked();
    if (!g_log_fp) return;
    fprintf(g_log_fp, "{\"event\":");
    json_escape_fputs(g_log_fp, ev_type);
    fprintf(g_log_fp, ",\"id\":%d,\"component\":", r->id);
    json_escape_fputs(g_log_fp, r->component);
    fprintf(g_log_fp, ",\"scope_path\":");
    json_escape_fputs(g_log_fp, r->scope_path);
    fprintf(g_log_fp, ",\"name\":");
    json_escape_fputs(g_log_fp, r->name);
    fprintf(g_log_fp, ",\"role\":");
    json_escape_fputs(g_log_fp, r->role);
    fprintf(g_log_fp, ",\"gpu\":%d,\"base\":%llu,\"base_hex\":\"0x%llx\",\"end\":%llu,\"end_hex\":\"0x%llx\","
                      "\"size_bytes\":%zu,\"mapped_bytes\":%zu,\"domain\":",
            r->gpu,
            (unsigned long long)r->base, (unsigned long long)r->base,
            (unsigned long long)(r->base + r->size), (unsigned long long)(r->base + r->size),
            r->size, r->mapped_size);
    json_escape_fputs(g_log_fp, r->domain);
    fprintf(g_log_fp, ",\"mtype\":");
    json_escape_fputs(g_log_fp, r->mtype);
    fprintf(g_log_fp, ",\"api\":");
    json_escape_fputs(g_log_fp, r->api);
    fprintf(g_log_fp, ",\"hip_flags\":%u,\"hip_flags_hex\":\"0x%x\",\"ipc_shared\":%s,\"peer_of_id\":%d,"
                      "\"is_vmm\":%s,\"is_module_global\":%s,\"is_virtual_only\":%s,\"caller_so\":",
            r->hip_flags, r->hip_flags, r->ipc_shared ? "true" : "false",
            r->peer_of_id, r->is_vmm ? "true" : "false",
            r->is_module_global ? "true" : "false",
            r->is_virtual_only ? "true" : "false");
    json_escape_fputs(g_log_fp, r->caller_so);
    fprintf(g_log_fp, ",\"caller_sym\":");
    json_escape_fputs(g_log_fp, r->caller_sym);
    fprintf(g_log_fp, ",\"backtrace\":");
    json_escape_fputs(g_log_fp, r->bt_summary);
    fprintf(g_log_fp, "}\n");
    fflush(g_log_fp);
}

static void* alloc_backed_region_locked(size_t size, int gpu, const char* api,
                                        unsigned int hip_flags, const char* domain,
                                        const char* mtype, int ipc_shared, int peer_of_id,
                                        int is_vmm, int is_mod_global, const char* opt_name,
                                        const char* opt_role, RegionRec** out_rec) {
    size_t req = size > 0 ? size : 4096;
    size_t align = (req >= (2u * 1024u * 1024u)) ? (2u * 1024u * 1024u) : 4096u;
    size_t mapped = ((req + align - 1) / align) * align;

    void* ptr = mmap(NULL, mapped, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED) return NULL;

    RegionRec* r = NULL;
    if (g_num_regions < MAX_REGIONS) {
        r = &g_regions[g_num_regions++];
        memset(r, 0, sizeof(*r));
        r->id = g_num_regions;
        r->gpu = gpu;
        r->base = (uintptr_t)ptr;
        r->size = size;
        r->mapped_size = mapped;
        snprintf(r->component, sizeof(r->component), "%.63s", g_component);
        format_scope_path_locked(r->scope_path, sizeof(r->scope_path));
        if (opt_name && opt_name[0]) snprintf(r->name, sizeof(r->name), "%.127s", opt_name);
        if (opt_role && opt_role[0]) snprintf(r->role, sizeof(r->role), "%.63s", opt_role);
        snprintf(r->domain, sizeof(r->domain), "%.15s", domain);
        snprintf(r->mtype, sizeof(r->mtype), "%.15s", mtype);
        snprintf(r->api, sizeof(r->api), "%.47s", api);
        r->hip_flags = hip_flags;
        r->ipc_shared = ipc_shared;
        r->peer_of_id = peer_of_id;
        r->is_vmm = is_vmm;
        r->is_module_global = is_mod_global;
        capture_caller(r->caller_so, sizeof(r->caller_so),
                       r->caller_sym, sizeof(r->caller_sym),
                       r->bt_summary, sizeof(r->bt_summary));
        log_region_event_locked("alloc", r);
    }
    if (out_rec) *out_rec = r;
    return ptr;
}

static const char* mtype_from_ext_flags(unsigned int flags) {
    if ((flags & 0x3u) == 0x3u) return "uc";
    if ((flags & 0x1u) == 0x1u) return "cc";
    return "rw";
}

/* -------------------------------------------------------------------------
 * Public Control Helpers (called from Python & C++ in unified call stack)
 * ------------------------------------------------------------------------- */

void fake_hip_set_component(const char* name) {
    pthread_mutex_lock(&g_mu);
    snprintf(g_component, sizeof(g_component), "%.63s", (name && name[0]) ? name : "unknown");
    pthread_mutex_unlock(&g_mu);
}

void fake_hip_push_scope(const char* name) {
    pthread_mutex_lock(&g_mu);
    if (g_scope_depth < MAX_SCOPE_DEPTH) {
        snprintf(g_scope_stack[g_scope_depth], sizeof(g_scope_stack[0]), "%.63s",
                 (name && name[0]) ? name : "anon");
        g_scope_depth++;
        snprintf(g_component, sizeof(g_component), "%.63s", g_scope_stack[g_scope_depth - 1]);
    }
    pthread_mutex_unlock(&g_mu);
}

void fake_hip_pop_scope(void) {
    pthread_mutex_lock(&g_mu);
    if (g_scope_depth > 0) {
        g_scope_depth--;
        if (g_scope_depth > 0) {
            snprintf(g_component, sizeof(g_component), "%.63s", g_scope_stack[g_scope_depth - 1]);
        }
    }
    pthread_mutex_unlock(&g_mu);
}

/* Register high-level framework VA regions (weights, FP8 MLA KV pool, CUDA graph scratch)
 * into the SAME unified VA table without touching 150+ GB of host virtual memory. */
uint64_t fake_hip_register_named_region(const char* name, const char* role, int gpu,
                                        size_t size_bytes, const char* domain, const char* mtype) {
    pthread_mutex_lock(&g_mu);
    size_t align = 2u * 1024u * 1024u;
    size_t aligned = ((size_bytes + align - 1) / align) * align;
    if (aligned == 0) aligned = align;
    uintptr_t base = g_virtual_va_cursor;
    g_virtual_va_cursor += aligned;
    if (g_num_regions < MAX_REGIONS) {
        RegionRec* r = &g_regions[g_num_regions++];
        memset(r, 0, sizeof(*r));
        r->id = g_num_regions;
        r->gpu = gpu;
        r->base = base;
        r->size = size_bytes;
        r->mapped_size = aligned;
        snprintf(r->component, sizeof(r->component), "%.63s", g_component);
        format_scope_path_locked(r->scope_path, sizeof(r->scope_path));
        snprintf(r->name, sizeof(r->name), "%.127s", name ? name : "named_region");
        snprintf(r->role, sizeof(r->role), "%.63s", role ? role : "framework_tensor");
        snprintf(r->domain, sizeof(r->domain), "%.15s", domain ? domain : "local");
        snprintf(r->mtype, sizeof(r->mtype), "%.15s", mtype ? mtype : "rw");
        snprintf(r->api, sizeof(r->api), "python_framework_va_register");
        r->is_virtual_only = 1;
        snprintf(r->caller_so, sizeof(r->caller_so), "python_framework");
        snprintf(r->caller_sym, sizeof(r->caller_sym), "%.255s", name ? name : "named_region");
        log_region_event_locked("alloc", r);
    }
    pthread_mutex_unlock(&g_mu);
    return (uint64_t)base;
}

void fake_hip_tag_tensor_range(uint64_t ptr, size_t size, const char* role,
                               const char* name, const char* domain, const char* mtype) {
    if (ptr == 0) return;
    pthread_mutex_lock(&g_mu);
    /* Update existing active tag at identical base if present, else append */
    TensorTagRec* slot = NULL;
    for (int i = g_num_tensor_tags - 1; i >= 0; --i) {
        if (g_tensor_tags[i].active && g_tensor_tags[i].base == (uintptr_t)ptr) {
            slot = &g_tensor_tags[i];
            break;
        }
    }
    if (!slot && g_num_tensor_tags < MAX_TENSOR_TAGS) {
        slot = &g_tensor_tags[g_num_tensor_tags++];
    }
    if (slot) {
        memset(slot, 0, sizeof(*slot));
        slot->base = (uintptr_t)ptr;
        slot->size = size > 0 ? size : 64;
        snprintf(slot->role, sizeof(slot->role), "%.63s", (role && role[0]) ? role : "local_act");
        snprintf(slot->name, sizeof(slot->name), "%.127s", (name && name[0]) ? name : "tensor");
        snprintf(slot->domain, sizeof(slot->domain), "%.15s", (domain && domain[0]) ? domain : "local");
        snprintf(slot->mtype, sizeof(slot->mtype), "%.15s", (mtype && mtype[0]) ? mtype : "rw");
        slot->active = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

void fake_hip_clear_tensor_tags(void) {
    pthread_mutex_lock(&g_mu);
    g_num_tensor_tags = 0;
    pthread_mutex_unlock(&g_mu);
}

void fake_hip_flush_log(void) {
    pthread_mutex_lock(&g_mu);
    if (g_log_fp) fflush(g_log_fp);
    pthread_mutex_unlock(&g_mu);
}

int fake_hip_get_region_count(void) {
    pthread_mutex_lock(&g_mu);
    int n = g_num_regions;
    pthread_mutex_unlock(&g_mu);
    return n;
}

__attribute__((destructor))
static void fake_hip_fini(void) {
    pthread_mutex_lock(&g_mu);
    if (g_log_fp) {
        fflush(g_log_fp);
        fclose(g_log_fp);
        g_log_fp = NULL;
    }
    pthread_mutex_unlock(&g_mu);
}

/* -------------------------------------------------------------------------
 * Memory Allocation, Free, IPC, VMM APIs
 * ------------------------------------------------------------------------- */

hipError_t hipMalloc(void** ptr, size_t size) {
    if (!ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, t_device, "hipMalloc", 0, "local", "rw", 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipMallocAsync(void** ptr, size_t size, hipStream_t stream) {
    (void)stream;
    if (!ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, t_device, "hipMallocAsync", 0, "local", "rw", 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipMallocFromPoolAsync(void** ptr, size_t size, hipMemPool_t pool, hipStream_t stream) {
    (void)pool; (void)stream;
    if (!ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, t_device, "hipMallocFromPoolAsync", 0, "local", "rw", 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes, unsigned int flags) {
    if (!ptr) return hipErrorInvalidValue;
    const char* mtype = mtype_from_ext_flags(flags);
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(sizeBytes, t_device, "hipExtMallocWithFlags",
                                         flags, "local", mtype, 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipMallocManaged(void** dev_ptr, size_t size, unsigned int flags) {
    if (!dev_ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, t_device, "hipMallocManaged", flags, "local", "cc", 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *dev_ptr = p;
    return hipSuccess;
}

hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
    if (!ptr || !pitch) return hipErrorInvalidValue;
    size_t p_align = ((width + 255) / 256) * 256;
    *pitch = p_align;
    return hipMalloc(ptr, p_align * height);
}

hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
    if (!ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, -1, "hipHostMalloc", flags, "host", "uc", 0, 0, 0, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipHostFree(void* ptr) { return hipFree(ptr); }

hipError_t hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags) {
    pthread_mutex_lock(&g_mu);
    if (hostPtr && g_num_regions < MAX_REGIONS && !find_region_locked((uintptr_t)hostPtr)) {
        RegionRec* r = &g_regions[g_num_regions++];
        memset(r, 0, sizeof(*r));
        r->id = g_num_regions;
        r->gpu = -1;
        r->base = (uintptr_t)hostPtr;
        r->size = sizeBytes;
        r->mapped_size = sizeBytes;
        snprintf(r->component, sizeof(r->component), "%.63s", g_component);
        format_scope_path_locked(r->scope_path, sizeof(r->scope_path));
        snprintf(r->domain, sizeof(r->domain), "host");
        snprintf(r->mtype, sizeof(r->mtype), "uc");
        snprintf(r->api, sizeof(r->api), "hipHostRegister");
        r->hip_flags = flags;
        capture_caller(r->caller_so, sizeof(r->caller_so),
                       r->caller_sym, sizeof(r->caller_sym),
                       r->bt_summary, sizeof(r->bt_summary));
        log_region_event_locked("alloc", r);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipHostUnregister(void* hostPtr) { (void)hostPtr; return hipSuccess; }
hipError_t hipHostGetDevicePointer(void** devPtr, void* hstPtr, unsigned int flags) {
    (void)flags;
    if (!devPtr) return hipErrorInvalidValue;
    *devPtr = hstPtr;
    return hipSuccess;
}

hipError_t hipFree(void* ptr) {
    if (!ptr) return hipSuccess;
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    if (r && r->base == (uintptr_t)ptr && strcmp(r->api, "hipHostRegister") != 0 && !r->is_virtual_only) {
        r->freed = 1;
        log_region_event_locked("free", r);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipFreeAsync(void* ptr, hipStream_t stream) { (void)stream; return hipFree(ptr); }

/* --- IPC Handle Interception --- */

hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* devPtr) {
    if (!handle || !devPtr) return hipErrorInvalidValue;
    memset(handle, 0, sizeof(*handle));
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)devPtr);
    FakeIpcPayload pay;
    memset(&pay, 0, sizeof(pay));
    pay.magic = IPC_MAGIC;
    if (r) {
        r->ipc_shared = 1;
        if (strcmp(r->domain, "local") == 0) snprintf(r->domain, sizeof(r->domain), "xgmi");
        if (strcmp(r->mtype, "rw") == 0) snprintf(r->mtype, sizeof(r->mtype), "nc");
        else if (strcmp(r->mtype, "cc") == 0) snprintf(r->mtype, sizeof(r->mtype), "uc");
        pay.region_id = r->id;
        pay.gpu = r->gpu;
        pay.base = (uint64_t)r->base;
        pay.size = (uint64_t)r->size;
        snprintf(pay.mtype, sizeof(pay.mtype), "%.15s", r->mtype);
        snprintf(pay.component, sizeof(pay.component), "%.15s", r->component);
        log_region_event_locked("ipc_export", r);
    } else {
        pay.region_id = 0;
        pay.gpu = t_device;
        pay.base = (uint64_t)(uintptr_t)devPtr;
        pay.size = 4096;
        snprintf(pay.mtype, sizeof(pay.mtype), "nc");
    }
    memcpy(handle->reserved, &pay, sizeof(pay) < sizeof(handle->reserved) ? sizeof(pay) : sizeof(handle->reserved));
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle, unsigned int flags) {
    if (!devPtr) return hipErrorInvalidValue;
    FakeIpcPayload pay;
    memset(&pay, 0, sizeof(pay));
    memcpy(&pay, handle.reserved, sizeof(pay) < sizeof(handle.reserved) ? sizeof(pay) : sizeof(handle.reserved));
    pthread_mutex_lock(&g_mu);
    size_t sz = (pay.magic == IPC_MAGIC && pay.size > 0) ? (size_t)pay.size : 4096;
    const char* mt = (pay.magic == IPC_MAGIC && pay.mtype[0]) ? pay.mtype : "nc";
    int orig_id = (pay.magic == IPC_MAGIC) ? pay.region_id : 0;
    void* p = alloc_backed_region_locked(sz, t_device, "hipIpcOpenMemHandle",
                                         flags, "xgmi", mt, 1, orig_id > 0 ? orig_id : 1,
                                         0, 0, NULL, "peer_ipc_alias", NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *devPtr = p;
    return hipSuccess;
}

hipError_t hipIpcCloseMemHandle(void* devPtr) { return hipFree(devPtr); }

/* --- VMM (hipMem*) APIs --- */

hipError_t hipMemGetAllocationGranularity(size_t* granularity, const hipMemAllocationProp* prop,
                                          hipMemAllocationGranularity_flags option) {
    (void)prop; (void)option;
    if (!granularity) return hipErrorInvalidValue;
    *granularity = 2u * 1024u * 1024u;
    return hipSuccess;
}

hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t alignment, void* addr, unsigned long long flags) {
    (void)alignment; (void)addr;
    if (!ptr) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    void* p = alloc_backed_region_locked(size, t_device, "hipMemAddressReserve",
                                         (unsigned int)flags, "local", "rw", 0, 0, 1, 0, NULL, NULL, NULL);
    pthread_mutex_unlock(&g_mu);
    if (!p) return hipErrorOutOfMemory;
    *ptr = p;
    return hipSuccess;
}
hipError_t hipMemAddressFree(void* devPtr, size_t size) { (void)size; return hipFree(devPtr); }

hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t size,
                        const hipMemAllocationProp* prop, unsigned long long flags) {
    if (!handle) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    int idx = g_num_vmm < MAX_VMM_HANDLES ? g_num_vmm++ : (MAX_VMM_HANDLES - 1);
    VmmHandleRec* v = &g_vmm[idx];
    memset(v, 0, sizeof(*v));
    v->id = idx + 1;
    v->gpu = prop ? prop->location.id : t_device;
    v->size = size;
    v->flags = (unsigned int)flags;
    v->shared_fd = -1;
    snprintf(v->component, sizeof(v->component), "%.63s", g_component);
    *handle = (hipMemGenericAllocationHandle_t)(uintptr_t)(0x77000000ULL + (uint64_t)v->id);
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) { (void)handle; return hipSuccess; }

hipError_t hipMemMap(void* ptr, size_t size, size_t offset,
                     hipMemGenericAllocationHandle_t handle, unsigned long long flags) {
    (void)offset; (void)flags;
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    if (r) {
        if (size > r->size) r->size = size;
        snprintf(r->api, sizeof(r->api), "hipMemMap(VMM)");
        r->is_vmm = 1;
        int vid = (int)((uintptr_t)handle - 0x77000000ULL);
        if (vid >= 1 && vid <= g_num_vmm) g_vmm[vid - 1].mapped_va = (uintptr_t)ptr;
        log_region_event_locked("vmm_map", r);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipMemUnmap(void* ptr, size_t size) { (void)ptr; (void)size; return hipSuccess; }

hipError_t hipMemSetAccess(void* ptr, size_t size, const hipMemAccessDesc* desc, size_t count) {
    (void)size;
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    if (r && desc && count > 1) {
        r->ipc_shared = 1;
        snprintf(r->domain, sizeof(r->domain), "xgmi");
        if (strcmp(r->mtype, "rw") == 0) snprintf(r->mtype, sizeof(r->mtype), "nc");
        log_region_event_locked("vmm_set_access", r);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipMemExportToShareableHandle(void* shareableHandle, hipMemGenericAllocationHandle_t handle,
                                         hipMemAllocationHandleType handleType, unsigned long long flags) {
    (void)handleType; (void)flags;
    if (!shareableHandle) return hipErrorInvalidValue;
    static int (*real_open)(const char*, int, ...) = NULL;
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    int fd = real_open ? real_open("/dev/null", O_RDWR, 0) : -1;
    *(int*)shareableHandle = fd;
    pthread_mutex_lock(&g_mu);
    int vid = (int)((uintptr_t)handle - 0x77000000ULL);
    if (vid >= 1 && vid <= g_num_vmm) {
        g_vmm[vid - 1].shared_fd = fd;
        RegionRec* r = find_region_locked(g_vmm[vid - 1].mapped_va);
        if (r) {
            r->ipc_shared = 1;
            snprintf(r->domain, sizeof(r->domain), "xgmi");
            if (strcmp(r->mtype, "rw") == 0) snprintf(r->mtype, sizeof(r->mtype), "nc");
            log_region_event_locked("vmm_export", r);
        }
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle, void* osHandle,
                                           hipMemAllocationHandleType shHandleType) {
    (void)osHandle; (void)shHandleType;
    if (!handle) return hipErrorInvalidValue;
    *handle = (hipMemGenericAllocationHandle_t)(uintptr_t)0x77009999ULL;
    return hipSuccess;
}

hipError_t hipMemRetainAllocationHandle(hipMemGenericAllocationHandle_t* handle, void* addr) {
    (void)addr;
    if (!handle) return hipErrorInvalidValue;
    *handle = (hipMemGenericAllocationHandle_t)(uintptr_t)0x77000001ULL;
    return hipSuccess;
}

hipError_t hipMemGetHandleForAddressRange(void* handle, hipDeviceptr_t dptr, size_t size,
                                          hipMemRangeHandleType handleType, unsigned long long flags) {
    (void)dptr; (void)size; (void)handleType; (void)flags;
    static int (*real_open)(const char*, int, ...) = NULL;
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    if (handle) *(int*)handle = real_open ? real_open("/dev/null", O_RDWR, 0) : -1;
    return hipSuccess;
}

hipError_t hipMemPoolCreate(hipMemPool_t* mem_pool, const hipMemPoolProps* pool_props) {
    (void)pool_props; if (mem_pool) *mem_pool = (hipMemPool_t)(uintptr_t)0x88000001ULL; return hipSuccess;
}
hipError_t hipMemPoolDestroy(hipMemPool_t mem_pool) { (void)mem_pool; return hipSuccess; }
hipError_t hipMemPoolSetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr, void* value) {
    (void)mem_pool; (void)attr; (void)value; return hipSuccess;
}
hipError_t hipMemPoolGetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr, void* value) {
    (void)mem_pool; (void)attr; if (value) memset(value, 0, sizeof(uint64_t)); return hipSuccess;
}
hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* mem_pool, int device) {
    if (mem_pool) *mem_pool = (hipMemPool_t)(uintptr_t)(0x88000100ULL + (uint64_t)(device >= 0 ? device : 0));
    return hipSuccess;
}
hipError_t hipMemPoolSetAccess(hipMemPool_t mem_pool, const hipMemAccessDesc* desc_list, size_t count) {
    (void)mem_pool; (void)desc_list; (void)count; return hipSuccess;
}
hipError_t hipMemPoolTrimTo(hipMemPool_t mem_pool, size_t min_bytes_to_hold) {
    (void)mem_pool; (void)min_bytes_to_hold; return hipSuccess;
}

/* --- Memcpy (with Module Global Content Scanner!) / Memset / Pointer Queries --- */

static void inspect_module_global_write_locked(RegionRec* dst_r, const void* src, size_t sizeBytes) {
    init_logging_locked();
    if (!g_log_fp || !dst_r || !dst_r->is_module_global || !src || sizeBytes < 8) return;
    size_t scan_lim = sizeBytes > 4096 ? 4096 : sizeBytes;
    fprintf(g_log_fp, "{\"event\":\"module_global_write\",\"region_id\":%d,\"component\":", dst_r->id);
    json_escape_fputs(g_log_fp, dst_r->component);
    fprintf(g_log_fp, ",\"symbol\":");
    json_escape_fputs(g_log_fp, dst_r->name[0] ? dst_r->name : dst_r->caller_sym);
    fprintf(g_log_fp, ",\"size_bytes\":%zu,\"embedded_ptrs\":[", sizeBytes);
    int first = 1;
    const uint8_t* raw = (const uint8_t*)src;
    for (size_t off = 0; off + 8 <= scan_lim; off += 8) {
        uint64_t val = 0;
        memcpy(&val, raw + off, 8);
        RegionRec* sr = find_region_locked((uintptr_t)val);
        if (sr && sr->id != dst_r->id) {
            if (!first) fputc(',', g_log_fp);
            first = 0;
            fprintf(g_log_fp, "{\"byte_offset\":%zu,\"ptr_hex\":\"0x%llx\",\"region_id\":%d,\"domain\":",
                    off, (unsigned long long)val, sr->id);
            json_escape_fputs(g_log_fp, sr->domain);
            fprintf(g_log_fp, ",\"mtype\":");
            json_escape_fputs(g_log_fp, sr->mtype);
            fprintf(g_log_fp, ",\"ipc_shared\":%s,\"size_bytes\":%zu}",
                    sr->ipc_shared ? "true" : "false", sr->size);
        }
    }
    fprintf(g_log_fp, "]}\n");
    fflush(g_log_fp);
}

hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind) {
    (void)kind;
    if (dst && src && sizeBytes > 0) {
        pthread_mutex_lock(&g_mu);
        RegionRec* dst_r = find_region_locked((uintptr_t)dst);
        RegionRec* src_r = find_region_locked((uintptr_t)src);
        int skip_copy = (dst_r && dst_r->is_virtual_only) || (src_r && src_r->is_virtual_only);
        pthread_mutex_unlock(&g_mu);
        if (!skip_copy) {
            memcpy(dst, src, sizeBytes);
        }
        pthread_mutex_lock(&g_mu);
        dst_r = find_region_locked((uintptr_t)dst);
        if (dst_r && dst_r->is_module_global && !skip_copy) {
            inspect_module_global_write_locked(dst_r, src, sizeBytes);
        }
        pthread_mutex_unlock(&g_mu);
    }
    return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream) {
    (void)stream;
    return hipMemcpy(dst, src, sizeBytes, kind);
}
hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream) {
    (void)stream;
    return hipMemcpy(dst, src, sizeBytes, kind);
}
hipError_t hipMemcpyPeer(void* dst, int dDev, const void* src, int sDev, size_t sizeBytes) {
    (void)dDev; (void)sDev;
    return hipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpyPeerAsync(void* dst, int dDev, const void* src, int sDev, size_t sizeBytes, hipStream_t s) {
    (void)dDev; (void)sDev; (void)s;
    return hipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                       size_t width, size_t height, hipMemcpyKind kind) {
    (void)kind;
    if (dst && src) {
        for (size_t r = 0; r < height; ++r) memcpy((char*)dst + r * dpitch, (const char*)src + r * spitch, width);
    }
    return hipSuccess;
}
hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                            size_t width, size_t height, hipMemcpyKind kind, hipStream_t s) {
    (void)s;
    return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

hipError_t hipMemset(void* dst, int value, size_t sizeBytes) {
    if (dst && sizeBytes > 0) {
        pthread_mutex_lock(&g_mu);
        RegionRec* r = find_region_locked((uintptr_t)dst);
        int is_virt = (r && r->is_virtual_only);
        pthread_mutex_unlock(&g_mu);
        if (is_virt) return hipSuccess;
        if (value == 0 && sizeBytes > (16u * 1024u * 1024u)) memset(dst, 0, 65536);
        else memset(dst, value, sizeBytes);
    }
    return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t sizeBytes, hipStream_t stream) {
    (void)stream;
    return hipMemset(dst, value, sizeBytes);
}
hipError_t hipMemsetD32Async(hipDeviceptr_t dest, int value, size_t count, hipStream_t stream) {
    (void)stream;
    if (dest && count > 0) {
        size_t lim = count > (4u * 1024u * 1024u) ? (value == 0 ? 16384u : count) : count;
        int* p = (int*)dest;
        for (size_t i = 0; i < lim; ++i) p[i] = value;
    }
    return hipSuccess;
}
hipError_t hipMemsetD16Async(hipDeviceptr_t dest, unsigned short value, size_t count, hipStream_t stream) {
    (void)stream;
    if (dest && count > 0) {
        size_t lim = count > (8u * 1024u * 1024u) ? (value == 0 ? 32768u : count) : count;
        unsigned short* p = (unsigned short*)dest;
        for (size_t i = 0; i < lim; ++i) p[i] = value;
    }
    return hipSuccess;
}

hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attributes, const void* ptr) {
    if (!attributes) return hipErrorInvalidValue;
    memset(attributes, 0, sizeof(*attributes));
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    if (r) {
        attributes->type = (r->gpu < 0) ? hipMemoryTypeHost : hipMemoryTypeDevice;
        attributes->device = (r->gpu < 0) ? 0 : r->gpu;
        attributes->devicePointer = (void*)ptr;
        attributes->hostPointer = (r->gpu < 0) ? (void*)ptr : NULL;
    } else {
        attributes->type = hipMemoryTypeHost;
        attributes->device = t_device;
        attributes->devicePointer = (void*)ptr;
        attributes->hostPointer = (void*)ptr;
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
    if (!data) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    switch (attribute) {
        case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE:
            *(unsigned int*)data = (r && r->gpu >= 0) ? hipMemoryTypeDevice : hipMemoryTypeHost; break;
        case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
            *(int*)data = (r && r->gpu >= 0) ? r->gpu : t_device; break;
        case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR:
            *(void**)data = r ? (void*)r->base : (void*)ptr; break;
        case HIP_POINTER_ATTRIBUTE_RANGE_SIZE:
            *(size_t*)data = r ? r->size : 0; break;
        case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER:
            *(void**)data = (void*)ptr; break;
        default:
            *(uint64_t*)data = 0; break;
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)dptr);
    if (r) {
        if (pbase) *pbase = (hipDeviceptr_t)r->base;
        if (psize) *psize = r->size;
    } else {
        if (pbase) *pbase = dptr;
        if (psize) *psize = 4096;
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    if (total_bytes) *total_bytes = 192ULL * 1024ULL * 1024ULL * 1024ULL;
    if (free_bytes) *free_bytes = 180ULL * 1024ULL * 1024ULL * 1024ULL;
    return hipSuccess;
}

/* -------------------------------------------------------------------------
 * Device / Context / Stream / Event Stubs (8x MI300X gfx942)
 * ------------------------------------------------------------------------- */

hipError_t hipInit(unsigned int flags) { (void)flags; return hipSuccess; }
hipError_t hipGetDeviceCount(int* count) {
    if (!count) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    init_logging_locked();
    *count = g_world_size;
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipGetDevice(int* deviceId) {
    if (!deviceId) return hipErrorInvalidValue;
    *deviceId = t_device;
    return hipSuccess;
}
hipError_t hipSetDevice(int deviceId) {
    if (deviceId < 0 || deviceId >= 64) return hipErrorInvalidDevice;
    t_device = deviceId;
    return hipSuccess;
}
hipError_t hipDeviceGet(hipDevice_t* device, int ordinal) { if (device) *device = ordinal; return hipSuccess; }
hipError_t hipCtxGetCurrent(hipCtx_t* ctx) {
    if (ctx) *ctx = (hipCtx_t)(uintptr_t)(0xCC000001ULL + (uint64_t)t_device);
    return hipSuccess;
}
hipError_t hipCtxSetCurrent(hipCtx_t ctx) { (void)ctx; return hipSuccess; }
hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev, unsigned int* flags, int* active) {
    (void)dev;
    if (flags) *flags = 0;
    if (active) *active = 1;
    return hipSuccess;
}
hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev) {
    if (pctx) *pctx = (hipCtx_t)(uintptr_t)(0xCC000001ULL + (uint64_t)(dev >= 0 ? dev : 0));
    return hipSuccess;
}
hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev) { (void)dev; return hipSuccess; }
hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev) { (void)dev; return hipSuccess; }
hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev, unsigned int flags) { (void)dev; (void)flags; return hipSuccess; }
hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t dev) {
    (void)dev; if (bytes) *bytes = 192ULL * 1024ULL * 1024ULL * 1024ULL; return hipSuccess;
}
hipError_t hipMemPtrGetInfo(void* ptr, size_t* size) {
    pthread_mutex_lock(&g_mu);
    RegionRec* r = find_region_locked((uintptr_t)ptr);
    if (size) *size = r ? r->size : 0;
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, int d1, int d2) {
    (void)d1; (void)d2; if (canAccessPeer) *canAccessPeer = 1; return hipSuccess;
}
hipError_t hipDeviceEnablePeerAccess(int peer, unsigned int flags) { (void)peer; (void)flags; return hipSuccess; }
hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, int device) {
    if (!pciBusId || len <= 0) return hipErrorInvalidValue;
    snprintf(pciBusId, (size_t)len, "0000:%02x:00.0", (device + 1) * 0x10);
    return hipSuccess;
}
hipError_t hipDeviceGetByPCIBusId(int* device, const char* pciBusId) {
    if (!device || !pciBusId) return hipErrorInvalidValue;
    unsigned int bus = 0x10;
    sscanf(pciBusId, "%*x:%x:", &bus);
    *device = (int)((bus / 0x10) > 0 ? (bus / 0x10) - 1 : 0);
    return hipSuccess;
}
hipError_t hipDeviceSynchronize(void) { return hipSuccess; }
hipError_t hipDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -1;
    return hipSuccess;
}
hipError_t hipDeviceSetLimit(enum hipLimit_t limit, size_t value) { (void)limit; (void)value; return hipSuccess; }
hipError_t hipRuntimeGetVersion(int* v) { if (v) *v = 70051831; return hipSuccess; }
hipError_t hipDriverGetVersion(int* v) { if (v) *v = 70051831; return hipSuccess; }

hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int deviceId) {
    if (!prop) return hipErrorInvalidValue;
    memset(prop, 0, sizeof(*prop));
    snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI300X");
    snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx942:sramecc+:xnack-");
    prop->totalGlobalMem = 192ULL * 1024ULL * 1024ULL * 1024ULL;
    prop->sharedMemPerBlock = 65536;
    prop->sharedMemPerBlockOptin = 65536;
    prop->sharedMemPerMultiprocessor = 65536;
    prop->reservedSharedMemPerBlock = 0;
    prop->regsPerBlock = 65536;
    prop->warpSize = 64;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 1024;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65536;
    prop->maxGridSize[2] = 65536;
    prop->clockRate = 2100000;
    prop->memoryClockRate = 1300000;
    prop->memoryBusWidth = 8192;
    prop->totalConstMem = 2147483647;
    prop->major = 9;
    prop->minor = 4;
    prop->multiProcessorCount = 304;
    prop->l2CacheSize = 4 * 1024 * 1024;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->pciDomainID = 0;
    prop->pciBusID = (deviceId + 1) * 0x10;
    prop->pciDeviceID = 0;
    prop->concurrentKernels = 1;
    prop->cooperativeLaunch = 1;
    prop->unifiedAddressing = 1;
    prop->managedMemory = 1;
    prop->maxSharedMemoryPerMultiProcessor = 65536;
    prop->isLargeBar = 1;
    return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int* pi, hipDeviceAttribute_t attr, int deviceId) {
    if (!pi) return hipErrorInvalidValue;
    switch (attr) {
        case hipDeviceAttributeMultiprocessorCount: *pi = 304; break;
        case hipDeviceAttributeWarpSize: *pi = 64; break;
        case hipDeviceAttributeMaxThreadsPerBlock: *pi = 1024; break;
        case hipDeviceAttributeMaxSharedMemoryPerBlock: *pi = 65536; break;
        case hipDeviceAttributeSharedMemPerBlockOptin: *pi = 65536; break;
        case hipDeviceAttributeSharedMemPerMultiprocessor: *pi = 65536; break;
        case hipDeviceAttributeMaxSharedMemoryPerMultiprocessor: *pi = 65536; break;
        case hipDeviceAttributeReservedSharedMemPerBlock: *pi = 0; break;
        case hipDeviceAttributeMaxBlocksPerMultiProcessor: *pi = 32; break;
        case hipDeviceAttributeMaxRegistersPerBlock: *pi = 65536; break;
        case hipDeviceAttributeMaxRegistersPerMultiprocessor: *pi = 65536; break;
        case hipDeviceAttributeL2CacheSize: *pi = 4 * 1024 * 1024; break;
        case hipDeviceAttributeComputeCapabilityMajor: *pi = 9; break;
        case hipDeviceAttributeComputeCapabilityMinor: *pi = 4; break;
        case hipDeviceAttributeClockRate: *pi = 2100000; break;
        case hipDeviceAttributeMemoryClockRate: *pi = 1300000; break;
        case hipDeviceAttributeMemoryBusWidth: *pi = 8192; break;
        case hipDeviceAttributePciBusId: *pi = (deviceId + 1) * 0x10; break;
        case hipDeviceAttributePciDeviceId: *pi = 0; break;
        case hipDeviceAttributePciDomainID: *pi = 0; break;
        case hipDeviceAttributeVirtualMemoryManagementSupported: *pi = 1; break;
        case hipDeviceAttributeMemoryPoolsSupported: *pi = 1; break;
        case hipDeviceAttributeCooperativeLaunch: *pi = 1; break;
        case hipDeviceAttributeUnifiedAddressing: *pi = 1; break;
        case hipDeviceAttributeManagedMemory: *pi = 1; break;
        default: *pi = 1; break;
    }
    return hipSuccess;
}

static hipError_t create_stream_impl(hipStream_t* s, unsigned int flags, int priority) {
    if (!s) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    init_logging_locked();
    uint64_t sid = g_next_stream_id++;
    *s = (hipStream_t)(uintptr_t)(0x55000000ULL + sid);
    if (g_log_fp) {
        char scope_buf[192];
        format_scope_path_locked(scope_buf, sizeof(scope_buf));
        fprintf(g_log_fp, "{\"event\":\"stream_create\",\"stream_id\":%llu,\"flags\":%u,\"priority\":%d,\"gpu\":%d,\"component\":",
                (unsigned long long)sid, flags, priority, t_device);
        json_escape_fputs(g_log_fp, g_component);
        fprintf(g_log_fp, ",\"scope_path\":");
        json_escape_fputs(g_log_fp, scope_buf);
        fprintf(g_log_fp, "}\n");
        fflush(g_log_fp);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipStreamCreate(hipStream_t* s) { return create_stream_impl(s, 0, 0); }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned int f) { return create_stream_impl(s, f, 0); }
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned int f, int p) { return create_stream_impl(s, f, p); }
hipError_t hipExtStreamCreateWithCUMask(hipStream_t* s, uint32_t cuMaskSize, const uint32_t* cuMask) {
    (void)cuMaskSize; (void)cuMask; return create_stream_impl(s, 0, 0);
}
int hipGetStreamDeviceId(hipStream_t s) { (void)s; return t_device; }
hipError_t hipStreamGetDevice(hipStream_t s, hipDevice_t* dev) { (void)s; if (dev) *dev = t_device; return hipSuccess; }
hipError_t hipStreamGetFlags(hipStream_t s, unsigned int* flags) { (void)s; if (flags) *flags = 0; return hipSuccess; }
hipError_t hipStreamGetPriority(hipStream_t s, int* priority) { (void)s; if (priority) *priority = 0; return hipSuccess; }
hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle, hipEvent_t event) {
    (void)event; if (handle) memset(handle, 0, sizeof(*handle)); return hipSuccess;
}
hipError_t hipIpcOpenEventHandle(hipEvent_t* event, hipIpcEventHandle_t handle) {
    (void)handle;
    pthread_mutex_lock(&g_mu);
    uint64_t eid = g_next_event_id++;
    if (event) *event = (hipEvent_t)(uintptr_t)(0xEE000000ULL + eid);
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t s) { (void)s; return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t s) { (void)s; return hipSuccess; }
hipError_t hipStreamQuery(hipStream_t s) { (void)s; return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned int f) {
    (void)f;
    pthread_mutex_lock(&g_mu);
    init_logging_locked();
    if (g_log_fp) {
        char scope_buf[192];
        format_scope_path_locked(scope_buf, sizeof(scope_buf));
        fprintf(g_log_fp, "{\"event\":\"stream_wait_event\",\"stream_id\":%llu,\"event_id\":%llu,\"launch_seq\":%llu,\"gpu\":%d,\"component\":",
                (unsigned long long)stream_ptr_to_id(s),
                (unsigned long long)event_ptr_to_id(e),
                (unsigned long long)g_launch_seq, t_device);
        json_escape_fputs(g_log_fp, g_component);
        fprintf(g_log_fp, ",\"scope_path\":");
        json_escape_fputs(g_log_fp, scope_buf);
        fprintf(g_log_fp, "}\n");
        fflush(g_log_fp);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode m) { (void)s; (void)m; return hipSuccess; }
hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t* g) { (void)s; if (g) *g = (hipGraph_t)(uintptr_t)0x66000001ULL; return hipSuccess; }
hipError_t hipStreamWriteValue32(hipStream_t s, void* ptr, uint32_t value, unsigned int flags) {
    (void)s; (void)flags; if (ptr) *(uint32_t*)ptr = value; return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) { (void)s; if (st) *st = hipStreamCaptureStatusNone; return hipSuccess; }
hipError_t hipStreamGetCaptureInfo(hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id) {
    (void)s; if (st) *st = hipStreamCaptureStatusNone; if (id) *id = 0; return hipSuccess;
}
hipError_t hipStreamGetCaptureInfo_v2(hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id,
                                      hipGraph_t* g, const hipGraphNode_t** d, size_t* nd) {
    (void)s; if (st) *st = hipStreamCaptureStatusNone; if (id) *id = 0;
    if (g) *g = NULL; if (d) *d = NULL; if (nd) *nd = 0; return hipSuccess;
}
hipError_t hipStreamUpdateCaptureDependencies(hipStream_t s, hipGraphNode_t* deps, size_t numDeps, unsigned int flags) {
    (void)s; (void)deps; (void)numDeps; (void)flags; return hipSuccess;
}
hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* m) { if (m) *m = hipStreamCaptureModeRelaxed; return hipSuccess; }

hipError_t hipEventCreate(hipEvent_t* e) {
    if (!e) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    uint64_t eid = g_next_event_id++;
    *e = (hipEvent_t)(uintptr_t)(0xEE000000ULL + eid);
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned int f) { (void)f; return hipEventCreate(e); }
hipError_t hipEventDestroy(hipEvent_t e) { (void)e; return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t e, hipStream_t s) {
    pthread_mutex_lock(&g_mu);
    init_logging_locked();
    if (g_log_fp) {
        char scope_buf[192];
        format_scope_path_locked(scope_buf, sizeof(scope_buf));
        fprintf(g_log_fp, "{\"event\":\"event_record\",\"event_id\":%llu,\"stream_id\":%llu,\"launch_seq\":%llu,\"gpu\":%d,\"component\":",
                (unsigned long long)event_ptr_to_id(e),
                (unsigned long long)stream_ptr_to_id(s),
                (unsigned long long)g_launch_seq, t_device);
        json_escape_fputs(g_log_fp, g_component);
        fprintf(g_log_fp, ",\"scope_path\":");
        json_escape_fputs(g_log_fp, scope_buf);
        fprintf(g_log_fp, "}\n");
        fflush(g_log_fp);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}
hipError_t hipEventSynchronize(hipEvent_t e) { (void)e; return hipSuccess; }
hipError_t hipEventQuery(hipEvent_t e) { (void)e; return hipSuccess; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) { (void)a; (void)b; if (ms) *ms = 0.01f; return hipSuccess; }

hipError_t hipGetLastError(void) { hipError_t e = t_last_err; t_last_err = hipSuccess; return e; }
hipError_t hipExtGetLastError(void) { return hipGetLastError(); }
hipError_t hipPeekAtLastError(void) { return t_last_err; }
const char* hipGetErrorString(hipError_t err) { return err == hipSuccess ? "no error" : "fake_hip_error"; }
const char* hipGetErrorName(hipError_t err) { return err == hipSuccess ? "hipSuccess" : "hipErrorUnknown"; }
hipError_t hipDrvGetErrorString(hipError_t err, const char** str) { if (str) *str = hipGetErrorString(err); return hipSuccess; }

hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* n, const void* f, int b, size_t sm) {
    (void)f; (void)b; (void)sm; if (n) *n = 4; return hipSuccess;
}
hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* n, hipFunction_t f, int b, size_t sm) {
    (void)f; (void)b; (void)sm; if (n) *n = 4; return hipSuccess;
}
hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, const void* f,
                                             size_t dynSharedMemPerBlk, int blockSizeLimit) {
    (void)f; (void)dynSharedMemPerBlk;
    if (gridSize) *gridSize = 304;
    if (blockSize) *blockSize = (blockSizeLimit > 0 && blockSizeLimit < 256) ? blockSizeLimit : 256;
    return hipSuccess;
}
hipError_t hipFuncGetAttributes(struct hipFuncAttributes* attr, const void* func) {
    (void)func;
    if (attr) {
        memset(attr, 0, sizeof(*attr));
        attr->maxThreadsPerBlock = 1024;
        attr->numRegs = 64;
        attr->sharedSizeBytes = 0;
        attr->maxDynamicSharedSizeBytes = 65536;
    }
    return hipSuccess;
}
hipError_t hipFuncSetAttribute(const void* f, hipFuncAttribute a, int v) { (void)f; (void)a; (void)v; return hipSuccess; }

hipError_t hipGraphAddDependencies(hipGraph_t g, const hipGraphNode_t* f, const hipGraphNode_t* t, size_t n) {
    (void)g; (void)f; (void)t; (void)n; return hipSuccess;
}
hipError_t hipGraphAddEventRecordNode(hipGraphNode_t* n, hipGraph_t g, const hipGraphNode_t* d, size_t nd, hipEvent_t e) {
    (void)n; (void)g; (void)d; (void)nd; (void)e; return hipSuccess;
}
hipError_t hipGraphAddHostNode(hipGraphNode_t* n, hipGraph_t g, const hipGraphNode_t* d, size_t nd, const hipHostNodeParams* p) {
    (void)n; (void)g; (void)d; (void)nd; (void)p; return hipSuccess;
}
hipError_t hipGraphRetainUserObject(hipGraph_t g, hipUserObject_t o, unsigned int c, unsigned int f) {
    (void)g; (void)o; (void)c; (void)f; return hipSuccess;
}
hipError_t hipGraphDestroy(hipGraph_t g) { (void)g; return hipSuccess; }
hipError_t hipGraphExecDestroy(hipGraphExec_t ge) { (void)ge; return hipSuccess; }
hipError_t hipGraphGetNodes(hipGraph_t g, hipGraphNode_t* nodes, size_t* numNodes) {
    (void)g; (void)nodes; if (numNodes) *numNodes = 0; return hipSuccess;
}
hipError_t hipGraphInstantiate(hipGraphExec_t* ge, hipGraph_t g, hipGraphNode_t* errNode, char* logBuf, size_t bufSz) {
    (void)g; (void)errNode; (void)logBuf; (void)bufSz;
    if (ge) *ge = (hipGraphExec_t)(uintptr_t)0x66000002ULL;
    return hipSuccess;
}
hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* ge, hipGraph_t g, unsigned long long flags) {
    (void)g; (void)flags;
    if (ge) *ge = (hipGraphExec_t)(uintptr_t)0x66000002ULL;
    return hipSuccess;
}
hipError_t hipGraphLaunch(hipGraphExec_t ge, hipStream_t s) { (void)ge; (void)s; return hipSuccess; }
hipError_t hipGraphDebugDotPrint(hipGraph_t g, const char* path, unsigned int flags) {
    (void)g; (void)path; (void)flags; return hipSuccess;
}
hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t fn, void* ud) { (void)s; if (fn) fn(ud); return hipSuccess; }

/* -------------------------------------------------------------------------
 * Kernel Registration, Module Globals & Launch Kernarg Scanner (1+2-level)
 * ------------------------------------------------------------------------- */

void** __hipRegisterFatBinary(const void* data) {
    static void* dummy_handle = (void*)0xFA7B1001ULL;
    (void)data;
    return &dummy_handle;
}
void __hipUnregisterFatBinary(void** h) { (void)h; }

void __hipRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun,
                           const char* deviceName, int thread_limit, uint3* tid, uint3* bid,
                           dim3* bDim, dim3* gDim, int* wSize) {
    (void)fatCubinHandle; (void)deviceFun; (void)thread_limit;
    (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
    pthread_mutex_lock(&g_mu);
    ensure_tables_locked();
    if (g_funcs && g_num_funcs < MAX_FUNCS) {
        FuncRec* fr = &g_funcs[g_num_funcs++];
        fr->handle = (const void*)hostFun;
        snprintf(fr->name, sizeof(fr->name), "%.511s", deviceName ? deviceName : (deviceFun ? deviceFun : "<unnamed>"));
        snprintf(fr->source_module, sizeof(fr->source_module), "fatbin");
    }
    pthread_mutex_unlock(&g_mu);
}

void __hipRegisterVar(void** h, char* hv, char* da, const char* dn, int e, size_t sz, int c, int g) {
    (void)h; (void)hv; (void)da; (void)dn; (void)e; (void)sz; (void)c; (void)g;
}
void __hipRegisterManagedVar(void** h, void** hv, void* da, const char* dn, int e, size_t sz, int c, int g) {
    (void)h; (void)hv; (void)da; (void)dn; (void)e; (void)sz; (void)c; (void)g;
}

hipError_t __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream) {
    if (t_call_sp < MAX_CALL_STACK) {
        t_call_stack[t_call_sp].grid = gridDim;
        t_call_stack[t_call_sp].block = blockDim;
        t_call_stack[t_call_sp].sharedMem = sharedMem;
        t_call_stack[t_call_sp].stream = stream;
        t_call_sp++;
    }
    return hipSuccess;
}

hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem, hipStream_t* stream) {
    if (t_call_sp > 0) {
        t_call_sp--;
        if (gridDim) *gridDim = t_call_stack[t_call_sp].grid;
        if (blockDim) *blockDim = t_call_stack[t_call_sp].block;
        if (sharedMem) *sharedMem = t_call_stack[t_call_sp].sharedMem;
        if (stream) *stream = t_call_stack[t_call_sp].stream;
    }
    return hipSuccess;
}

static const char* lookup_func_name_locked(const void* handle) {
    for (int i = g_num_mod_funcs - 1; i >= 0; --i) {
        if (g_mod_funcs[i].handle == handle) return g_mod_funcs[i].name;
    }
    if (g_funcs) {
        for (int i = g_num_funcs - 1; i >= 0; --i) {
            if (g_funcs[i].handle == handle) return g_funcs[i].name;
        }
    }
    return "<unknown_kernel>";
}

hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
    if (!module) return hipErrorInvalidValue;
    *module = (hipModule_t)strdup(fname ? fname : "<module>");
    return hipSuccess;
}
hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
    (void)image; if (!module) return hipErrorInvalidValue;
    *module = (hipModule_t)strdup("<mem_module>"); return hipSuccess;
}
hipError_t hipModuleLoadDataEx(hipModule_t* m, const void* img, unsigned int n, hipJitOption* o, void** v) {
    (void)n; (void)o; (void)v; return hipModuleLoadData(m, img);
}
hipError_t hipModuleUnload(hipModule_t m) { (void)m; return hipSuccess; }

hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname) {
    if (!function || !kname) return hipErrorInvalidValue;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_num_mod_funcs; ++i) {
        if (strcmp(g_mod_funcs[i].name, kname) == 0) {
            *function = (hipFunction_t)g_mod_funcs[i].handle;
            pthread_mutex_unlock(&g_mu);
            return hipSuccess;
        }
    }
    void* synth = (void*)(uintptr_t)(0xF0000000ULL + (uint64_t)(g_num_mod_funcs + 1) * 16ULL);
    if (g_num_mod_funcs < MAX_MOD_FUNCS) {
        FuncRec* fr = &g_mod_funcs[g_num_mod_funcs++];
        fr->handle = synth;
        snprintf(fr->name, sizeof(fr->name), "%.511s", kname);
        snprintf(fr->source_module, sizeof(fr->source_module), "%.255s", module ? (const char*)module : "<module>");
    }
    *function = (hipFunction_t)synth;
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t hmod, const char* name) {
    (void)hmod;
    size_t sz = 65536;
    pthread_mutex_lock(&g_mu);
    RegionRec* r = NULL;
    void* p = alloc_backed_region_locked(sz, t_device, "hipModuleGetGlobal",
                                         0, "local", "rw", 0, 0, 0, 1,
                                         name ? name : "<module_global>",
                                         "module_global", &r);
    pthread_mutex_unlock(&g_mu);
    if (dptr) *dptr = (hipDeviceptr_t)p;
    if (bytes) *bytes = sz;
    return p ? hipSuccess : hipErrorOutOfMemory;
}

/* Scan up to 2 levels of indirection (e.g. SymmMemObj* -> peerPtrs* -> [rank 0..7] or RankData* -> [rank 0..7])
 * and classify self_slots (owned rank 0) vs peer_slots (IPC alias / remote).
 * Fine-grained Python/framework tensor sub-ranges (`fake_hip_tag_tensor_range`) take precedence over
 * coarse PyTorch CUDACachingAllocator slabs for semantic `role`, `tensor_name`, `domain`, and `mtype`. */
static void emit_ptr_match_locked(FILE* fp, int* first_hit, int kernarg_off, int arg_idx,
                                  uint64_t val, const RegionRec* r) {
    if (!*first_hit) fputc(',', fp);
    *first_hit = 0;
    uint64_t reg_off = val - (uint64_t)r->base;
    const TensorTagRec* ttag = find_tensor_tag_locked((uintptr_t)val);
    const char* eff_dom = (ttag && ttag->domain[0]) ? ttag->domain : r->domain;
    const char* eff_mt = (ttag && ttag->mtype[0]) ? ttag->mtype : r->mtype;
    const char* eff_role = (ttag && ttag->role[0]) ? ttag->role : r->role;
    const char* eff_tname = (ttag && ttag->name[0]) ? ttag->name : r->name;
    size_t eff_sz = (ttag && ttag->size > 0) ? ttag->size : r->size;
    fprintf(fp, "{\"kernarg_offset\":%d,\"arg_index\":%d,\"ptr_hex\":\"0x%llx\","
                "\"region_id\":%d,\"region_offset\":%llu,\"size_bytes\":%zu,"
                "\"tensor_tagged\":%s,\"role\":",
            kernarg_off, arg_idx, (unsigned long long)val,
            r->id, (unsigned long long)reg_off, eff_sz,
            ttag ? "true" : "false");
    json_escape_fputs(fp, eff_role);
    fprintf(fp, ",\"tensor_name\":");
    json_escape_fputs(fp, eff_tname);
    fprintf(fp, ",\"domain\":");
    json_escape_fputs(fp, eff_dom);
    fprintf(fp, ",\"mtype\":");
    json_escape_fputs(fp, eff_mt);
    fprintf(fp, ",\"ipc_shared\":%s,\"peer_of_id\":%d,\"alloc_api\":",
            r->ipc_shared ? "true" : "false", r->peer_of_id);
    json_escape_fputs(fp, r->api);
    fprintf(fp, ",\"hip_flags_hex\":\"0x%x\",\"scope_path\":", r->hip_flags);
    json_escape_fputs(fp, r->scope_path);
    fprintf(fp, ",\"caller_so\":");
    json_escape_fputs(fp, r->caller_so);
    fprintf(fp, ",\"caller_sym\":");
    json_escape_fputs(fp, r->caller_sym);

    fprintf(fp, ",\"indirect_hits\":[");
    int first_ind = 1;
    int self_slots = 0, peer_slots = 0;
    if (strcmp(r->domain, "local") == 0 && !r->is_virtual_only && !r->freed &&
        r->size >= 8 && r->size <= (16u * 1024u * 1024u)) {
        size_t scan_lim = r->size - (size_t)reg_off;
        if (scan_lim > 256) scan_lim = 256;
        const uint8_t* p = (const uint8_t*)(uintptr_t)val;
        for (size_t j = 0; j + 8 <= scan_lim; j += 8) {
            uint64_t sub = 0;
            memcpy(&sub, p + j, 8);
            RegionRec* sr = find_region_locked((uintptr_t)sub);
            if (sr && sr->id != r->id) {
                if (!first_ind) fputc(',', fp);
                first_ind = 0;
                int is_peer_slot = (sr->peer_of_id > 0) ? 1 : 0;
                if (strcmp(sr->domain, "xgmi") == 0) {
                    if (is_peer_slot) peer_slots++;
                    else self_slots++;
                }
                fprintf(fp, "{\"depth\":1,\"inner_offset\":%zu,\"region_id\":%d,\"domain\":", j, sr->id);
                json_escape_fputs(fp, sr->domain);
                fprintf(fp, ",\"mtype\":");
                json_escape_fputs(fp, sr->mtype);
                fprintf(fp, ",\"ipc_shared\":%s,\"is_peer_alias\":%s,\"size_bytes\":%zu}",
                        sr->ipc_shared ? "true" : "false",
                        is_peer_slot ? "true" : "false",
                        sr->size);

                /* 2nd-level check for SymmMemObj -> p2pDev[0..W-1] pointer array */
                if (strcmp(sr->domain, "local") == 0 && !sr->is_virtual_only && !sr->freed &&
                    sr->size >= 16 && sr->size <= 256) {
                    const uint8_t* p2 = (const uint8_t*)(uintptr_t)sub;
                    size_t lim2 = sr->size > 128 ? 128 : sr->size;
                    for (size_t k = 0; k + 8 <= lim2; k += 8) {
                        uint64_t sub2 = 0;
                        memcpy(&sub2, p2 + k, 8);
                        RegionRec* sr2 = find_region_locked((uintptr_t)sub2);
                        if (sr2 && strcmp(sr2->domain, "xgmi") == 0) {
                            int is_p2 = (sr2->peer_of_id > 0 || k > 0) ? 1 : 0;
                            if (is_p2) peer_slots++;
                            else self_slots++;
                            fputc(',', fp);
                            fprintf(fp, "{\"depth\":2,\"inner_offset\":%zu,\"region_id\":%d,\"domain\":", k, sr2->id);
                            json_escape_fputs(fp, sr2->domain);
                            fprintf(fp, ",\"mtype\":");
                            json_escape_fputs(fp, sr2->mtype);
                            fprintf(fp, ",\"ipc_shared\":%s,\"is_peer_alias\":%s,\"size_bytes\":%zu}",
                                    sr2->ipc_shared ? "true" : "false",
                                    is_p2 ? "true" : "false",
                                    sr2->size);
                        }
                    }
                }
            }
        }
    }
    fprintf(fp, "],\"peer_table_self_slots\":%d,\"peer_table_peer_slots\":%d}", self_slots, peer_slots);
}

static void log_launch_buffer_locked(const char* launch_api, const char* func_name,
                                     dim3 grid, dim3 block, size_t smem, hipStream_t stream,
                                     const uint8_t* buf, size_t buf_sz) {
    init_logging_locked();
    if (!g_log_fp) return;
    uint64_t seq = ++g_launch_seq;
    char scope_buf[192];
    format_scope_path_locked(scope_buf, sizeof(scope_buf));
    fprintf(g_log_fp, "{\"event\":\"kernel_launch\",\"launch_seq\":%llu,\"stream_id\":%llu,\"launch_api\":",
            (unsigned long long)seq, (unsigned long long)stream_ptr_to_id(stream));
    json_escape_fputs(g_log_fp, launch_api);
    fprintf(g_log_fp, ",\"component\":");
    json_escape_fputs(g_log_fp, g_component);
    fprintf(g_log_fp, ",\"scope_path\":");
    json_escape_fputs(g_log_fp, scope_buf);
    fprintf(g_log_fp, ",\"gpu\":%d,\"kernel_name\":", t_device);
    json_escape_fputs(g_log_fp, func_name);
    fprintf(g_log_fp, ",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_mem\":%zu,\"kernarg_bytes\":%zu,\"kernarg_hits\":[",
            grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, buf_sz);

    int first_hit = 1;
    if (buf && buf_sz >= 8) {
        for (size_t off = 0; off + 8 <= buf_sz; off += 8) {
            uint64_t val = 0;
            memcpy(&val, buf + off, 8);
            RegionRec* r = find_region_locked((uintptr_t)val);
            if (r) emit_ptr_match_locked(g_log_fp, &first_hit, (int)off, -1, val, r);
        }
    }
    fprintf(g_log_fp, "]}\n");
    fflush(g_log_fp);
}

static void log_launch_args_locked(const char* launch_api, const char* func_name,
                                   dim3 grid, dim3 block, size_t smem, hipStream_t stream, void** args) {
    init_logging_locked();
    if (!g_log_fp) return;
    uint64_t seq = ++g_launch_seq;
    const KernelSchema* sc = find_schema_locked(func_name);
    char scope_buf[192];
    format_scope_path_locked(scope_buf, sizeof(scope_buf));

    fprintf(g_log_fp, "{\"event\":\"kernel_launch\",\"launch_seq\":%llu,\"stream_id\":%llu,\"launch_api\":",
            (unsigned long long)seq, (unsigned long long)stream_ptr_to_id(stream));
    json_escape_fputs(g_log_fp, launch_api);
    fprintf(g_log_fp, ",\"component\":");
    json_escape_fputs(g_log_fp, g_component);
    fprintf(g_log_fp, ",\"scope_path\":");
    json_escape_fputs(g_log_fp, scope_buf);
    fprintf(g_log_fp, ",\"gpu\":%d,\"kernel_name\":", t_device);
    json_escape_fputs(g_log_fp, func_name);
    fprintf(g_log_fp, ",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_mem\":%zu,\"schema_matched\":%s,\"kernarg_bytes\":%d,\"kernarg_hits\":[",
            grid.x, grid.y, grid.z, block.x, block.y, block.z, smem,
            sc ? "true" : "false", sc ? sc->kernarg_size : 0);

    int first_hit = 1;
    if (args && sc) {
        for (int i = 0; i < sc->num_args; ++i) {
            const ArgSpec* a = &sc->args[i];
            if (!args[i] || a->size < 8) continue;
            const uint8_t* raw = (const uint8_t*)args[i];
            for (int off = 0; off + 8 <= a->size; off += 8) {
                uint64_t val = 0;
                memcpy(&val, raw + off, 8);
                RegionRec* r = find_region_locked((uintptr_t)val);
                if (r) emit_ptr_match_locked(g_log_fp, &first_hit, a->offset + off, i, val, r);
            }
        }
    } else if (args && func_name && strstr(func_name, "ncclDevKernelArgsStorageILm4096EE") && args[0]) {
        /* Fallback for compressed-fatbin RCCL generic kernel whose single arg0 is a 4096B by_value struct */
        const uint8_t* raw = (const uint8_t*)args[0];
        for (int off = 0; off + 8 <= 4096; off += 8) {
            uint64_t val = 0;
            memcpy(&val, raw + off, 8);
            RegionRec* r = find_region_locked((uintptr_t)val);
            if (r) emit_ptr_match_locked(g_log_fp, &first_hit, off, 0, val, r);
        }
    }
    fprintf(g_log_fp, "]}\n");
    fflush(g_log_fp);
}

hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                           void** args, size_t sharedMemBytes, hipStream_t stream) {
    pthread_mutex_lock(&g_mu);
    const char* name = lookup_func_name_locked(function_address);
    log_launch_args_locked("hipLaunchKernel", name, numBlocks, dimBlocks, sharedMemBytes, stream, args);
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipExtLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                              void** args, size_t sharedMemBytes, hipStream_t stream,
                              hipEvent_t startEvent, hipEvent_t stopEvent, int flags) {
    (void)startEvent; (void)stopEvent; (void)flags;
    return hipLaunchKernel(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
}

hipError_t hipModuleLaunchKernel(hipFunction_t f,
                                 unsigned int gx, unsigned int gy, unsigned int gz,
                                 unsigned int bx, unsigned int by, unsigned int bz,
                                 unsigned int smem, hipStream_t stream,
                                 void** kernelParams, void** extra) {
    dim3 g = {gx, gy, gz};
    dim3 b = {bx, by, bz};
    pthread_mutex_lock(&g_mu);
    const char* name = lookup_func_name_locked((const void*)f);
    if (extra) {
        const uint8_t* buf = NULL;
        size_t buf_sz = 0;
        for (int i = 0; extra[i] != HIP_LAUNCH_PARAM_END && i < 32; ++i) {
            if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) buf = (const uint8_t*)extra[++i];
            else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
                size_t* sp = (size_t*)extra[++i];
                if (sp) buf_sz = *sp;
            }
        }
        log_launch_buffer_locked("hipModuleLaunchKernel", name, g, b, smem, stream, buf, buf_sz);
    } else {
        log_launch_args_locked("hipModuleLaunchKernel", name, g, b, smem, stream, kernelParams);
    }
    pthread_mutex_unlock(&g_mu);
    return hipSuccess;
}

hipError_t hipExtModuleLaunchKernel(hipFunction_t f,
                                    uint32_t gwx, uint32_t gwy, uint32_t gwz,
                                    uint32_t lwx, uint32_t lwy, uint32_t lwz,
                                    size_t smem, hipStream_t stream,
                                    void** kernelParams, void** extra,
                                    hipEvent_t sEv, hipEvent_t eEv, uint32_t flags) {
    (void)sEv; (void)eEv; (void)flags;
    return hipModuleLaunchKernel(f, lwx ? gwx / lwx : gwx, lwy ? gwy / lwy : gwy, lwz ? gwz / lwz : gwz,
                                 lwx, lwy, lwz, (unsigned int)smem, stream, kernelParams, extra);
}

/* -------------------------------------------------------------------------
 * Minimal ROCR_1 HSA & ROCm-SMI Stubs
 * ------------------------------------------------------------------------- */

typedef int hsa_status_t;
typedef struct { uint64_t handle; } hsa_agent_t;
typedef struct { uint64_t handle; } hsa_amd_memory_pool_t;

hsa_status_t hsa_init(void) { return 0; }
hsa_status_t hsa_shut_down(void) { return 0; }
hsa_status_t hsa_system_get_info(int attr, void* value) {
    if (!value) return 0;
    if (attr == 0) *(uint16_t*)value = 1;
    else if (attr == 1) *(uint16_t*)value = 1;
    else if (attr == 2) *(uint64_t*)value = 1000000000ULL;
    else *(uint64_t*)value = 1;
    return 0;
}
hsa_status_t hsa_status_string(hsa_status_t st, const char** s) { (void)st; if (s) *s = "HSA_STATUS_SUCCESS"; return 0; }
hsa_status_t hsa_iterate_agents(hsa_status_t (*cb)(hsa_agent_t, void*), void* data) {
    if (!cb) return 0;
    for (int i = 0; i < g_world_size; ++i) {
        hsa_agent_t a = { (uint64_t)(0xA000 + i) };
        hsa_status_t s = cb(a, data);
        if (s != 0) return s;
    }
    return 0;
}
hsa_status_t hsa_agent_get_info(hsa_agent_t a, int attr, void* value) {
    (void)a; if (!value) return 0;
    if (attr == 17) *(uint32_t*)value = 1;
    else if (attr == 0) snprintf((char*)value, 64, "gfx942");
    else *(uint64_t*)value = 0;
    return 0;
}
hsa_status_t hsa_amd_agent_iterate_memory_pools(hsa_agent_t a, hsa_status_t (*cb)(hsa_amd_memory_pool_t, void*), void* d) {
    if (!cb) return 0;
    hsa_amd_memory_pool_t p = { a.handle + 0x100 };
    return cb(p, d);
}
hsa_status_t hsa_amd_memory_pool_get_info(hsa_amd_memory_pool_t p, int a, void* v) { (void)p; (void)a; if (v) *(uint64_t*)v = 0; return 0; }
hsa_status_t hsa_amd_memory_lock_to_pool(void* hp, size_t sz, hsa_agent_t* ag, int na, hsa_amd_memory_pool_t p, uint32_t f, void** ap) {
    (void)sz; (void)ag; (void)na; (void)p; (void)f; if (ap) *ap = hp; return 0;
}
hsa_status_t hsa_amd_portable_export_dmabuf(const void* p, size_t sz, int* db, uint64_t* off) {
    (void)p; (void)sz;
    static int (*real_open)(const char*, int, ...) = NULL;
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    if (db) *db = real_open ? real_open("/dev/null", O_RDWR, 0) : -1;
    if (off) *off = 0;
    return 0;
}

int rsmi_init(uint64_t f) { (void)f; return 0; }
int rsmi_shut_down(void) { return 0; }
int rsmi_num_monitor_devices(uint32_t* n) {
    if (!n) return 1;
    pthread_mutex_lock(&g_mu);
    init_logging_locked();
    *n = (uint32_t)g_world_size;
    pthread_mutex_unlock(&g_mu);
    return 0;
}
int rsmi_dev_pci_id_get(uint32_t dv_ind, uint64_t* bdfid) {
    if (!bdfid) return 1;
    uint64_t bus = (uint64_t)((dv_ind + 1u) * 0x10u);
    *bdfid = (bus << 8);
    return 0;
}
int rsmi_is_P2P_accessible(uint32_t a, uint32_t b, int* acc) { (void)a; (void)b; if (acc) *acc = 1; return 0; }
int rsmi_topo_get_link_type(uint32_t a, uint32_t b, uint64_t* hops, int* type) {
    (void)a; (void)b; if (hops) *hops = 1; if (type) *type = 2; return 0;
}
int rsmi_topo_get_link_weight(uint32_t a, uint32_t b, uint64_t* w) { (void)a; (void)b; if (w) *w = 15; return 0; }
int rsmi_topo_numa_affinity_get(uint32_t dv, int32_t* numa) { if (numa) *numa = (dv < 4) ? 0 : 1; return 0; }
int rsmi_status_string(int st, const char** s) { if (s) *s = (st == 0) ? "RSMI_STATUS_SUCCESS" : "RSMI_STATUS_ERROR"; return 0; }
