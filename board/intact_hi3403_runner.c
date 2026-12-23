/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * INTACT / INTACT-Zero Persistent Multi-Model SVP_ACL Runtime & Benchmark
 * for HiSilicon Hi3403 / SS928 (OrangePi 3403 / Euler Pi 2.0, PICO V101).
 *
 * Key engineering invariants:
 *   - ALWAYS resolves multi-input tensors by ONNX/OM tensor name via
 *     svp_acl_mdl_get_input_index_by_name() so ATC input reordering can NEVER
 *     silently swap equal-shape inputs (e.g., z_cur vs z_goal).
 *   - Same C source compiles for both PC x86 libinstsim and OrangePi AArch64.
 *   - Supports --inspect (prints exact names/dims/strides/sizes), --single
 *     (deterministic one-shot execution), and persistent multi-model --bench
 *     (separate verification dump arm vs pure timing arm with p50/p95/Hz JSON).
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "svp_acl.h"
#include "svp_acl_ext.h"
#include "svp_acl_mdl.h"
#include "svp_acl_rt.h"

#define MAX_USER_INPUTS 16

typedef struct {
    const char *path;
    uint32_t model_id;
    void *model_mem;
    size_t model_size;
    svp_acl_mdl_desc *desc;
    svp_acl_mdl_dataset *inputs;
    svp_acl_mdl_dataset *outputs;
    size_t total_inputs;
    size_t user_inputs;
    size_t total_outputs;
    int loaded;
} resident_om_t;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile(double *sorted, size_t n, double frac)
{
    if (n == 0) return 0.0;
    if (n == 1) return sorted[0];
    double pos = frac * (double)(n - 1);
    size_t lo = (size_t)floor(pos);
    size_t hi = (size_t)ceil(pos);
    if (lo == hi) return sorted[lo];
    return sorted[lo] * (1.0 - (pos - (double)lo)) + sorted[hi] * (pos - (double)lo);
}

static int read_entire_file(const char *path, void **out_buf, size_t *out_size)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return -1; }
    rewind(fp);
    void *mem = NULL;
    svp_acl_error ret = svp_acl_rt_malloc_cached(&mem, (size_t)sz, SVP_ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != SVP_ACL_SUCCESS || !mem) {
        fprintf(stderr, "ERROR: svp_acl_rt_malloc_cached(%ld) failed ret=%d\n", sz, ret);
        fclose(fp);
        return -1;
    }
    if (fread(mem, 1, (size_t)sz, fp) != (size_t)sz) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        svp_acl_rt_free(mem);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    svp_acl_rt_mem_flush(mem, (size_t)sz);
    *out_buf = mem;
    *out_size = (size_t)sz;
    return 0;
}

static void destroy_dataset(svp_acl_mdl_dataset *ds)
{
    if (!ds) return;
    size_t n = svp_acl_mdl_get_dataset_num_buffers(ds);
    for (size_t i = 0; i < n; i++) {
        svp_acl_data_buffer *buf = svp_acl_mdl_get_dataset_buffer(ds, i);
        if (buf) {
            void *addr = svp_acl_get_data_buffer_addr(buf);
            if (addr) svp_acl_rt_free(addr);
            svp_acl_destroy_data_buffer(buf);
        }
    }
    svp_acl_mdl_destroy_dataset(ds);
}

static svp_acl_mdl_dataset *alloc_dataset(svp_acl_mdl_desc *desc, int is_input)
{
    size_t n = is_input ? svp_acl_mdl_get_num_inputs(desc)
                        : svp_acl_mdl_get_num_outputs(desc);
    svp_acl_mdl_dataset *ds = svp_acl_mdl_create_dataset();
    if (!ds) return NULL;
    for (size_t i = 0; i < n; i++) {
        size_t sz = is_input ? svp_acl_mdl_get_input_size_by_index(desc, i)
                             : svp_acl_mdl_get_output_size_by_index(desc, i);
        size_t stride = is_input ? svp_acl_mdl_get_input_default_stride(desc, i)
                                 : svp_acl_mdl_get_output_default_stride(desc, i);
        void *mem = NULL;
        svp_acl_error ret = svp_acl_rt_malloc_cached(&mem, sz, SVP_ACL_MEM_MALLOC_NORMAL_ONLY);
        if (ret != SVP_ACL_SUCCESS || !mem) {
            destroy_dataset(ds);
            return NULL;
        }
        memset(mem, 0, sz);
        svp_acl_rt_mem_flush(mem, sz);
        svp_acl_data_buffer *buf = svp_acl_create_data_buffer(mem, sz, stride);
        if (!buf || svp_acl_mdl_add_dataset_buffer(ds, buf) != SVP_ACL_SUCCESS) {
            if (buf) svp_acl_destroy_data_buffer(buf);
            svp_acl_rt_free(mem);
            destroy_dataset(ds);
            return NULL;
        }
    }
    return ds;
}

static int load_resident_om(resident_om_t *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    m->path = path;
    if (read_entire_file(path, &m->model_mem, &m->model_size) != 0) return -1;
    svp_acl_error ret = svp_acl_mdl_load_from_mem(m->model_mem, m->model_size, &m->model_id);
    if (ret != SVP_ACL_SUCCESS) {
        fprintf(stderr, "ERROR: svp_acl_mdl_load_from_mem(%s) ret=%d\n", path, ret);
        svp_acl_rt_free(m->model_mem);
        return -1;
    }
    m->desc = svp_acl_mdl_create_desc();
    if (!m->desc || svp_acl_mdl_get_desc(m->desc, m->model_id) != SVP_ACL_SUCCESS) {
        fprintf(stderr, "ERROR: svp_acl_mdl_get_desc(%s) failed\n", path);
        svp_acl_mdl_unload(m->model_id);
        svp_acl_rt_free(m->model_mem);
        return -1;
    }
    m->total_inputs = svp_acl_mdl_get_num_inputs(m->desc);
    m->user_inputs = m->total_inputs >= 2 ? (m->total_inputs - 2) : m->total_inputs;
    m->total_outputs = svp_acl_mdl_get_num_outputs(m->desc);
    m->inputs = alloc_dataset(m->desc, 1);
    m->outputs = alloc_dataset(m->desc, 0);
    if (!m->inputs || !m->outputs) {
        fprintf(stderr, "ERROR: dataset alloc failed for %s\n", path);
        return -1;
    }
    m->loaded = 1;
    return 0;
}

static void print_desc_json(const resident_om_t *m)
{
    printf("{\"path\": \"%s\", \"bytes\": %zu, \"inputs\": [", m->path, m->model_size);
    for (size_t i = 0; i < m->total_inputs; i++) {
        const char *nm = svp_acl_mdl_get_input_name_by_index(m->desc, i);
        size_t sz = svp_acl_mdl_get_input_size_by_index(m->desc, i);
        size_t st = svp_acl_mdl_get_input_default_stride(m->desc, i);
        int dt = (int)svp_acl_mdl_get_input_data_type(m->desc, i);
        svp_acl_mdl_io_dims dims;
        memset(&dims, 0, sizeof(dims));
        svp_acl_mdl_get_input_dims(m->desc, i, &dims);
        printf("%s{\"index\": %zu, \"name\": \"%s\", \"size\": %zu, \"stride\": %zu, \"dtype\": %d, \"dims\": [",
               i ? ", " : "", i, nm ? nm : "", sz, st, dt);
        for (size_t d = 0; d < dims.dim_count; d++) {
            printf("%s%" PRId64, d ? "," : "", (int64_t)dims.dims[d]);
        }
        printf("]}");
    }
    printf("], \"outputs\": [");
    for (size_t i = 0; i < m->total_outputs; i++) {
        const char *nm = svp_acl_mdl_get_output_name_by_index(m->desc, i);
        size_t sz = svp_acl_mdl_get_output_size_by_index(m->desc, i);
        size_t st = svp_acl_mdl_get_output_default_stride(m->desc, i);
        int dt = (int)svp_acl_mdl_get_output_data_type(m->desc, i);
        svp_acl_mdl_io_dims dims;
        memset(&dims, 0, sizeof(dims));
        svp_acl_mdl_get_output_dims(m->desc, i, &dims);
        printf("%s{\"index\": %zu, \"name\": \"%s\", \"size\": %zu, \"stride\": %zu, \"dtype\": %d, \"dims\": [",
               i ? ", " : "", i, nm ? nm : "", sz, st, dt);
        for (size_t d = 0; d < dims.dim_count; d++) {
            printf("%s%" PRId64, d ? "," : "", (int64_t)dims.dims[d]);
        }
        printf("]}");
    }
    printf("]}\n");
}

static void unload_resident_om(resident_om_t *m)
{
    if (!m || !m->loaded) return;
    destroy_dataset(m->inputs);
    destroy_dataset(m->outputs);
    if (m->desc) svp_acl_mdl_destroy_desc(m->desc);
    svp_acl_mdl_unload(m->model_id);
    if (m->model_mem) svp_acl_rt_free(m->model_mem);
    memset(m, 0, sizeof(*m));
}

static int load_input_spec(resident_om_t *m, size_t fallback_idx, const char *spec)
{
    size_t idx = fallback_idx;
    const char *path = spec;
    const char *eq = strchr(spec, '=');
    if (eq != NULL) {
        size_t nlen = (size_t)(eq - spec);
        char name_buf[256];
        if (nlen == 0 || nlen >= sizeof(name_buf)) {
            fprintf(stderr, "ERROR: invalid named input spec: %s\n", spec);
            return -1;
        }
        memcpy(name_buf, spec, nlen);
        name_buf[nlen] = '\0';
        path = eq + 1;
        svp_acl_error ret = svp_acl_mdl_get_input_index_by_name(m->desc, name_buf, &idx);
        if (ret != SVP_ACL_SUCCESS) {
            fprintf(stderr, "ERROR: input tensor name '%s' not found in %s (ret=%d)\n",
                    name_buf, m->path, ret);
            return -1;
        }
    }
    if (idx >= m->user_inputs) {
        fprintf(stderr, "ERROR: resolved input index %zu >= user_inputs %zu\n", idx, m->user_inputs);
        return -1;
    }
    svp_acl_data_buffer *buf = svp_acl_mdl_get_dataset_buffer(m->inputs, idx);
    void *addr = svp_acl_get_data_buffer_addr(buf);
    size_t sz = svp_acl_get_data_buffer_size(buf);
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open input %s: %s\n", path, strerror(errno));
        return -1;
    }
    size_t rd = fread(addr, 1, sz, fp);
    fclose(fp);
    if (rd != sz) {
        fprintf(stderr, "ERROR: input %s size mismatch: got %zu, expected %zu (slot %zu)\n",
                path, rd, sz, idx);
        return -1;
    }
    svp_acl_rt_mem_flush(addr, sz);
    return 0;
}

static void flush_all_inputs(resident_om_t *m)
{
    for (size_t i = 0; i < m->total_inputs; i++) {
        svp_acl_data_buffer *buf = svp_acl_mdl_get_dataset_buffer(m->inputs, i);
        svp_acl_rt_mem_flush(svp_acl_get_data_buffer_addr(buf),
                             svp_acl_get_data_buffer_size(buf));
    }
}

static int exec_om(resident_om_t *m)
{
    svp_acl_error ret = svp_acl_mdl_execute(m->model_id, m->inputs, m->outputs);
    if (ret != SVP_ACL_SUCCESS) {
        fprintf(stderr, "ERROR: svp_acl_mdl_execute(%s) ret=%d\n", m->path, ret);
        return -1;
    }
    return 0;
}

static int save_output0(resident_om_t *m, const char *path)
{
    svp_acl_data_buffer *buf = svp_acl_mdl_get_dataset_buffer(m->outputs, 0);
    void *addr = svp_acl_get_data_buffer_addr(buf);
    size_t sz = svp_acl_get_data_buffer_size(buf);
    svp_acl_rt_mem_invalidate(addr, sz);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t wr = fwrite(addr, 1, sz, fp);
    fclose(fp);
    return wr == sz ? 0 : -1;
}

static int read_exact(FILE *fp, void *buf, size_t n)
{
    if (n == 0) return 0;
    return fread(buf, 1, n, fp) == n ? 0 : -1;
}

static int write_exact(FILE *fp, const void *buf, size_t n)
{
    if (n == 0) return 0;
    return fwrite(buf, 1, n, fp) == n ? 0 : -1;
}

/*
 * Persistent binary stdin/stdout RPC mode (--serve).
 * Keeps up to 3 models (0=encoder, 1=actor, 2=predictor) resident in NPU DDR
 * for live closed-loop control with per-call hardware timing and name-bound I/O.
 */
static int serve_loop(resident_om_t *enc, resident_om_t *act, resident_om_t *pred, FILE *rpc_out)
{
    resident_om_t *slots[3] = {enc, act, pred};
    uint32_t last_slot = 0xFFFFFFFFu;

    for (;;) {
        uint32_t hdr[3] = {0, 0, 0}; /* slot, req_flags, n_inputs */
        if (fread(hdr, sizeof(uint32_t), 3, stdin) != 3) {
            return feof(stdin) ? 0 : -1;
        }
        uint32_t slot = hdr[0];
        uint32_t req_flags = hdr[1];
        uint32_t n_inputs = hdr[2];
        if (slot == 0xFFFFFFFFu) {
            return 0;
        }

        uint32_t status = 0;
        double hw_ms = 0.0;
        uint32_t out_len = 0;
        void *out_addr = NULL;

        if (slot >= 3 || !slots[slot] || !slots[slot]->loaded) {
            fprintf(stderr, "ERROR: --serve invalid or unloaded slot %u\n", slot);
            return -1;
        }
        resident_om_t *m = slots[slot];

        for (uint32_t i = 0; i < n_inputs; i++) {
            uint32_t name_len = 0;
            if (read_exact(stdin, &name_len, sizeof(name_len)) != 0 || name_len == 0 || name_len >= 256) {
                fprintf(stderr, "ERROR: --serve bad input name_len %u\n", name_len);
                return -1;
            }
            char name_buf[256];
            if (read_exact(stdin, name_buf, name_len) != 0) return -1;
            name_buf[name_len] = '\0';

            uint32_t data_len = 0;
            if (read_exact(stdin, &data_len, sizeof(data_len)) != 0) return -1;

            size_t idx = 0;
            svp_acl_error ret = svp_acl_mdl_get_input_index_by_name(m->desc, name_buf, &idx);
            if (ret != SVP_ACL_SUCCESS || idx >= m->user_inputs) {
                fprintf(stderr, "ERROR: --serve input '%s' not found in %s (ret=%d)\n",
                        name_buf, m->path, ret);
                return -1;
            }
            svp_acl_data_buffer *buf = svp_acl_mdl_get_dataset_buffer(m->inputs, idx);
            void *addr = svp_acl_get_data_buffer_addr(buf);
            size_t sz = svp_acl_get_data_buffer_size(buf);
            if ((size_t)data_len != sz) {
                fprintf(stderr, "ERROR: --serve input '%s' size mismatch got %u expected %zu\n",
                        name_buf, data_len, sz);
                return -1;
            }
            if (read_exact(stdin, addr, sz) != 0) return -1;
            svp_acl_rt_mem_flush(addr, sz);
        }

        /* Optional settle pass on model switch (bit 0) or unconditional (bit 1) */
        int do_settle = ((req_flags & 1u) && (last_slot != slot)) || ((req_flags & 2u) != 0);
        if (do_settle) {
            if (exec_om(m) != 0) {
                status = 1;
            }
        }
        if (status == 0) {
            double t0 = now_ms();
            if (exec_om(m) != 0) {
                status = 2;
            } else {
                hw_ms = now_ms() - t0;
                svp_acl_data_buffer *obuf = svp_acl_mdl_get_dataset_buffer(m->outputs, 0);
                out_addr = svp_acl_get_data_buffer_addr(obuf);
                size_t osz = svp_acl_get_data_buffer_size(obuf);
                svp_acl_rt_mem_invalidate(out_addr, osz);
                out_len = (uint32_t)osz;
                last_slot = slot;
            }
        }

        if (write_exact(rpc_out, &status, sizeof(status)) != 0) return -1;
        if (write_exact(rpc_out, &hw_ms, sizeof(hw_ms)) != 0) return -1;
        if (write_exact(rpc_out, &out_len, sizeof(out_len)) != 0) return -1;
        if (out_len > 0 && write_exact(rpc_out, out_addr, out_len) != 0) return -1;
        fflush(rpc_out);
    }
}

static void print_stats_json(FILE *fp, const char *name, double *samples, size_t n)
{
    double *tmp = (double *)malloc(n * sizeof(double));
    memcpy(tmp, samples, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_double);
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += tmp[i];
    double mean = sum / (double)n;
    double p50 = percentile(tmp, n, 0.50);
    double p95 = percentile(tmp, n, 0.95);
    fprintf(fp,
        "\"%s\": {\"count\": %zu, \"mean_ms\": %.4f, \"p50_ms\": %.4f, "
        "\"p95_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"hz_p50\": %.2f}",
        name, n, mean, p50, p95, tmp[0], tmp[n - 1], p50 > 0.0 ? 1000.0 / p50 : 0.0);
    free(tmp);
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage:\n"
        "  %s --inspect --encoder-om MODEL.om\n"
        "  %s --single --encoder-om MODEL.om [--enc-in [NAME=]FILE ...] --enc-out FILE\n"
        "  %s --encoder-om ENC.om [--actor-om ACT.om] [--predictor-om PRED.om]\n"
        "     [--enc-in [NAME=]FILE ...] [--act-in [NAME=]FILE ...] [--pred-in [NAME=]FILE ...]\n"
        "     [--enc-out FILE] [--act-out FILE] [--pred-out FILE]\n"
        "     [--warmup N] [--repeat N] [--horizon H] [--acl-config PATH] [--json-out PATH]\n",
        prog, prog, prog);
}

int main(int argc, char **argv)
{
    const char *enc_om = NULL, *act_om = NULL, *pred_om = NULL;
    const char *enc_ins[MAX_USER_INPUTS] = {0};
    size_t enc_in_cnt = 0;
    const char *act_ins[MAX_USER_INPUTS] = {0};
    size_t act_in_cnt = 0;
    const char *pred_ins[MAX_USER_INPUTS] = {0};
    size_t pred_in_cnt = 0;
    const char *enc_out = NULL, *act_out = NULL, *pred_out = NULL;
    const char *acl_config = NULL, *json_out = NULL;
    size_t warmup = 5, repeat = 50, horizon = 5;
    int device_id = 0, inspect_only = 0, single_mode = 0, serve_mode = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--inspect") == 0) inspect_only = 1;
        else if (strcmp(argv[i], "--single") == 0) single_mode = 1;
        else if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
        else if (strcmp(argv[i], "--encoder-om") == 0 && i + 1 < argc) enc_om = argv[++i];
        else if (strcmp(argv[i], "--actor-om") == 0 && i + 1 < argc) act_om = argv[++i];
        else if (strcmp(argv[i], "--predictor-om") == 0 && i + 1 < argc) pred_om = argv[++i];
        else if (strcmp(argv[i], "--enc-in") == 0 && i + 1 < argc && enc_in_cnt < MAX_USER_INPUTS)
            enc_ins[enc_in_cnt++] = argv[++i];
        else if (strcmp(argv[i], "--act-in") == 0 && i + 1 < argc && act_in_cnt < MAX_USER_INPUTS)
            act_ins[act_in_cnt++] = argv[++i];
        else if (strcmp(argv[i], "--pred-in") == 0 && i + 1 < argc && pred_in_cnt < MAX_USER_INPUTS)
            pred_ins[pred_in_cnt++] = argv[++i];
        else if (strcmp(argv[i], "--enc-out") == 0 && i + 1 < argc) enc_out = argv[++i];
        else if (strcmp(argv[i], "--act-out") == 0 && i + 1 < argc) act_out = argv[++i];
        else if (strcmp(argv[i], "--pred-out") == 0 && i + 1 < argc) pred_out = argv[++i];
        else if (strcmp(argv[i], "--acl-config") == 0 && i + 1 < argc) acl_config = argv[++i];
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--horizon") == 0 && i + 1 < argc) horizon = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device_id = atoi(argv[++i]);
        else { usage(argv[0]); return 2; }
    }
    if (!enc_om || (!inspect_only && !single_mode && !serve_mode && repeat == 0)) {
        usage(argv[0]);
        return 2;
    }

    FILE *rpc_out = NULL;
    if (serve_mode) {
        /* Isolate binary RPC stream from any library printf() banners on fd 1 */
        int rpc_fd = dup(STDOUT_FILENO);
        if (rpc_fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            fprintf(stderr, "ERROR: failed to isolate --serve stdout fd\n");
            return 1;
        }
        rpc_out = fdopen(rpc_fd, "wb");
        if (!rpc_out) {
            fprintf(stderr, "ERROR: fdopen(rpc_fd) failed\n");
            return 1;
        }
    }

    svp_acl_error ret = svp_acl_init(acl_config);
    if (ret != SVP_ACL_SUCCESS) {
        fprintf(stderr, "ERROR: svp_acl_init ret=%d\n", ret);
        return 1;
    }
    ret = svp_acl_rt_set_device(device_id);
    if (ret != SVP_ACL_SUCCESS) {
        fprintf(stderr, "ERROR: svp_acl_rt_set_device(%d) ret=%d\n", device_id, ret);
        svp_acl_finalize();
        return 1;
    }

    resident_om_t enc = {0}, act = {0}, pred = {0};
    int rc = 1;
    if (load_resident_om(&enc, enc_om) != 0) goto cleanup;

    if (inspect_only) {
        print_desc_json(&enc);
        rc = 0;
        goto cleanup;
    }

    if (single_mode) {
        for (size_t i = 0; i < enc_in_cnt; i++) {
            if (load_input_spec(&enc, i, enc_ins[i]) != 0) goto cleanup;
        }
        flush_all_inputs(&enc);
        if (exec_om(&enc) != 0) goto cleanup;
        if (enc_out && save_output0(&enc, enc_out) != 0) goto cleanup;
        rc = 0;
        goto cleanup;
    }

    if (act_om && load_resident_om(&act, act_om) != 0) goto cleanup;
    if (pred_om && load_resident_om(&pred, pred_om) != 0) goto cleanup;

    if (serve_mode) {
        rc = (serve_loop(&enc, &act, &pred, rpc_out) == 0) ? 0 : 1;
        goto cleanup;
    }

    for (size_t i = 0; i < enc_in_cnt; i++) {
        if (load_input_spec(&enc, i, enc_ins[i]) != 0) goto cleanup;
    }
    for (size_t i = 0; i < act_in_cnt; i++) {
        if (act.loaded && load_input_spec(&act, i, act_ins[i]) != 0) goto cleanup;
    }
    for (size_t i = 0; i < pred_in_cnt; i++) {
        if (pred.loaded && load_input_spec(&pred, i, pred_ins[i]) != 0) goto cleanup;
    }

    /* Warmup */
    for (size_t w = 0; w < warmup; w++) {
        if (exec_om(&enc) != 0) goto cleanup;
        if (act.loaded && exec_om(&act) != 0) goto cleanup;
        if (pred.loaded && exec_om(&pred) != 0) goto cleanup;
    }

    /* Deterministic verification dump arm (separate from timing arm) */
    if (enc_out) {
        for (size_t i = 0; i < enc_in_cnt; i++) load_input_spec(&enc, i, enc_ins[i]);
        if (exec_om(&enc) != 0 || save_output0(&enc, enc_out) != 0) goto cleanup;
    }
    if (act_out && act.loaded) {
        for (size_t i = 0; i < act_in_cnt; i++) load_input_spec(&act, i, act_ins[i]);
        if (exec_om(&act) != 0 || save_output0(&act, act_out) != 0) goto cleanup;
    }
    if (pred_out && pred.loaded) {
        for (size_t i = 0; i < pred_in_cnt; i++) load_input_spec(&pred, i, pred_ins[i]);
        if (exec_om(&pred) != 0 || save_output0(&pred, pred_out) != 0) goto cleanup;
    }

    /* Pure timing arm */
    double *t_enc = (double *)calloc(repeat, sizeof(double));
    double *t_act = (double *)calloc(repeat, sizeof(double));
    double *t_pred = (double *)calloc(repeat, sizeof(double));
    double *t_h1 = (double *)calloc(repeat, sizeof(double));
    double *t_hN = (double *)calloc(repeat, sizeof(double));

    flush_all_inputs(&enc);
    if (act.loaded) flush_all_inputs(&act);
    if (pred.loaded) flush_all_inputs(&pred);

    for (size_t r = 0; r < repeat; r++) {
        double a = now_ms();
        if (exec_om(&enc) != 0) goto timing_err;
        double b = now_ms();
        t_enc[r] = b - a;

        if (act.loaded) {
            double c = now_ms();
            if (exec_om(&act) != 0) goto timing_err;
            double d = now_ms();
            t_act[r] = d - c;
            t_h1[r] = t_enc[r] + t_act[r];
        } else {
            t_h1[r] = t_enc[r];
        }

        if (pred.loaded) {
            double e = now_ms();
            if (exec_om(&pred) != 0) goto timing_err;
            double f = now_ms();
            t_pred[r] = f - e;
            t_hN[r] = t_enc[r] + (double)horizon * t_act[r]
                      + (double)(horizon > 1 ? horizon - 1 : 0) * t_pred[r];
        } else {
            t_hN[r] = t_h1[r];
        }
    }

    FILE *out = stdout;
    if (json_out) {
        out = fopen(json_out, "w");
        if (!out) out = stdout;
    }
    fprintf(out, "{\n  \"schema\": \"intact_zero.hi3403_board_benchmark.v1\",\n");
    fprintf(out, "  \"warmup\": %zu, \"repeat\": %zu, \"horizon\": %zu,\n", warmup, repeat, horizon);
    fprintf(out, "  \"encoder_om\": \"%s\", \"encoder_bytes\": %zu,\n", enc_om, enc.model_size);
    if (act_om) fprintf(out, "  \"actor_om\": \"%s\", \"actor_bytes\": %zu,\n", act_om, act.model_size);
    if (pred_om) fprintf(out, "  \"predictor_om\": \"%s\", \"predictor_bytes\": %zu,\n", pred_om, pred.model_size);
    fprintf(out, "  \"timing\": {\n    ");
    print_stats_json(out, "encoder", t_enc, repeat);
    if (act.loaded) {
        fprintf(out, ",\n    ");
        print_stats_json(out, "actor", t_act, repeat);
        fprintf(out, ",\n    ");
        print_stats_json(out, "direct_h1_loop", t_h1, repeat);
    }
    if (pred.loaded) {
        fprintf(out, ",\n    ");
        print_stats_json(out, "predictor_step", t_pred, repeat);
        fprintf(out, ",\n    ");
        print_stats_json(out, "direct_hN_rollout", t_hN, repeat);
    }
    fprintf(out, "\n  }\n}\n");
    if (out != stdout) {
        fclose(out);
        printf("Benchmark JSON written -> %s\n", json_out);
    }
    rc = 0;

timing_err:
    free(t_enc);
    free(t_act);
    free(t_pred);
    free(t_h1);
    free(t_hN);
cleanup:
    unload_resident_om(&pred);
    unload_resident_om(&act);
    unload_resident_om(&enc);
    svp_acl_rt_reset_device(device_id);
    svp_acl_finalize();
    return rc;
}
