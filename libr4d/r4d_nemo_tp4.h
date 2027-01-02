/* Included by r4d_ernie_dsa.hip after its standard DSA entry points. The rank-local
 * score and top-k calls use those same implementations. The additional kernels
 * only remap cyclic or contiguous key coordinates and assemble the exact global candidates.
 * A local key j on rank r is token 4*j+r. The ordering is monotone, so discarding
 * any key behind 2048 better local keys, including lower-ID ties, is safe. */
#ifndef R4D_NEMO_TP4_H
#define R4D_NEMO_TP4_H

namespace nemo_tp4 {
constexpr int kRanks = 4;
constexpr int kK = 2048;
constexpr int kCtx = 524288;
constexpr int kPage = 16;
constexpr int kLocalPage = kPage / kRanks;
constexpr int kBytes = 132;

// The ABI pages by logical tokens. The existing fused store and WMMA score
// kernels see the same page as four packed 132-byte rows, with no data copy.
static bool local_index(RadTensor& t) {
    if (!is_u8(&t) || t.rank != 4 || t.shape[0] < 1 || t.shape[1] != 1 ||
        t.shape[2] != kPage || t.shape[3] != kBytes / kRanks || t.stride[3] != 1 ||
        t.stride[2] != kBytes / kRanks || t.stride[0] < kLocalPage * kBytes ||
        (t.stride[0] & 3) || ((uintptr_t)t.data & 3)) return false;
    t.shape[2] = kLocalPage;
    t.shape[3] = kBytes;
    t.stride[2] = kBytes;
    return true;
}

static bool i32_vector(const RadTensor& t, long n) {
    return is_i32(&t) && t.rank == 1 && t.shape[0] == n && t.stride[0] == 1;
}

static bool packed_pairs(const RadTensor& t, long rows) {
    return is_f32(&t) && t.rank == 2 && t.shape[0] == rows && t.shape[1] == 2*kK &&
           t.stride[0] == 2*kK && t.stride[1] == 1;
}

__global__ void map_slots(const int32_t* slots, int32_t* local, int rows, int rank) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows) return;
    const int slot = slots[i];
    local[i] = slot >= 0 && slot % kRanks == rank ? slot / kRanks : -1;
}

// A compacted causal prefix can be empty, e.g. token zero on rank three.
// Keep the original table for the physical key reads. The selector receives
// an identity table with the same holes so it returns *logical* local IDs.
__global__ void map_queries(const int32_t* pos, int32_t* local, int rows, int rank,
                            const int32_t* bt, long pitch, int32_t* logical, long out_pitch,
                            int pages, int seqs, int page_size) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < rows) {
        const int p = pos[i];
        if (page_size == kLocalPage) {
            local[i] = p >= rank ? (p - rank) / kRanks : -1;
        } else {
            const int cols = pages * kPage;
            const int start = rank * cols;
            local[i] = p < start ? -1 : (p - start < cols ? p - start : cols - 1);
        }
    }
    if (i < pages * seqs) {
        const int page = i % pages;
        const int seq = i / pages;
        logical[seq * out_pitch + page] = bt[seq * pitch + page] >= 0 ? page : -1;
    }
}

__global__ void pack(const float* scores, const int32_t* lengths, float* pairs, int cols, int start, int step) {
    const int row = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    float* pair = pairs + (long)row * 2*kK;
    const int id = i < lengths[row] ? __float_as_int(pair[i]) : -1;
    // IDs <= 524287 have an exact float representation (f32 exact up to 2^24), including over an F32 wire.
    const bool valid = id >= 0 && id < cols;
    pair[i] = valid ? float(start + step * id) : -1.0f;
    pair[i + kK] = valid ? scores[(long)row * cols + id] : 0.0f;
}

__global__ void clear_plane(float* out, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = __uint_as_float(0xff800000u); // nonfinite, ignored by dsa_key_from_f32
}

__global__ void scatter(const float* gathered, float* out, int rows, int cols) {
    const int row = (int)blockIdx.y, rank = (int)blockIdx.z;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const float* p = gathered + (long)(rank * rows + row) * 2*kK;
    if (p[i] >= 0.0f && p[i] < (float)cols)
        out[(long)row * cols + (int)p[i]] = p[i + kK];
}
} // namespace nemo_tp4

extern "C" int r4d_rad_nemo_tp4_index_store(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 9) return R4D_NO(RAD_E_INVAL);
    const int rank = (int)r4d_geti_or(a, "stripe", -1);
    const RadTensor& sm = a->t[2];
    const RadTensor& local = a->t[8];
    const long rows = sm.shape[0];
    if (!sm.data || !local.data || rows < 1 || rows > 65535 ||
        !i32_vector(sm, rows) || !i32_vector(local, rows) || rank < 0 || rank >= kRanks ||
        a->world_size != kRanks || a->rank != rank || r4d_geti_or(a, "M", 0) < rows || r4d_geti_or(a, "block_size", 0) != kPage)
        return R4D_NO(RAD_E_SHAPE);
    RadTensor args[8];
    std::copy_n(a->t, 8, args);
    if (!local_index(args[3])) return R4D_NO(RAD_E_SHAPE);
    const int rc = R4D_EMIT(s, nemo_tp4::map_slots, dim3((rows + 255) / 256), dim3(256), 0,
                            (const int32_t*)sm.data, (int32_t*)local.data, (int)rows, rank);
    if (rc != RAD_OK) return rc;
    // dsa_index_store_fused_body casts every gate before skipping negative slots.
    args[2] = local;
    const RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", 128), RAD_INT("block_size", kLocalPage),
                           RAD_F64("eps", r4d_getf(a, "eps", 1e-6)) };
    RadArgs copy = *a;
    copy.t = args; copy.n_t = 8; copy.p = p; copy.n_p = 4;
    return r4d_rad_dsa_index_store(&copy, s);
}

// Cyclic mode reads a packed 4-token page. Contiguous mode narrows the
// existing replicated table to this rank's quarter, retaining the row pitch.
static int nemo_local_candidates(const RadArgs* a, RadStream s, bool contiguous) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 12) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 12; ++i) if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const RadTensor* t = a->t;
    const auto &bt = t[4], &pos = t[5], &scores = t[7], &pairs = t[8],
               &local = t[9], &length = t[10], &logical = t[11];
    const int rank = (int)r4d_geti_or(a, "stripe", -1);
    const long rows = pos.shape[0], seqs = bt.shape[0], total = bt.shape[1];
    if (total < 1 || total > kCtx/kPage || (contiguous && (total % kRanks || rows > 16)) ||
        a->world_size != kRanks || a->rank != rank) return R4D_NO(RAD_E_SHAPE);
    const long pages = contiguous ? total / kRanks : total;
    const int bs = contiguous ? kPage : kLocalPage;
    const int cols = (int)pages * bs;
    if (rank < 0 || rank >= kRanks || rows < 1 || rows > 256 || rows > r4d_geti_or(a, "M", 0) ||
        seqs < 1 || seqs > 65535 ||
        !i32_vector(pos, rows) || !i32_vector(local, rows) || !i32_vector(length, rows) ||
        !packed_pairs(pairs, rows) || !is_f32(&scores) || scores.rank != 1 ||
        scores.shape[0] != rows * cols || scores.stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    for (const RadTensor* table : { &bt, &logical })
        if (!is_i32(table) || table->rank != 2 || table->shape[0] != seqs ||
            table->shape[1] != (table == &bt ? total : pages) ||
            table->stride[1] != 1 || table->stride[0] < table->shape[1])
            return R4D_NO(RAD_E_SHAPE);
    RadTensor q[] = { t[0], t[1], t[2], t[3], bt, local, t[6], scores };
    if (contiguous) {
        q[4].data = (int32_t*)bt.data + rank * pages;
        q[4].shape[1] = pages;
    } else if (!local_index(q[3])) return R4D_NO(RAD_E_SHAPE);
    int rc = R4D_EMIT(s, nemo_tp4::map_queries, dim3((std::max(rows, pages * seqs) + 255) / 256),
                      dim3(256), 0, (const int32_t*)pos.data, (int32_t*)local.data, (int)rows,
                      rank, (const int32_t*)q[4].data, (long)bt.stride[0], (int32_t*)logical.data,
                      (long)logical.stride[0], (int)pages, (int)seqs, bs);
    if (rc != RAD_OK) return rc;
    /* Indexer heads: 4 (Nano) on the packed h4 kernel, 8 (Flash-422B) on the generic
     * score -- its unpacked score8 path at rows < 64 (decode/verify) and score8_reg /
     * tiled at rows >= 64, the same kernels the non-distributed Flash path uses, so the
     * scores (norm 1/sqrt(heads*128)) are exact. The selector below is head-agnostic. */
    int heads = (int)r4d_geti_or(a, "heads", 0);
    if (heads == 0 && t[2].rank == 2) heads = (int)t[2].shape[1];
    if (heads != 4 && heads != 8) return R4D_NO(RAD_E_SHAPE);
    const RadParam score_p[] = { RAD_INT("M", rows), RAD_INT("n", 128), RAD_INT("heads", heads),
        RAD_INT("window", 0), RAD_INT("block_size", bs), RAD_INT("seqs", seqs),
        RAD_STR("dtype", "fp8_e4m3") };
    RadArgs copy = *a;
    copy.t = q; copy.n_t = 8; copy.p = score_p; copy.n_p = 7;
    rc = heads == 4 ? r4d_rad_dsa_token_score_h4(&copy, s) : r4d_rad_dsa_token_score(&copy, s);
    if (rc != RAD_OK) return rc;

    // Use the first half of each pair row as the selector's temporary I32 slot list.
    RadTensor sel[] = { scores, logical, local, t[6], pairs, length };
    sel[4].dtype = RAD_I32;
    sel[4].shape[1] = kK;
    const RadParam sel_p[] = { RAD_INT("M", rows), RAD_INT("topk", kK), RAD_INT("window", 0),
        RAD_INT("block_size", bs), RAD_INT("seqs", seqs) };
    copy.t = sel; copy.n_t = 6; copy.p = sel_p; copy.n_p = 5;
    rc = r4d_rad_dsa_token_select_nemo(&copy, s);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, nemo_tp4::pack, dim3(kK / 256, (unsigned)rows), dim3(256), 0,
                    (const float*)scores.data, (const int32_t*)length.data, (float*)pairs.data,
                    cols, contiguous ? rank * cols : rank, contiguous ? 1 : kRanks);
}

extern "C" int r4d_rad_nemo_tp4_candidates(const RadArgs* a, RadStream s) {
    return nemo_local_candidates(a, s, false);
}

extern "C" int r4d_rad_nemo_tp4_key_candidates(const RadArgs* a, RadStream s) {
    return nemo_local_candidates(a, s, true);
}

extern "C" int r4d_rad_nemo_tp4_key_merge(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 6) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 6; ++i) if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const auto &pairs = a->t[0], &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
               &slots = a->t[4], &length = a->t[5];
    const long rows = pos.shape[0], seqs = bt.shape[0], pages = bt.shape[1];
    if (a->world_size != kRanks || a->rank < 0 || a->rank >= kRanks ||
        rows < 1 || rows > 16 || rows > r4d_geti_or(a, "M", 0) || !packed_pairs(pairs, rows*kRanks) ||
        seqs < 1 || seqs > 65535 || pages < 1 || pages > kCtx/kPage || pages % kRanks ||
        !is_i32(&bt) || bt.rank != 2 || bt.stride[1] != 1 || bt.stride[0] < pages ||
        !i32_vector(pos, rows) || !i32_vector(cu, seqs + 1) || !i32_vector(length, rows) ||
        !is_i32(&slots) || slots.rank != 2 || slots.shape[0] != rows || slots.shape[1] != kK ||
        slots.stride[0] != kK || slots.stride[1] != 1) return R4D_NO(RAD_E_SHAPE);
    constexpr int n = kRanks * kK;
    return R4D_EMIT(s, dsa_token_select_kernel<true>, dim3((unsigned)rows), dim3(kSelThreads),
                    n * sizeof(uint32_t), (const float*)pairs.data, (const int32_t*)bt.data,
                    (const int32_t*)pos.data, (const int32_t*)cu.data, (int32_t*)slots.data,
                    (int32_t*)length.data, (int)rows, (int)pages, kPage, kK, 0, (int)seqs, n,
                    (long)pairs.stride[0], (long)bt.stride[0], 1L, (long)slots.stride[0], 1L, 1L, 1L, n);
}

extern "C" int r4d_rad_nemo_tp4_merge_plane(const RadArgs* a, RadStream s) {
    using namespace nemo_tp4;
    if (!a || !a->t || a->n_t != 2 || !a->t[0].data || !a->t[1].data) return R4D_NO(RAD_E_INVAL);
    const auto &pairs = a->t[0], &out = a->t[1];
    const long rows = pairs.shape[0] / kRanks;
    const long n = out.shape[0];
    if (a->world_size != kRanks || a->rank < 0 || a->rank >= kRanks ||
        rows < 1 || rows > 256 || rows > r4d_geti_or(a, "M", 0) || !packed_pairs(pairs, rows*kRanks) ||
        !is_f32(&out) || out.rank != 1 || out.stride[0] != 1 || n <= 0 ||
        n > kCtx*rows || n % (rows * kPage)) return R4D_NO(RAD_E_SHAPE);
    const int rc = R4D_EMIT(s, nemo_tp4::clear_plane, dim3((n + 255) / 256), dim3(256), 0,
                            (float*)out.data, (int)n);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, nemo_tp4::scatter, dim3(kK / 256, (unsigned)rows, kRanks), dim3(256), 0,
                    (const float*)pairs.data, (float*)out.data, (int)rows, (int)(n / rows));
}
#endif
