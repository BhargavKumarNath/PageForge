// FlashAttention's own kernels for decoding from a paged KV cache, unchanged, behind names that CuPy can look up.
// The template arguments are the ones that its run_mha_fwd_splitkv_dispatch picks when mha_fwd_kvcache is called with
// a block table, new keys and values, and one query token. build.py compiles this file.
#include "flash.h"
#include "flash_fwd_kernel.h"

using flash::Flash_fwd_params;

template <int HEAD_DIM>
using Traits = Flash_fwd_kernel_traits<HEAD_DIM, 64, (HEAD_DIM <= 64 ? 256 : 128), 4, false, false, cutlass::bfloat16_t>;

#define DECODE(HEAD_DIM, COMBINE_M)                                                                                   \
    extern "C" __global__ void decode_##HEAD_DIM(__grid_constant__ const Flash_fwd_params params) {                   \
        flash::compute_attn_splitkv<Traits<HEAD_DIM>, false, false, false, false, true, false, false, true>(params);  \
    }                                                                                                                 \
    extern "C" __global__ void decode_split_##HEAD_DIM(__grid_constant__ const Flash_fwd_params params) {             \
        flash::compute_attn_splitkv<Traits<HEAD_DIM>, false, false, false, false, true, false, true, true>(params);   \
    }                                                                                                                 \
    COMBINE(HEAD_DIM, COMBINE_M, 1)                                                                                   \
    COMBINE(HEAD_DIM, COMBINE_M, 2)                                                                                   \
    COMBINE(HEAD_DIM, COMBINE_M, 3)                                                                                   \
    COMBINE(HEAD_DIM, COMBINE_M, 4)

#define COMBINE(HEAD_DIM, COMBINE_M, LOG_SPLITS)                                                                      \
    extern "C" __global__ void combine_##HEAD_DIM##_##LOG_SPLITS(__grid_constant__ const Flash_fwd_params params) {   \
        flash::combine_attn_seqk_parallel<Traits<HEAD_DIM>, COMBINE_M, LOG_SPLITS, true>(params);                     \
    }

DECODE(64, 8)
DECODE(128, 4)

// Read back by build.py, which runs on the host: where each field is, and what each kernel needs.
#include <cstddef>
#include <cstdio>
#define FIELD(name) printf("%s\"%s\": %zu", sep, #name, offsetof(Flash_fwd_params, name)), sep = ", ";

int main() {
    const char* sep = "";
    printf("{\"offsets\": {");
    FIELD(q_ptr) FIELD(k_ptr) FIELD(v_ptr) FIELD(q_batch_stride) FIELD(k_batch_stride) FIELD(v_batch_stride)
    FIELD(q_row_stride) FIELD(k_row_stride) FIELD(v_row_stride) FIELD(q_head_stride) FIELD(k_head_stride)
    FIELD(v_head_stride) FIELD(h) FIELD(h_k) FIELD(h_h_k_ratio) FIELD(o_ptr) FIELD(oaccum_ptr) FIELD(o_batch_stride)
    FIELD(o_row_stride) FIELD(o_head_stride) FIELD(softmax_lse_ptr) FIELD(softmax_lseaccum_ptr) FIELD(b)
    FIELD(seqlen_q) FIELD(seqlen_k) FIELD(seqlen_knew) FIELD(d) FIELD(seqlen_q_rounded) FIELD(seqlen_k_rounded)
    FIELD(d_rounded) FIELD(scale_softmax) FIELD(scale_softmax_log2) FIELD(cu_seqlens_k) FIELD(knew_ptr)
    FIELD(vnew_ptr) FIELD(knew_batch_stride) FIELD(vnew_batch_stride) FIELD(knew_row_stride) FIELD(vnew_row_stride)
    FIELD(knew_head_stride) FIELD(vnew_head_stride) FIELD(block_table) FIELD(block_table_batch_stride)
    FIELD(page_block_size) FIELD(p_dropout) FIELD(p_dropout_in_uint8_t) FIELD(rp_dropout)
    FIELD(scale_softmax_rp_dropout) FIELD(window_size_left) FIELD(window_size_right) FIELD(is_bf16)
    FIELD(num_splits) FIELD(seqlenq_ngroups_swapped)
    printf("}, \"size\": %zu, \"shared_memory\": {\"64\": %zu, \"128\": %zu}, \"threads\": {\"64\": %d, \"128\": %d}}\n",
           sizeof(Flash_fwd_params), size_t(Traits<64>::kSmemSize), size_t(Traits<128>::kSmemSize),
           int(Traits<64>::kNThreads), int(Traits<128>::kNThreads));
}
