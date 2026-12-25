#include "llama-moe-host.h"
#include "ggml-backend-impl.h"
#include "ggml-hexagon/htp-repack.h"

#include <stdexcept>

namespace llama_moe_host {

// 加载器按缓冲区类型名划分 GGML 上下文，独立名称使槽位不会被纳入只读 mmap。
ggml_backend_buffer_type_t buffer_type() {
    static auto type = [] {
        auto host = *ggml_backend_cpu_buffer_type();
        // 只改变标识，分配、对齐和读写行为完整复用 CPU 实现。
        host.iface.get_name = [](ggml_backend_buffer_type_t) { return "CPU_Expert_Slots"; };
        return host;
    }();
    return &type;
}

// 与离线打包器的行宽和 32 行对齐规则保持一致，拒绝无法安全解包的形状。
size_t matrix_bytes(const ggml_tensor * tensor, bool compact) {
    const auto type = tensor->type;
    const int64_t k = tensor->ne[0], n = tensor->ne[1];
    if (!htp_is_tiled_weight_type(type) || !ggml_is_contiguous(tensor) ||
        k <= 0 || k > UINT32_MAX - 128 || n <= 0 || n > UINT32_MAX - 31 ||
        k % ggml_blck_size(type) != 0) {
        throw std::runtime_error("unsupported host expert type or dimensions");
    }
    const size_t padded_n = (n + 31) / 32 * 32;
    // 紧凑格式只改变 Q3_K 矩阵，同层的其他量化类型仍按普通分块处理。
    if (compact) {
        if (type != GGML_TYPE_Q3_K) throw std::runtime_error("invalid compact expert type");
        const size_t slab = htp_q3k_compact_slab_size(static_cast<uint32_t>(k));
        if (!slab || slab > SIZE_MAX / (padded_n / 32)) throw std::runtime_error("invalid Q3_K slab size");
        return slab * (padded_n / 32);
    }
    const int64_t tile = ggml_is_quantized(type) ? htp_tensor_get_tile_k(type) : 32;
    if (tile <= 0 || (ggml_is_quantized(type) && k % tile)) {
        throw std::runtime_error("invalid tiled expert alignment");
    }
    const size_t row = htp_tiled_row_size(type, (k + tile - 1) / tile * tile);
    if (!row || row > SIZE_MAX / padded_n) throw std::runtime_error("invalid tiled expert size");
    return row * padded_n;
}

// 解包器根据源张量的逻辑形状反排磁盘分块。只给它当前专家，避免跨槽位写入。
void unpack(const void * packed, ggml_tensor * target, int32_t slot, bool compact) {
    if (slot < 0 || slot >= target->ne[2] || !target->data || !target->buffer ||
        ggml_backend_buffer_get_type(target->buffer) != buffer_type()) {
        throw std::runtime_error("invalid writable host expert slot");
    }
    ggml_tensor source = *target;
    source.data = const_cast<void *>(packed);
    source.ne[2] = source.ne[3] = 1;
    source.nb[3] = source.nb[2];
    auto * dest = static_cast<uint8_t *>(target->data) + slot * target->nb[2];
    if (compact) {
        htp_unpack_q3k_compact(dest, &source, 0, source.nb[2]);
    } else {
        htp_unpack_tensor_tiled(dest, &source, 0, source.nb[2]);
    }
}

} // namespace llama_moe_host
