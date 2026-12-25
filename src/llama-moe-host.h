#pragma once

#include "ggml-backend.h"

namespace llama_moe_host {

// 单独分配可写槽位，稠密参数仍可使用 GGUF 的文件映射。
ggml_backend_buffer_type_t buffer_type();

// 根据打包器的对齐规则计算一个专家的单个矩阵在磁盘上的字节数。
size_t matrix_bytes(const ggml_tensor * tensor, bool compact);

// 还原一个专家矩阵，写入主机共享槽位中对应的一段。
void unpack(const void * packed, ggml_tensor * target, int32_t slot, bool compact);

} // namespace llama_moe_host
