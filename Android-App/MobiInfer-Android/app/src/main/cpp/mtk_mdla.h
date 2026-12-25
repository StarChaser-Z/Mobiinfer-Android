#pragma once

#include "ggml-backend-impl.h"

#include <atomic>
#include <string>

namespace mobiinfer {

// 仅由当前语言模型持有，避免把可选的联发科设备注册到视觉、语音等其他推理上下文。
struct MdlaDevice {
    ggml_backend_device device{};
    std::atomic<uint64_t> completed{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> decoded{0};
    bool allow_decode = false;

    // 仅在固件提供可定向执行的 MDLA 时返回设备，调用前必须先释放上一个模型。
    ggml_backend_dev_t prepare();

    // 只统计完整的矩阵运算，不把设备枚举或图编译当成 NPU 执行成功。
    std::string description() const;
};

} // namespace mobiinfer
