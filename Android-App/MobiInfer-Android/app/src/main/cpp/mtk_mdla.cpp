#include "mtk_mdla.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "logging.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace mobiinfer {
namespace {

// NeuronAdapter.h 的公开 C ABI 子集。通过系统库解析，不随 APK 分发厂商 SDK。
struct NeuronDevice;
struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t * dimensions;
    float scale;
    int32_t zeroPoint;
};
constexpr int32_t NEURON_BOOL = 6;
constexpr int32_t NEURON_TENSOR_FLOAT16 = 8;
constexpr int32_t NEURON_BATCH_MATMUL = 102;

struct NeuronApi {
    void * library = nullptr;
    const NeuronDevice * mdla = nullptr;
    int (*Neuron_getDeviceCount)(uint32_t *);
    int (*Neuron_getDevice)(uint32_t, NeuronDevice **);
    int (*NeuronDevice_getName)(const NeuronDevice *, const char **);
    int (*NeuronModel_create)(NeuronModel **);
    void (*NeuronModel_free)(NeuronModel *);
    int (*NeuronModel_addOperand)(NeuronModel *, const NeuronOperandType *);
    int (*NeuronModel_setOperandValue)(NeuronModel *, int32_t, const void *, size_t);
    int (*NeuronModel_addOperation)(NeuronModel *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int (*NeuronModel_identifyInputsAndOutputs)(NeuronModel *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int (*NeuronModel_finish)(NeuronModel *);
    int (*NeuronModel_getSupportedOperationsForDevices)(const NeuronModel *, const NeuronDevice * const *, uint32_t, bool *);
    int (*NeuronCompilation_createForDevices)(NeuronModel *, const NeuronDevice * const *, uint32_t, NeuronCompilation **);
    int (*NeuronCompilation_finish)(NeuronCompilation *);
    void (*NeuronCompilation_free)(NeuronCompilation *);
    int (*NeuronExecution_create)(NeuronCompilation *, NeuronExecution **);
    int (*NeuronExecution_setInput)(NeuronExecution *, int32_t, const NeuronOperandType *, const void *, size_t);
    int (*NeuronExecution_setOutput)(NeuronExecution *, int32_t, const NeuronOperandType *, void *, size_t);
    int (*NeuronExecution_compute)(NeuronExecution *);
    void (*NeuronExecution_free)(NeuronExecution *);

    // 部分固件只开放带版本号的库，必须从同一份库取得所有函数和设备句柄。
    NeuronApi() {
        for (const char * name : {"libneuronusdk_adapter.mtk.so", "libneuronusdk_adapter.8.mtk.so",
                                  "libneuronusdk_adapter.9.mtk.so", "libneuronusdk_adapter.10.mtk.so"}) {
            library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (!library) continue;
            if (bind() && find_mdla()) {
                LOGi("MT6991: MDLA available via %s", name);
                return;
            }
            dlclose(library);
            library = nullptr;
        }
        LOGw("MT6991: no accessible Neuron MDLA device, keeping normal GPU/CPU selection");
    }

    // 适配器在最后一个模型和执行实例销毁后才可卸载。
    ~NeuronApi() {
        if (library) dlclose(library);
    }

    // 不使用会自行回退到其他硬件的通用编译入口，避免把 CPU 或 GPU 误报成 NPU。
    bool bind() {
#define BIND(symbol) do { \
        symbol = reinterpret_cast<decltype(symbol)>(dlsym(library, #symbol)); \
        if (!symbol) { LOGw("Neuron: missing %s", #symbol); return false; } \
    } while (0)
        BIND(Neuron_getDeviceCount);
        BIND(Neuron_getDevice);
        BIND(NeuronDevice_getName);
        BIND(NeuronModel_create);
        BIND(NeuronModel_free);
        BIND(NeuronModel_addOperand);
        BIND(NeuronModel_setOperandValue);
        BIND(NeuronModel_addOperation);
        BIND(NeuronModel_identifyInputsAndOutputs);
        BIND(NeuronModel_finish);
        BIND(NeuronModel_getSupportedOperationsForDevices);
        BIND(NeuronCompilation_createForDevices);
        BIND(NeuronCompilation_finish);
        BIND(NeuronCompilation_free);
        BIND(NeuronExecution_create);
        BIND(NeuronExecution_setInput);
        BIND(NeuronExecution_setOutput);
        BIND(NeuronExecution_compute);
        BIND(NeuronExecution_free);
#undef BIND
        return true;
    }

    // 同一运行时还可能暴露 mtk-gpu 和 mtk-dsp，只接收明确标为 MDLA 的设备。
    bool find_mdla() {
        uint32_t count = 0;
        if (Neuron_getDeviceCount(&count) != 0) return false;
        for (uint32_t i = 0; i < count; ++i) {
            NeuronDevice * candidate = nullptr;
            const char * name = nullptr;
            if (Neuron_getDevice(i, &candidate) == 0 && candidate &&
                NeuronDevice_getName(candidate, &name) == 0 && name &&
                std::strncmp(name, "mtk-mdla", 8) == 0) {
                mdla = candidate;
                return true;
            }
        }
        return false;
    }
};

// 首次启用时才装载驱动，避免其他平台触碰厂商库。
const NeuronApi & neuron() {
    static const NeuronApi api;
    return api;
}

// 保留原始驱动错误码和失败阶段，调用方必须把未完成的节点交还 CPU。
bool succeeded(int code, const char * stage) {
    if (code == 0) return true;
    LOGw("MDLA: %s failed (Neuron rc=%d)", stage, code);
    return false;
}

struct Program {
    const NeuronApi & api = neuron();
    NeuronModel * model = nullptr;
    NeuronCompilation * compilation = nullptr;

    // 按依赖的逆序释放，包括驱动拒绝图时已经创建的部分资源。
    ~Program() {
        if (compilation) api.NeuronCompilation_free(compilation);
        if (model) api.NeuronModel_free(model);
    }

    // GGML 的权重每行对应一个输出通道。把两端都作为运行时输入，同形状的层共用编译结果。
    bool compile(uint32_t m, uint32_t k, uint32_t n) {
        if (!succeeded(api.NeuronModel_create(&model), "create model")) return false;
        const uint32_t x[] = {1, m, k}, w[] = {1, n, k}, y[] = {1, m, n};
        const NeuronOperandType operands[] = {
            {NEURON_TENSOR_FLOAT16, 3, x, 0, 0},
            {NEURON_TENSOR_FLOAT16, 3, w, 0, 0},
            {NEURON_BOOL, 0, nullptr, 0, 0},
            {NEURON_BOOL, 0, nullptr, 0, 0},
            {NEURON_TENSOR_FLOAT16, 3, y, 0, 0},
        };
        for (const auto & operand : operands) {
            if (!succeeded(api.NeuronModel_addOperand(model, &operand), "add operand")) return false;
        }
        // 直接计算 X × Wᵀ，权重无需在主机转置，也不会作为常量滞留在编译图内。
        const bool adj_x = false, adj_w = true;
        const uint32_t inputs[] = {0, 1, 2, 3}, outputs[] = {4};
        if (!succeeded(api.NeuronModel_setOperandValue(model, 2, &adj_x, sizeof(adj_x)), "adj_x") ||
            !succeeded(api.NeuronModel_setOperandValue(model, 3, &adj_w, sizeof(adj_w)), "adj_w") ||
            !succeeded(api.NeuronModel_addOperation(model, NEURON_BATCH_MATMUL, 4, inputs, 1, outputs), "batch matmul") ||
            !succeeded(api.NeuronModel_identifyInputsAndOutputs(model, 2, inputs, 1, outputs), "set I/O") ||
            !succeeded(api.NeuronModel_finish(model), "finish model")) return false;

        // 同样的算子在不同固件、矩阵尺寸下支持情况不同，按真实形状查询并绑定同一个设备。
        bool supported = false;
        if (!succeeded(api.NeuronModel_getSupportedOperationsForDevices(model, &api.mdla, 1, &supported),
                       "query support") || !supported) return false;
        return succeeded(api.NeuronCompilation_createForDevices(model, &api.mdla, 1, &compilation), "select MDLA") &&
               succeeded(api.NeuronCompilation_finish(compilation), "compile");
    }

    // 同步执行一个输出通道块，绑定的输入和输出缓冲区在执行对象释放后才可复用。
    bool run(const std::vector<ggml_fp16_t> & x, const std::vector<ggml_fp16_t> & w,
             std::vector<ggml_fp16_t> & y) const {
        NeuronExecution * exec = nullptr;
        if (!succeeded(api.NeuronExecution_create(compilation, &exec), "create execution")) return false;
        std::unique_ptr<NeuronExecution, decltype(api.NeuronExecution_free)> guard(exec, api.NeuronExecution_free);
        return succeeded(api.NeuronExecution_setInput(exec, 0, nullptr, x.data(), x.size() * sizeof(x[0])), "input") &&
               succeeded(api.NeuronExecution_setInput(exec, 1, nullptr, w.data(), w.size() * sizeof(w[0])), "weights") &&
               succeeded(api.NeuronExecution_setOutput(exec, 0, nullptr, y.data(), y.size() * sizeof(y[0])), "output") &&
               succeeded(api.NeuronExecution_compute(exec), "compute");
    }
};

// 仅接收普通权重矩阵和单 token 的路由专家矩阵。注意力、路由选择和高精度节点保留在 CPU。
bool supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    const bool decode = static_cast<MdlaDevice *>(dev->context)->allow_decode;
    const bool routed = op->op == GGML_OP_MUL_MAT_ID;
    if (routed ? !decode : op->op != GGML_OP_MUL_MAT) return false;
    if (op->op_params[0] != GGML_PREC_DEFAULT || op->op_params[1] != GGML_HINT_NONE) return false;
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    // 分块专家的不同层可共享槽位，视图的缓冲区归属以底层权重为准。
    const auto * base = w->view_src ? w->view_src : w;
    if (!base->buffer || base->op != GGML_OP_NONE || !ggml_backend_buffer_is_host(base->buffer) ||
        ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || op->view_src ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) return false;

    const int64_t m = x->ne[1], k = w->ne[0], n = w->ne[1];
    if (k < 256 || k > 16384 || n < 256 || n > 16384 || k % 32 || n % 32 ||
        x->ne[0] != k || op->ne[0] != n || m < 1 || m > 256 ||
        (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32 && !ggml_get_type_traits(w->type)->to_float)) return false;
    if (routed) {
        // 每个路由索引取一个槽位，输入可以按专家广播。多 token 专家分组仍用 CPU 的批量实现。
        const auto * ids = op->src[2];
        return ids && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_is_vector(ids) &&
               ggml_is_matrix(x) && ggml_is_matrix(op) && w->ne[3] == 1 &&
               ids->ne[0] == op->ne[1] && ids->ne[0] % m == 0;
    }
    return ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(op) &&
           op->ne[1] == m && (m > 1 || decode);
}

struct Session {
    using Shape = std::tuple<uint32_t, uint32_t, uint32_t>;
    std::map<Shape, std::unique_ptr<Program>> programs;
    std::vector<ggml_fp16_t> input, weights, output;
    std::vector<float> row;
    ggml_backend_ptr cpu;
    bool out_of_memory = false;

    // 按输出通道分块解量化，避免常驻第二份模型。量化格式交由 GGML 自带的转换函数解码。
    void pack_weights(const ggml_tensor * w, uint32_t first, uint32_t count, uint32_t k) {
        const auto * src = static_cast<const uint8_t *>(w->data) + first * w->nb[1];
        const size_t elements = count * k;
        if (w->type == GGML_TYPE_F16) {
            std::memcpy(weights.data(), src, elements * sizeof(ggml_fp16_t));
        } else if (w->type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(src), weights.data(), elements);
        } else {
            const auto unpack = ggml_get_type_traits(w->type)->to_float;
            row.resize(k);
            for (uint32_t i = 0; i < count; ++i) {
                unpack(src + i * w->nb[1], row.data(), k);
                ggml_fp32_to_fp16_row(row.data(), weights.data() + i * k, k);
            }
        }
        // 最后一个块可以不足整宽，补零后仍可复用同一张图。
        std::fill(weights.begin() + elements, weights.end(), 0);
    }

    // 按批长缓存驱动编译结果，单行和补零图分开缓存，权重块暂存空间最多 16 MiB。
    bool matmul(const ggml_tensor * w, const float * x, float * dst, uint32_t m, uint32_t batch) {
        const uint32_t k = w->ne[0], n = w->ne[1];
        const uint32_t width = std::min(n, k <= 4096 ? 2048u : (k <= 8192 ? 1024u : 512u));
        auto [it, fresh] = programs.try_emplace(Shape{batch, k, width});
        auto & program = it->second;
        if (fresh) {
            auto candidate = std::make_unique<Program>();
            if (candidate->compile(batch, k, width)) {
                program = std::move(candidate);
            } else {
                LOGw("MDLA: unsupported graph [%u,%u,%u]", batch, k, width);
            }
        }
        // 同一会话内不反复编译被固件拒绝的尺寸。
        if (!program) return false;

        input.resize(batch * k);
        weights.resize(width * k);
        output.resize(batch * width);
        ggml_fp32_to_fp16_row(x, input.data(), m * k);
        std::fill(input.begin() + m * k, input.end(), 0);
        for (uint32_t first = 0; first < n; first += width) {
            const uint32_t count = std::min(width, n - first);
            pack_weights(w, first, count, k);
            if (!program->run(input, weights, output)) {
                program.reset();
                return false;
            }
            // FP16 的指数全为 1 表示溢出或 NaN，必须交回 CPU 以原始精度重算整个节点。
            for (uint32_t i = 0; i < m; ++i) {
                const auto * values = output.data() + i * width;
                for (uint32_t j = 0; j < count; ++j) {
                    if ((values[j] & 0x7c00u) == 0x7c00u) {
                        LOGw("MDLA: non-finite result in %s", w->name);
                        program.reset();
                        return false;
                    }
                }
                ggml_fp16_to_fp32_row(values, dst + i * n + first, count);
            }
        }
        return true;
    }

    // 优先执行原生单行乘法。部分固件只接收对齐的批长，补零后只写回真实行。
    bool single_row(const ggml_tensor * w, const float * x, float * dst) {
        return matmul(w, x, dst, 1, 1) || matmul(w, x, dst, 1, 32);
    }

    // 读取 GGML 已经完成路由映射的槽位编号，切勿把它当成磁盘上的专家序号。
    bool multiply(ggml_tensor * op) {
        const auto * w = op->src[0];
        const auto * x = op->src[1];
        const auto * src = static_cast<const float *>(x->data);
        auto * dst = static_cast<float *>(op->data);
        if (op->op == GGML_OP_MUL_MAT_ID) {
            const auto * ids = static_cast<const int32_t *>(op->src[2]->data);
            ggml_tensor matrix = *w;
            matrix.ne[2] = 1;
            matrix.nb[3] = matrix.nb[2];
            for (int64_t i = 0; i < op->ne[1]; ++i) {
                // 任何专家失败都要重算整个节点，包括此前已经完成的其他专家。
                if (ids[i] < 0 || ids[i] >= w->ne[2]) return false;
                matrix.data = static_cast<uint8_t *>(w->data) + ids[i] * w->nb[2];
                if (!single_row(&matrix, src + (i % x->ne[1]) * x->ne[0], dst + i * op->ne[0])) return false;
            }
            return true;
        }
        const uint32_t m = x->ne[1];
        if (m == 1) return single_row(w, src, dst);
        const uint32_t batch = m <= 32 ? 32 : (m <= 64 ? 64 : (m <= 128 ? 128 : 256));
        return matmul(w, src, dst, m, batch);
    }
};

// 同步执行调度器分配的子图。失败时只重算当前节点，覆盖已经写入的全部分块。
ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & session = *static_cast<Session *>(backend->context);
    auto & device = *static_cast<MdlaDevice *>(backend->device->context);
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto * op = graph->nodes[i];
        // 调度器可能把只调整视图的节点放入同一段，它们无需执行也不计入回退。
        if (!(op->flags & GGML_TENSOR_FLAG_COMPUTE) || op->op == GGML_OP_VIEW ||
            op->op == GGML_OP_RESHAPE || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) continue;
        try {
            if (!session.out_of_memory && supports_op(backend->device, op) && session.multiply(op)) {
                if (device.completed.fetch_add(1) == 0) {
                    LOGi("MDLA: first completed matmul %s, rows=%lld", op->name, (long long) op->ne[1]);
                }
                continue;
            }
        } catch (const std::bad_alloc &) {
            // 释放编译图及转换缓冲区，避免在内存紧张时对每一层反复尝试大块分配。
            session = Session{};
            session.out_of_memory = true;
            LOGw("MDLA: insufficient scratch memory, using CPU for this session");
        }

        // 直接调用 CPU 后端，避免让调度器再次将相同节点分配到 MDLA。
        if (!session.cpu) session.cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        if (!session.cpu) return GGML_STATUS_ALLOC_FAILED;
        ggml_cgraph single = *graph;
        single.nodes = graph->nodes + i;
        single.n_nodes = 1;
        single.uid = 0;
        const auto status = ggml_backend_graph_compute(session.cpu.get(), &single);
        if (status != GGML_STATUS_SUCCESS) return status;
        device.fallbacks.fetch_add(1);
    }
    return GGML_STATUS_SUCCESS;
}

// 编译图和转换缓冲区随当前 llama 上下文释放，切换模型时不保留权重。
ggml_backend_t init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = {0x36, 0xd6, 0x93, 0x18, 0xc0, 0x4e, 0x45, 0x5b,
                             0x89, 0x7e, 0x4a, 0x02, 0xb4, 0x66, 0x4f, 0x90};
    ggml_backend_i iface{};
    // 让 GGML 日志使用和设备相同的名称。
    iface.get_name = [](ggml_backend_t) { return "MDLA"; };
    // 会话独占自己的资源，设备本身可供下一次加载使用。
    iface.free = [](ggml_backend_t backend) {
        delete static_cast<Session *>(backend->context);
        delete backend;
    };
    iface.graph_compute = compute;
    return new ggml_backend{&guid, iface, dev, new Session()};
}

} // namespace

// 仅通过本次模型的设备列表暴露加速器，避免改变其他模型的默认后端顺序。
ggml_backend_dev_t MdlaDevice::prepare() {
    if (!neuron().mdla) return nullptr;
    completed = 0;
    fallbacks = 0;
    decoded = 0;
    device.context = this;
    auto & iface = device.iface;
    // 名称供调度日志使用，描述用于区分厂商实现。
    iface.get_name = [](ggml_backend_dev_t) { return "MDLA"; };
    // 区分联发科专用设备和通用的 CPU 后端。
    iface.get_description = [](ggml_backend_dev_t) { return "MediaTek Neuron MDLA"; };
    // 共享系统内存，不向 llama 报告独立显存预算。
    iface.get_memory = [](ggml_backend_dev_t, size_t * available, size_t * total) {
        *available = *total = 0;
    };
    // 标记为算子加速器，模型层和 KV 缓存仍由 CPU 管理。
    iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
    // 同步执行且不分配设备专属内存，其他设备能力保持关闭。
    iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name = dev->iface.get_name(dev);
        props->description = dev->iface.get_description(dev);
        props->type = dev->iface.get_type(dev);
    };
    iface.init_backend = init_backend;
    // 与 CPU 共用主机缓冲区，直接读取内存映射的 GGUF 权重。
    iface.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    iface.supports_op = supports_op;
    // 排除设备专属格式，防止按普通矩阵解释已重排的权重。
    iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) {
        return ggml_backend_buft_is_host(type);
    };
    return &device;
}

// 仅在完成过整次矩阵乘后显示 MDLA 参与推理，回退次数单独列出。
std::string MdlaDevice::description() const {
    const auto done = completed.load();
    return "MDLA " + std::to_string(done) + (allow_decode ? " · decode " + std::to_string(decoded.load()) : "") +
           " · CPU fallback " + std::to_string(fallbacks.load());
}

} // namespace mobiinfer
