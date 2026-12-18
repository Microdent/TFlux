// Stepwise cuTENSOR execution of one slice of a contraction path: the "cuTENSOR" GPU baseline.
//
//   stepwise PROGRAM_DIR SLICE WARMUP REPEATS [--workspace min|default] [--energy-seconds S]
//
// PROGRAM_DIR is written by gpu/cutensor/prepare.py and holds program.txt and slice-<SLICE>.bin.
//
// Each step is one cuTENSOR contraction:
// - complex64 data, FP32 compute, 256-byte alignment;
// - the default algorithm, no JIT, the chosen workspace preference (default: min).
//
// Device memory. Everything is allocated once, before the first run:
// - the leaves of the slice;
// - one arena for all step results. A result keeps its place from its step to the step that
// consumes
//   it, and results that are alive at the same time do not overlap. The arena is as large as the
//   largest set of results that are alive together, so a slice fits if its widest step does;
// - one workspace that all steps share.
//
// Timing. The plans are created before the first run. Only cutensorContract() is timed, with CUDA
// events after a device synchronization. The time of a run is the sum over its steps.
//
// Energy (--energy-seconds S > 0). After the timed runs, the slice runs back to back for S seconds,
// without host synchronization between the steps. The NVML total-energy counter of the device
// brackets the replay. The replay's result must be bit-identical to the timed runs' result.
//
// Output on stdout, one line each: "SETUP {json}" with the device and its memory use, "RUN {json}"
// per run and, with --energy-seconds, "ENERGY {json}". Exactly one CUDA device must be visible
// (gpu/cutensor/measure.py sets CUDA_VISIBLE_DEVICES). The exit status is 3 if the slice does not
// fit in the device memory.

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cutensor.h>
#include <nvml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void check(cutensorStatus_t status, const char* what) {
    if (status != CUTENSOR_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + cutensorGetErrorString(status));
}

void check(nvmlReturn_t status, const char* what) {
    if (status != NVML_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + nvmlErrorString(status));
}

struct Tensor {
    std::vector<int32_t> modes;  // cuTENSOR order (column major)
    std::size_t elements = 1;
};

struct Step {
    std::size_t a = 0, b = 0, c = 0;
};

struct Program {
    std::map<int32_t, int64_t> extent;
    std::vector<Tensor> tensors;  // leaves first, then one result per step
    std::size_t leaves = 0;
    std::vector<Step> steps;
    std::size_t result = 0;
};

Tensor read_tensor(std::istringstream& line, const Program& program) {
    Tensor tensor;
    std::size_t rank = 0;
    line >> rank;
    tensor.modes.resize(rank);
    for (auto& mode : tensor.modes) {
        line >> mode;
        tensor.elements *= static_cast<std::size_t>(program.extent.at(mode));
    }
    if (!line) throw std::runtime_error("malformed tensor line in program.txt");
    return tensor;
}

Program read_program(const std::string& directory) {
    std::ifstream in(directory + "/program.txt");
    if (!in) throw std::runtime_error("cannot read " + directory + "/program.txt");
    Program program;
    std::string text, word;
    std::size_t count = 0;
    std::getline(in, text);
    if (text != "cutensor-stepwise-program 1") throw std::runtime_error("unknown program format");
    auto next = [&]() {
        if (!std::getline(in, text)) throw std::runtime_error("program.txt ends early");
        return std::istringstream(text);
    };
    auto header = [&](const char* name) {
        auto line = next();
        line >> word >> count;
        if (word != name)
            throw std::runtime_error(std::string("expected ") + name + " in program.txt");
        return count;
    };
    for (std::size_t i = header("modes"); i > 0; --i) {
        auto line = next();
        int32_t mode = 0;
        int64_t extent = 0;
        line >> mode >> extent;
        program.extent[mode] = extent;
    }
    program.leaves = header("leaves");
    for (std::size_t i = 0; i < program.leaves; ++i) {
        auto line = next();
        program.tensors.push_back(read_tensor(line, program));
    }
    for (std::size_t i = header("steps"); i > 0; --i) {
        auto line = next();
        Step step;
        line >> step.a >> step.b >> step.c;
        if (step.c != program.tensors.size())
            throw std::runtime_error("step results must be numbered in order");
        program.tensors.push_back(read_tensor(line, program));
        program.steps.push_back(step);
    }
    auto line = next();
    line >> word >> program.result;
    if (word != "result" || program.result != program.tensors.size() - 1)
        throw std::runtime_error("bad result line");
    return program;
}

std::vector<std::complex<float>> read_leaves(const std::string& directory, std::size_t slice,
                                             const Program& program) {
    std::size_t total = 0;
    for (std::size_t i = 0; i < program.leaves; ++i) total += program.tensors[i].elements;
    std::vector<std::complex<float>> values(total);
    std::ifstream in(directory + "/slice-" + std::to_string(slice) + ".bin", std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read the leaves of slice " + std::to_string(slice) +
                                 " (run prepare.py)");
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(total * sizeof(values[0])));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("slice file size differs from the program's leaves");
    return values;
}

// One contraction with its cuTENSOR plan.
struct Contraction {
    cutensorTensorDescriptor_t a{}, b{}, c{};
    cutensorOperationDescriptor_t operation{};
    cutensorPlanPreference_t preference{};
    cutensorPlan_t plan{};
    uint64_t workspace_bytes = 0;

    void prepare(cutensorHandle_t handle, const Program& program, const Step& step,
                 cutensorWorksizePreference_t pref) {
        constexpr uint32_t alignment = 256;
        auto descriptor = [&](const Tensor& t, cutensorTensorDescriptor_t* out) {
            std::vector<int64_t> extents;
            for (auto mode : t.modes) extents.push_back(program.extent.at(mode));
            check(
                cutensorCreateTensorDescriptor(handle, out, static_cast<uint32_t>(t.modes.size()),
                                               extents.data(), nullptr, CUTENSOR_C_32F, alignment),
                "tensor descriptor");
        };
        const auto& ta = program.tensors[step.a];
        const auto& tb = program.tensors[step.b];
        const auto& tc = program.tensors[step.c];
        descriptor(ta, &a);
        descriptor(tb, &b);
        descriptor(tc, &c);
        check(cutensorCreateContraction(
                  handle, &operation, a, ta.modes.data(), CUTENSOR_OP_IDENTITY, b, tb.modes.data(),
                  CUTENSOR_OP_IDENTITY, c, tc.modes.data(), CUTENSOR_OP_IDENTITY, c,
                  tc.modes.data(), CUTENSOR_COMPUTE_DESC_32F),
              "contraction descriptor");
        check(cutensorCreatePlanPreference(handle, &preference, CUTENSOR_ALGO_DEFAULT,
                                           CUTENSOR_JIT_MODE_NONE),
              "plan preference");
        uint64_t estimate = 0;
        check(cutensorEstimateWorkspaceSize(handle, operation, preference, pref, &estimate),
              "workspace estimate");
        check(cutensorCreatePlan(handle, &plan, operation, preference, estimate), "plan");
        check(cutensorPlanGetAttribute(handle, plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE,
                                       &workspace_bytes, sizeof(workspace_bytes)),
              "required workspace");
    }

    void release() {
        cutensorDestroyPlan(plan);
        cutensorDestroyPlanPreference(preference);
        cutensorDestroyOperationDescriptor(operation);
        cutensorDestroyTensorDescriptor(a);
        cutensorDestroyTensorDescriptor(b);
        cutensorDestroyTensorDescriptor(c);
    }
};

// Places of the step results in one arena, in bytes.
struct Arena {
    std::vector<std::size_t> offset;  // per tensor; unused for the leaves
    std::size_t bytes = 0;

    // The largest result first, each at the lowest place that is free from its step to its use.
    explicit Arena(const Program& program) : offset(program.tensors.size(), 0) {
        constexpr std::size_t alignment = 256;
        const std::size_t steps = program.steps.size();
        struct Block {
            std::size_t tensor, size, first, last;  // the result is alive in steps first..last
        };
        std::vector<Block> blocks, placed;
        for (std::size_t j = 0; j < steps; ++j) {
            const auto c = program.steps[j].c;
            blocks.push_back({c, program.tensors[c].elements * sizeof(cuComplex), j, steps});
        }
        for (std::size_t j = 0; j < steps; ++j)
            for (auto operand : {program.steps[j].a, program.steps[j].b})
                if (operand >= program.leaves) blocks[operand - program.leaves].last = j;
        std::stable_sort(blocks.begin(), blocks.end(),
                         [](const Block& x, const Block& y) { return x.size > y.size; });
        for (const auto& block : blocks) {
            std::size_t place = 0;
            for (const auto& other : placed) {  // in ascending order of their places
                if (other.last < block.first || block.last < other.first) continue;
                if (place + block.size <= offset[other.tensor]) break;
                const auto end = offset[other.tensor] + other.size;
                place = std::max(place, (end + alignment - 1) / alignment * alignment);
            }
            offset[block.tensor] = place;
            bytes = std::max(bytes, place + block.size);
            const auto next = std::find_if(placed.begin(), placed.end(), [&](const Block& other) {
                return offset[other.tensor] > place;
            });
            placed.insert(next, block);
        }
    }
};

// The slice does not fit in the device memory.
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

char* allocate(std::size_t bytes, const char* what) {
    void* pointer = nullptr;
    const auto status = cudaMalloc(&pointer, std::max<std::size_t>(bytes, 1));
    if (status == cudaErrorMemoryAllocation)
        throw OutOfMemory("no device memory for the " + std::string(what) + " (" +
                          std::to_string(bytes >> 20) + " MiB)");
    check(status, what);
    return static_cast<char*>(pointer);
}

// NVML handle of the visible CUDA device, matched by PCI bus id.
struct EnergyCounter {
    nvmlDevice_t device{};
    std::string uuid, bus_id;
    EnergyCounter() {
        char bus[64] = {0};
        check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0), "PCI bus id");
        bus_id = bus;
        check(nvmlInit_v2(), "NVML init");
        check(nvmlDeviceGetHandleByPciBusId_v2(bus, &device), "NVML device");
        char text[NVML_DEVICE_UUID_V2_BUFFER_SIZE] = {0};
        check(nvmlDeviceGetUUID(device, text, sizeof(text)), "NVML UUID");
        uuid = text;
    }
    ~EnergyCounter() { nvmlShutdown(); }
    unsigned long long millijoules() const {
        unsigned long long value = 0;
        check(nvmlDeviceGetTotalEnergyConsumption(device, &value), "NVML total energy");
        return value;
    }
};

std::string complex_json(std::complex<float> z) {
    std::ostringstream out;
    out << std::setprecision(9) << "[" << z.real() << "," << z.imag() << "]";
    return out.str();
}

std::complex<float> read_result(const cuComplex* device, std::size_t elements) {
    if (elements != 1) throw std::runtime_error("the path must contract to a scalar");
    cuComplex value{};
    check(cudaMemcpy(&value, device, sizeof(value), cudaMemcpyDeviceToHost), "result copy");
    return {value.x, value.y};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) {
            std::cerr << "usage: stepwise PROGRAM_DIR SLICE WARMUP REPEATS [--workspace "
                         "min|default] [--energy-seconds S]\n";
            return 2;
        }
        const std::string directory = argv[1];
        const std::size_t slice = std::stoull(argv[2]);
        const int warmup = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
        std::string workspace = "min";
        double energy_seconds = 0;
        for (int i = 5; i + 1 < argc; i += 2) {
            const std::string option = argv[i];
            if (option == "--workspace")
                workspace = argv[i + 1];
            else if (option == "--energy-seconds")
                energy_seconds = std::stod(argv[i + 1]);
            else
                throw std::runtime_error("unknown option " + option);
        }
        if (workspace != "min" && workspace != "default")
            throw std::runtime_error("--workspace must be min or default");
        const auto preference =
            workspace == "min" ? CUTENSOR_WORKSPACE_MIN : CUTENSOR_WORKSPACE_DEFAULT;

        const Program program = read_program(directory);
        const auto leaves = read_leaves(directory, slice, program);
        int devices = 0;
        check(cudaGetDeviceCount(&devices), "device count");
        if (devices != 1) throw std::runtime_error("exactly one visible CUDA device is required");
        check(cudaSetDevice(0), "device");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "device properties");

        cutensorHandle_t handle;
        check(cutensorCreate(&handle), "cuTENSOR handle");
        std::vector<Contraction> contractions(program.steps.size());
        std::size_t workspace_bytes = 0, leaf_bytes = 0;
        for (std::size_t j = 0; j < program.steps.size(); ++j) {
            contractions[j].prepare(handle, program, program.steps[j], preference);
            workspace_bytes =
                std::max<std::size_t>(workspace_bytes, contractions[j].workspace_bytes);
        }
        const Arena arena(program);
        std::size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory");
        std::vector<char*> owned = {allocate(arena.bytes, "step results"),
                                    allocate(workspace_bytes, "workspace")};
        std::vector<cuComplex*> pointer(program.tensors.size(), nullptr);
        std::size_t position = 0;
        for (std::size_t i = 0; i < program.leaves; ++i) {
            const auto bytes = program.tensors[i].elements * sizeof(cuComplex);
            owned.push_back(allocate(bytes, "leaves"));
            pointer[i] = reinterpret_cast<cuComplex*>(owned.back());
            check(cudaMemcpy(pointer[i], leaves.data() + position, bytes, cudaMemcpyHostToDevice),
                  "leaf upload");
            position += program.tensors[i].elements;
            leaf_bytes += bytes;
        }
        for (std::size_t i = program.leaves; i < program.tensors.size(); ++i)
            pointer[i] = reinterpret_cast<cuComplex*>(owned[0] + arena.offset[i]);
        std::cout << "SETUP {\"device\":{\"name\":\"" << properties.name
                  << "\",\"sm_count\":" << properties.multiProcessorCount
                  << ",\"memory_bytes\":" << total_bytes << ",\"free_bytes\":" << free_bytes
                  << "},\"result_bytes\":" << arena.bytes
                  << ",\"workspace_bytes\":" << workspace_bytes << ",\"leaf_bytes\":" << leaf_bytes
                  << ",\"workspace\":\"" << workspace << "\"}" << std::endl;

        const cuComplex one = make_cuComplex(1.0f, 0.0f), zero = make_cuComplex(0.0f, 0.0f);
        auto contract = [&](std::size_t j) {
            const auto& step = program.steps[j];
            check(cutensorContract(handle, contractions[j].plan, &one, pointer[step.a],
                                   pointer[step.b], &zero, pointer[step.c], pointer[step.c],
                                   owned[1], contractions[j].workspace_bytes, 0),
                  "contraction");
        };
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start), "event");
        check(cudaEventCreate(&stop), "event");
        std::complex<float> timed_value{};
        double last_contract_ms = 0;

        for (int run = 0; run < warmup + repeats; ++run) {
            double contract_ms = 0;
            const auto begin = Clock::now();
            for (std::size_t j = 0; j < program.steps.size(); ++j) {
                check(cudaDeviceSynchronize(), "before contraction");
                check(cudaEventRecord(start, 0), "event");
                contract(j);
                check(cudaEventRecord(stop, 0), "event");
                check(cudaEventSynchronize(stop), "contraction");
                float elapsed = 0;
                check(cudaEventElapsedTime(&elapsed, start, stop), "elapsed");
                contract_ms += elapsed;
            }
            const double wall_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            const auto value =
                read_result(pointer[program.result], program.tensors[program.result].elements);
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw std::runtime_error("nonfinite result");
            timed_value = value;
            last_contract_ms = contract_ms;
            std::cout << std::setprecision(12) << "RUN {\"run\":" << run
                      << ",\"warmup\":" << (run < warmup ? "true" : "false")
                      << ",\"slice\":" << slice << ",\"contract_ms\":" << contract_ms
                      << ",\"slice_wall_ms\":" << wall_ms << ",\"value\":" << complex_json(value)
                      << "}" << std::endl;
        }

        if (energy_seconds > 0) {
            EnergyCounter counter;
            // Runs the slice `count` times back to back; returns the time between the events.
            auto replay = [&](int count) {
                check(cudaEventRecord(start, 0), "event");
                for (int i = 0; i < count; ++i)
                    for (std::size_t j = 0; j < program.steps.size(); ++j) contract(j);
                check(cudaEventRecord(stop, 0), "event");
                check(cudaEventSynchronize(stop), "replay");
                float elapsed = 0;
                check(cudaEventElapsedTime(&elapsed, start, stop), "elapsed");
                return static_cast<double>(elapsed);
            };
            // Without the host synchronization a slice takes less time than in the timed runs. One
            // second of replay gives the number of iterations that fills S seconds.
            const int trial = static_cast<int>(std::ceil(1e3 / std::max(last_contract_ms, 1e-3)));
            const double trial_ms = replay(trial) / trial;
            const int iterations =
                std::max(3, static_cast<int>(std::ceil(energy_seconds * 1e3 / trial_ms)));
            const auto begin = Clock::now();
            const auto begin_mj = counter.millijoules();
            const double event_ms = replay(iterations);
            const auto end_mj = counter.millijoules();
            const double wall_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            const auto value =
                read_result(pointer[program.result], program.tensors[program.result].elements);
            const double joules = static_cast<double>(end_mj - begin_mj) * 1e-3;
            std::cout << std::setprecision(12) << "ENERGY {\"iterations\":" << iterations
                      << ",\"target_seconds\":" << energy_seconds
                      << ",\"event_ms_per_slice\":" << event_ms / iterations
                      << ",\"wall_ms_per_slice\":" << wall_ms / iterations
                      << ",\"energy_j\":" << joules
                      << ",\"energy_j_per_slice\":" << joules / iterations
                      << ",\"mean_power_w\":" << joules / (wall_ms * 1e-3)
                      << ",\"value\":" << complex_json(value)
                      << ",\"bit_identical\":" << (value == timed_value ? "true" : "false")
                      << ",\"nvml\":{\"uuid\":\"" << counter.uuid << "\",\"pci_bus_id\":\""
                      << counter.bus_id << "\"}}" << std::endl;
        }
        for (auto* buffer : owned) cudaFree(buffer);
        for (auto& contraction : contractions) contraction.release();
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cutensorDestroy(handle);
        return 0;
    } catch (const OutOfMemory& error) {
        std::cerr << "stepwise: " << error.what() << std::endl;
        return 3;
    } catch (const std::exception& error) {
        std::cerr << "stepwise: " << error.what() << std::endl;
        return 1;
    }
}
