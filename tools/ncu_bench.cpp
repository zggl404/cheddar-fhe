// One target operation per profiler start/stop region. No library changes.
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "TestParameters.h"
#include "UserInterface.h"

using namespace cheddar;

namespace {
void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Options {
  std::string op = "keyswitch", level = "default", basis = "q", preset;
  int word_bits = 32, warmup = 5, iterations = 30, device = 0;
  bool profile = false;
};

int Integer(const std::string &text) {
  size_t end = 0;
  int value = std::stoi(text, &end);
  if (end != text.size()) throw std::invalid_argument("invalid integer: " + text);
  return value;
}

Options Parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") {
      std::cout << "ncu_bench --op keyswitch|ntt|intt --word-bits 32|64 "
                   "[--preset NAME] [--level default|max|INTEGER] [--basis q|qp] "
                   "[--warmup 5] [--iterations 30] [--device 0] [--profile]\n";
      std::exit(0);
    }
    if (arg == "--profile") { o.profile = true; continue; }
    if (++i == argc) throw std::invalid_argument("missing value for " + arg);
    std::string value = argv[i];
    if (arg == "--op") o.op = value;
    else if (arg == "--preset") o.preset = value;
    else if (arg == "--level") o.level = value;
    else if (arg == "--basis") o.basis = value;
    else if (arg == "--word-bits") o.word_bits = Integer(value);
    else if (arg == "--warmup") o.warmup = Integer(value);
    else if (arg == "--iterations") o.iterations = Integer(value);
    else if (arg == "--device") o.device = Integer(value);
    else throw std::invalid_argument("unknown option: " + arg);
  }
  if (o.op != "keyswitch" && o.op != "ntt" && o.op != "intt")
    throw std::invalid_argument("op must be keyswitch, ntt or intt");
  if (o.word_bits != 32 && o.word_bits != 64)
    throw std::invalid_argument("word-bits must be 32 or 64");
  if ((o.basis != "q" && o.basis != "qp") || o.warmup < 1 ||
      o.iterations < 1 || o.device < 0)
    throw std::invalid_argument("invalid basis, warmup, iterations or device");
  if (o.op == "keyswitch" && o.basis != "q")
    throw std::invalid_argument("KeySwitch input must use basis q (internally uses QP)");
  if (o.preset.empty())
    o.preset = o.word_bits == 32 ? "bootparam_40" : "bootparam_40_64bit";
  return o;
}

template <typename Word> void Run(const Options &o) {
  CheckCuda(cudaSetDevice(o.device));
  cudaDeviceProp gpu{};
  CheckCuda(cudaGetDeviceProperties(&gpu, o.device));
  auto literal = ResolveParametersLiteral(TestParameters<Word>(o.preset));
  auto param = NewParametersFromLiteral(literal);
  auto context = Context<Word>::Create(*param);
  int level = o.level == "default" ? param->default_encryption_level_ :
              o.level == "max" ? param->max_level_ : Integer(o.level);
  // GetScale is defined through the default level. Internal levels use an
  // explicitly recorded test scale, not Parameter::GetScale(internal_level).
  if (level < 0 || level > param->max_level_)
    throw std::invalid_argument("level outside [0, max_level]");
  auto np = param->LevelToNP(level);
  if (o.basis == "qp") np.num_aux_ = param->alpha_;
  double scale = level <= param->default_encryption_level_
                     ? param->GetScale(level) : std::ldexp(1.0, literal.log_default_scale);

  // All objects outlive the operation, including input, output and key owners.
  DeviceVector<Word> input, output, transformed, check;
  HostVector<Word> coefficients;
  Ciphertext<Word> ct, result;
  std::unique_ptr<UserInterface<Word>> client;
  std::vector<Complex> message;
  std::function<void()> operation, verify;
  double max_error = 0;
  if (o.op == "keyswitch") {
    client = std::make_unique<UserInterface<Word>>(context);
    message.resize(param->degree_ / 2);
    for (size_t i = 0; i < message.size(); ++i)
      message[i] = Complex(0.2 * std::sin(i * 0.03), 0.1 * std::cos(i * 0.05));
    Plaintext<Word> pt;
    context->encoder_.Encode(pt, level, scale, message);
    client->Encrypt(ct, pt);
    operation = [&]() { context->MultKey(result, ct, client->GetConjugationKey()); };
    verify = [&]() {
      // HConj = MultKey + PermuteConjugate. The permutation and decryption
      // validate this key switch, but stay outside its measurement region.
      Ciphertext<Word> conjugated;
      context->PermuteConjugate(conjugated, result);
      Plaintext<Word> pt_result;
      client->Decrypt(pt_result, conjugated);
      std::vector<Complex> decoded;
      context->encoder_.Decode(decoded, pt_result);
      if (decoded.size() != message.size()) throw std::runtime_error("slot count mismatch");
      max_error = 0;
      for (size_t i = 0; i < decoded.size(); ++i) {
        double error = std::abs(decoded[i] - std::conj(message[i]));
        if (!std::isfinite(error)) throw std::runtime_error("non-finite KeySwitch output");
        max_error = std::max(max_error, error);
      }
      if (max_error > 1e-3) throw std::runtime_error("KeySwitch correctness error > 1e-3");
    };
  } else {
    auto primes = param->GetPrimeVector(np);
    coefficients.resize(size_t(np.GetNumTotal()) * param->degree_);
    std::mt19937_64 rng(42);
    for (size_t j = 0; j < primes.size(); ++j)
      for (int i = 0; i < param->degree_; ++i)
        coefficients[j * param->degree_ + i] = rng() % primes[j];
    CopyHostToDevice(input, coefficients);
    output.resize(coefficients.size());
    transformed.resize(coefficients.size());
    check.resize(coefficients.size());
    auto transformed_view = transformed.View(np.num_aux_ * param->degree_);
    context->ntt_handler_.NTT(transformed_view, np,
                             input.ConstView(np.num_aux_ * param->degree_), true);
    operation = [&]() {
      auto dst = output.View(np.num_aux_ * param->degree_);
      if (o.op == "ntt")
        context->ntt_handler_.NTT(dst, np, input.ConstView(np.num_aux_ * param->degree_), true);
      else
        context->ntt_handler_.INTT(dst, np, transformed.ConstView(np.num_aux_ * param->degree_), true);
    };
    verify = [&, primes]() {
      const DeviceVector<Word> *restored = &output;
      if (o.op == "ntt") {
        auto dst = check.View(np.num_aux_ * param->degree_);
        context->ntt_handler_.INTT(dst, np, output.ConstView(np.num_aux_ * param->degree_), true);
        restored = &check;
      }
      HostVector<Word> actual;
      CopyDeviceToHost(actual, *restored);
      CheckCuda(cudaDeviceSynchronize());
      for (size_t i = 0; i < actual.size(); ++i) {
        auto q = static_cast<int64_t>(primes[i / param->degree_]);
        auto signed_value = static_cast<std::make_signed_t<Word>>(actual[i]);
        int64_t canonical = static_cast<int64_t>(signed_value) % q;
        if (canonical < 0) canonical += q;
        if (static_cast<Word>(canonical) != coefficients[i])
          throw std::runtime_error("NTT/INTT roundtrip mismatch at " + std::to_string(i));
      }
    };
  }

  // Initialize temporary buffers and validate before any timed/profiled call.
  operation();
  CheckCuda(cudaDeviceSynchronize());
  verify();
  for (int i = 0; i < o.warmup; ++i) operation();
  CheckCuda(cudaDeviceSynchronize());
  std::vector<double> gpu_us, wall_us;
  if (o.profile) {
    CheckCuda(cudaProfilerStart());
    operation();
    CheckCuda(cudaDeviceSynchronize());
    CheckCuda(cudaProfilerStop());
  } else {
    cudaEvent_t start, stop;
    CheckCuda(cudaEventCreate(&start));
    CheckCuda(cudaEventCreate(&stop));
    for (int i = 0; i < o.iterations; ++i) {
      auto begin = std::chrono::steady_clock::now();
      CheckCuda(cudaEventRecord(start));
      operation();
      CheckCuda(cudaEventRecord(stop));
      CheckCuda(cudaEventSynchronize(stop));
      auto end = std::chrono::steady_clock::now();
      float ms = 0;
      CheckCuda(cudaEventElapsedTime(&ms, start, stop));
      gpu_us.push_back(ms * 1000.0);
      wall_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
    }
    CheckCuda(cudaEventDestroy(start));
    CheckCuda(cudaEventDestroy(stop));
  }
  verify();
  CheckCuda(cudaDeviceSynchronize());
  auto array = [](const std::vector<double> &values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << values[i];
    }
    std::cout << ']';
  };
  std::cout << std::setprecision(12)
            << "CHEDDAR_BENCH_JSON {\"operation\":\"" << o.op
            << "\",\"preset\":\"" << o.preset << "\",\"word_bits\":" << o.word_bits
            << ",\"device\":" << o.device << ",\"gpu_name\":" << std::quoted(gpu.name)
            << ",\"compute_capability\":\"" << gpu.major << '.' << gpu.minor << "\""
            << ",\"sm_count\":" << gpu.multiProcessorCount
            << ",\"device_memory_bytes\":" << gpu.totalGlobalMem
            << ",\"degree\":" << param->degree_ << ",\"level\":" << level
            << ",\"main\":" << np.num_main_ << ",\"terminal\":" << np.num_ter_
            << ",\"q\":" << np.GetNumQ() << ",\"p\":" << param->alpha_
            << ",\"input_aux\":" << np.num_aux_ << ",\"dnum\":" << param->dnum_
            << ",\"scale\":" << scale << ",\"warmup\":" << o.warmup
            << ",\"profile\":" << (o.profile ? "true" : "false")
            << ",\"montgomery_conversion\":" << (o.op == "keyswitch" ? "null" : "true")
            << ",\"correctness\":\"passed\",\"max_abs_error\":" << max_error
            << ",\"gpu_event_us\":";
  array(gpu_us);
  std::cout << ",\"sync_wall_us\":";
  array(wall_us);
  std::cout << "}" << std::endl;
}
}  // namespace

int main(int argc, char **argv) {
  try {
    auto options = Parse(argc, argv);
    if (options.word_bits == 32) Run<uint32_t>(options);
    else Run<uint64_t>(options);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ncu_bench: " << error.what() << std::endl;
    return 1;
  }
}
