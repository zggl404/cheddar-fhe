# KeySwitch / NTT / INTT 的 NCU 采集与自动报告

从 `master` 新建的 `codex/ncu-keyswitch-ntt` 分支提供两个入口：

- `tools/ncu_bench.cpp`：独立算子、预热、正确性校验、无 NCU 延迟采样和 profiler start/stop 边界。
- `scripts/ncu_profile.py`：调用 NCU、保存证据、解析 CSV、生成中文 Markdown、JSON、完整指标 CSV 和 SVG 图。

Python 仅依赖标准库，不需要 pandas、ncu_report 或联网。采集和 CUDA 编译需在 NVIDIA GPU 机器完成；离线分析可以在其他机器完成。

## 1. 构建

在仓库根目录运行。依赖 CUDA >= 11.8、CMake >= 3.24、C++17、RMM 22.12、spdlog，以及 GMP 或 libtommath。
内网机器需提前准备这些依赖；下面通过现有 RMM 头文件目录避免 FetchContent 联网，关闭单测则不会下载 googletest。

```bash
cmake -S . -B build/ncu \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DCMAKE_CUDA_FLAGS_RELEASE="-O3 -lineinfo" \
  -DBUILD_NCU_BENCH=ON \
  -DBUILD_UNITTEST=OFF \
  -DBUILD_RESNET_EXAMPLE=OFF \
  -DENABLE_EXTENSION=ON \
  -DUSE_GMP=ON \
  -DCHEDDAR_RMM_INCLUDE_DIR=/absolute/path/to/rmm/include

cmake --build build/ncu --target ncu_bench -j
```

`CHEDDAR_RMM_INCLUDE_DIR` 必须包含 `rmm/device_uvector.hpp`。如已允许联网，可不指定该参数，由原有 CMake 逻辑获取 RMM。
多 GPU 交叉编译可用明确架构替换 `native`，例如 RTX 4090 为 `89`、RTX 5090 为 `120`；工具链必须支持目标架构。
`-lineinfo` 保留优化并提供 CUDA 源码关联。无需修改 Cheddar 运算实现。

## 2. 一条命令采集三种算子并生成报告

先确认 `ncu --version`，必要时把 NCU 安装目录加入本次终端的 PATH，或用 `--ncu /absolute/path/to/ncu`。

```bash
python3 scripts/ncu_profile.py collect \
  --binary build/ncu/ncu_bench \
  --output validation/ncu-keyswitch-ntt/run01
```

默认使用 32-bit、`bootparam_40`、default level，三个独立进程分别测量 KeySwitch、NTT、INTT。
每个算子先运行无 NCU baseline（5 次 warmup、30 次同步采样），再用 `--set full` 对一次目标调用采集各个 kernel。
输出目录必须不存在，避免覆盖旧实验。完整命令保存在 `manifest.json`，长时间运行时可查看各 case 的 `profile.log`。

只测一个算子、选内部 level 或 64-bit：

```bash
python3 scripts/ncu_profile.py collect \
  --binary build/ncu/ncu_bench --ops keyswitch \
  --word-bits 32 --level max \
  --output validation/ncu-keyswitch-ntt/ks32-max

python3 scripts/ncu_profile.py collect \
  --binary build/ncu/ncu_bench --word-bits 64 \
  --output validation/ncu-keyswitch-ntt/w64-default

python3 scripts/ncu_profile.py collect \
  --binary build/ncu/ncu_bench --ops ntt intt --ntt-basis qp \
  --output validation/ncu-keyswitch-ntt/ntt-qp
```

`--level` 接受 `default`、`max` 或非负整数。`--device` 是 CUDA 逻辑设备编号，遵循 `CUDA_VISIBLE_DEVICES`；默认 0。
可用 `--preset` 选择 `unittest/TestParameters.h` 中与 word width 匹配的现有 preset。
默认 32-bit 参数为 N=65536、level=16、Q=23、P=12；默认 64-bit 为同一 N、level=13、Q=14、P=7。
这些是仓库测试配置，不代表所有网络、所有 level 或安全参数选择；实际参数与 scale 会写入每次报告。

## 3. 采集范围与主要信息

| 类别 | 报告内容 |
| --- | --- |
| 实验身份 | GPU、compute capability、SM 数、显存容量、driver/NCU 版本、源码 commit/dirty 状态、源码哈希、binary/动态库哈希、构建缓存、完整命令 |
| 算子参数 | word width、N、level、Q 主/终端 limbs、P、dnum、scale、NTT 的 Q/QP 基与转换设置 |
| 正确性 | KeySwitch 全部 slots 的解密误差；NTT/INTT 全部 residues 的精确 roundtrip 校验 |
| 无 NCU 延迟 | CUDA event 与同步墙钟的原始样本、均值、中位数、最小值和最大值 |
| Kernel | 每次 launch、调用次数、总/平均耗时；逐 launch 耗时和命中率 SVG 图 |
| L1/TEX 与 L2 | sector 命中率、访问/lookup hit/miss 计数、吞吐利用率；有完整计数时计算 sector 加权命中率 |
| 显存访问 | DRAM 读写 bytes/带宽、L2 bytes/吞吐；保留 NCU 的单位 |
| 计算与调度 | SM throughput、整数指令数、issue activity、eligible/active warps、achieved/theoretical occupancy |
| Launch 与资源 | grid/block、每线程寄存器、每 block shared memory、occupancy limiters |
| Stall 与共享内存 | 各 launch 的主要 warp stall、shared bank conflict/wavefront 指标；全部其余指标保存在附件 |
| NCU 诊断 | 完整 Details 页及规则提示，保存在各 case 的 `details.txt` |
| 数据覆盖 | 对主要指标逐项列出有效 launch 数；缺失值写 N/A，不补零、不伪造结论 |

不同 NCU 版本/GPU 的 `full` section set 和指标支持不同。脚本额外查询并采集可用的 L1/L2 lookup hit/miss 计数。
未支持的附加计数会在 manifest 中明确记录；查询失败也会记录退出码，随后实际采集若失败则保留失败状态。
寄存器和 shared memory 是 launch 资源，不是 L1/L2 容量占用率；缓存 sector 流量也不是唯一数据 footprint。

### 测量边界

- KeySwitch 直接调用 `Context::MultKey`：包括 ModUp、PAccum、CAccum 修正和两个输出分量的 ModDown。使用 conjugation key，不包含后续 PermuteConjugate；校验阶段在区间外补上它并检查共轭结果。不等价于 fused/hoisted BSGS 全路径。
- NTT/INTT 直接调用 `NTTHandler`：单多项式、非原地、两个 phase、显式开启融合 Montgomery 转换。INTT 输入在区间外预先生成；NTT 后通过 INTT 校验，INTT 直接与原始 coefficients 比较。该验证是互逆性检查，并非独立数学参考实现。
- 密钥生成、参数表构建、输入准备、预热和校验不计入 profiler 区间。KeySwitch 原实现自身的临时缓冲申请/管理仍属于算子调用。
- 在 default 以上的内部 level，runner 使用 preset 的 `log_default_scale` 作为明确的测试 scale，不调用仅支持低 level 的 `GetScale`。它不是完整网络在该位置的 scale。
- 输入消息与 NTT coefficients 固定；测试客户端的随机密钥/加密仍由仓库原实现生成。不同 NCU application replay 的随机密文不承诺逐位相同。

### 缓存设置

默认明确使用 `--replay-mode kernel --cache-control all`，NCU 在 replay pass 前清理缓存。
适用于逐 kernel 的可控 profiling，**不能直接当作自然执行时跨 kernel 的热缓存命中率**。
若研究预热及跨 kernel 数据复用，可单独运行以下对照，保留设置标签，勿混合统计：

```bash
python3 scripts/ncu_profile.py collect \
  --binary build/ncu/ncu_bench \
  --replay-mode application --cache-control none \
  --output validation/ncu-keyswitch-ntt/application-no-flush
```

`full` 需要多 pass，明显慢于正常执行。NCU 下 kernel 时间之和与独立 baseline 的算子延迟分别报告，不用它推断正常端到端速度。
不要对各 kernel 的命中百分比直接取平均；脚本只有在匹配的 lookup hit/miss 计数完整时才汇总。
脚本显式使用 `--clock-control none`，不通过 NCU 改变 GPU 时钟；也可传入 `--clock-control base`，但这只影响 NCU 采集进程，独立 baseline 不会因此锁频。

## 4. 输出与离线重分析

```text
run01/
  report.md                 中文分析文档与逐项覆盖情况
  case-*.svg                耗时与 L1/L2 命中率图
  analysis.json             全部结构化指标及原始 baseline 样本
  all_metrics.csv           全部指标、单位和 kernel 身份
  manifest.json             状态、参数、命令与证据哈希
  source-sha256.json         当前源码哈希
  nvidia-smi.txt             GPU/driver 状态
  ncu-version.txt            NCU 版本
  CMakeCache.txt             构建缓存（找到时保存）
  keyswitch-w32-ldefault/    ntt/intt 也各有一个目录
    baseline.log / baseline.json
    profile.log / profile-bench.json
    profile.ncu-rep
    metrics.csv
    details.txt
```

复制完整目录后，可在没有 GPU、没有 NCU 的机器重新生成文档。会核对 CSV 与 baseline 的 manifest 哈希：

```bash
python3 scripts/ncu_profile.py analyze \
  --input validation/ncu-keyswitch-ntt/run01 \
  --output validation/ncu-keyswitch-ntt/run01-report
```

也可单独分析已有 NCU CSV，支持逐 metric 的长表和含单位行的 raw 宽表；缺少 manifest 时报告会明确标注无法确认实验身份与测量边界。

```bash
ncu --import your-report.ncu-rep --page raw --csv \
  --print-units base --print-metric-name name > metrics.csv

python3 scripts/ncu_profile.py analyze --input metrics.csv --output report
```

## 5. 失败与验证状态

采集程序失败、正确性失败、CSV 为空/损坏时，脚本返回非零并保存 `FAILURE.md` 和日志，不生成成功报告。
`ERR_NVGPUCTRPERM` 表示缺少 GPU 性能计数器权限；需要宿主管理员按 NVIDIA 文档处理，容器内 root 不一定具备权限。
采集使用的 NCU 版本必须支持该 GPU；不要把缺失指标解释为硬件流量或命中率为零。

本地可运行解析器与采集编排测试（全部为显式 synthetic fixtures，不是 GPU 性能数据）：

```bash
python3 -m unittest discover -s tests -p 'test_ncu_profile.py' -v
```

本分支交付时尚未在内网 GPU 上编译或运行；CUDA 构建、GPU 正确性、计数器支持及实际性能需在目标机验证。

参考：[NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)、[NCU Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。
