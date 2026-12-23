# V3 密文推理集成与实测

本分支从 `feature/keyswitch-profile-kms` 的 `44382a8` 出发，移植 `cheddar_ntt` 截至 `8e79d9d` 的部分优化。沿用原有模型入口、动态参数、GPU 编解码、CtS-first、激活多项式和网络 Level 规划。没有引入 StC-first 或 CUDA Graph。

## 版本与执行路径

| 版本 | 提交 | 相对上一版的变化 |
|---|---|---|
| V0 | `44382a8` | 原始推理与性能分析分支 |
| V1 | `7d99abb` | BConv 按范围选择中间约减，移植模运算优化，修复 LevelDown 常量初始化和 EvalPoly 参数顺序 |
| V2 | `55a4261` | 最多四条工作流并行处理 ModUp digit，成对调度 ModDownAndRescale，让 GPU 编码、NTT、临时缓冲区遵循当前流 |
| V3 | `fb23984` | 合并 BS/GS，调整 FFT 的 BS 数量，验证并压缩有重复系数的 FFT 明文，保留逐阶段诊断 |

`HoistHandler::Evaluate` 在分解规模和密钥 digit 数满足限制时选择联合内核。共享空间 Baby 的卷积继续复用中间结果，超出内核限制时走分阶段计算。FFT 压缩会检查实际编码结果，找不到共同重复步长就保留完整向量。ResNet20 和 SqueezeNet 的 key 数量分别由 230 和 389 变为 234 和 391。旧模型权重仍可使用，加载持久化密钥前需要为新旋转集合重新生成密钥。

默认 `--split-hybrid off` 允许融合。指定 `--split-hybrid on` 会分开同一内核里的密钥操作与明文操作，适合分析各自耗时。融合执行时 `fused_bsgs` 计入 Hybrid。多流的计时方法见[阶段说明](keyswitch-spans.md)。`401d85e` 为不同版本的 Nsight Systems 增加了启动参数检测。

## 实测结果

设备报告 NVIDIA GeForce RTX 4080 SUPER，显存 32760 MiB，CUDA 12.8，SM 89，Release，GMP。当前设备不执行 SM 90 和更高架构的专用模运算分支。

每个版本、模型各在独立进程中处理 CIFAR-10 第 0–5 张，第一张预热，后五张取算术均值。记录 worker 的 `inference_ms`，包含输入、解密检查和运行期权重编码，排除进程启动、模型及 Boot 准备、预编码。计时关闭明文参考、CPU 细粒度计时、CUDA Event 和 NVTX。各次独立生成密钥。同一模型的全部版本逐项比较了 PARAM 输出，包括素数链、scale 和 Level，内容一致。

| 模型 | N | 权重编码 | V0 ms/张 | V1 ms/张 | V2 ms/张 | V3 ms/张 | V3 比 V0 降低 |
|---|---:|---|---:|---:|---:|---:|---:|
| ResNet20 | 65536 | pre | 1327.70 | 1318.45 | 1310.65 | 1094.11 | 17.59% |
| SqueezeNet | 131072 | stream | 6441.46 | 6280.69 | 6750.13 | 6094.04 | 5.39% |

两组实测中 V3 的平均耗时均最低。SqueezeNet 在 V2 比 V1 慢 7.47%，多流调度的收益需要按模型验证。

[逐图数据与权重摘要](validation/inference-v3.json)包含预热、均值、中位数、预测和误差。单轮小样本，部分采样期间主机同时编译其他版本。微小差异需要重复测量。各版本使用不同的随机密钥，不能据此推断密文逐字一致性、全测试集准确率或其他显卡的收益。

## 正确性检查

- N16 与 N17 均通过 uint32 NTT/INTT 逐系数往返、旋转、乘法、Rescale、LevelDown 检查。在 Level 2 下，分别检查 1,048,576 和 2,097,152 个系数。V0 与 V3 输出的规范化 NTT 数组按字节完全相同。
- 两种环维度的 `hybrid_split_test` 都在一次 Boot 中记录了 8 次联合内核调用，拆分后 Hybrid 为零。融合与拆分解密结果最大差异分别为 8.56e−7 和 2.15e−6，输出仍为 Level 8 和 9。
- ResNet 卷积检查通过 1e−2 门限，最大误差 2.10e−5，未达到额外的 1e−5 诊断目标。CNN 分解检查覆盖前四组几何配置。
- 单独打开明文参考，逐层检查第 0 张图。ResNet20 和 SqueezeNet 分别调用 38 和 36 次 Boot，最大误差为 0.000349 和 0.001745，均低于 0.01。同多项式参考、精确 ReLU 参考和密文预测一致。该诊断运行的耗时不纳入上表。
- ResNet20 第 0 张图通过 CUDA Event 融合与拆分两种模式，Hybrid 分别为 415.90 ms 和 0 ms。融合模式另用 Nsight Systems 采集并成功导出阶段报告，Hybrid 跨度为 406.00 ms。两次采集独立计时，均不纳入上表。

## 复测

按 [README](../README.md) 构建并导出权重。上述环境使用 `-DUSE_GMP=ON`，并将 `CHEDDAR_RMM_INCLUDE_DIR` 和 `spdlog_DIR` 分别指向已有 RMM 与 spdlog。以下命令在仓库根目录执行，假设 `CIFAR_BIN` 指向测试文件。

```bash
cmake --build build --parallel 12 --target cnn_primitives_test hybrid_split_test
build/example/cnn_primitives_test 32 16 16384 basic
build/example/cnn_primitives_test 32 17 65536 basic
build/example/hybrid_split_test 16
build/example/hybrid_split_test 17

run_dir=$(mktemp -d)
for model in resnet20 squeezenet; do
  case "$model" in
    resnet20) exe=resnet_cifar; mode=pre ;;
    squeezenet) exe=cnn_cifar; mode=stream ;;
  esac
  build/example/"$exe" --weights "models/$model.bin" --cifar "$CIFAR_BIN" \
    --count 6 --encode-mode "$mode" --relu-range 10 --log-format json \
    --numerical-gate strict --timing-file "$run_dir/$model.json" > "$run_dir/$model.log"
done
python3 - "$run_dir" <<'PY'
import json, pathlib, statistics, sys
for path in pathlib.Path(sys.argv[1]).glob('*.json'):
    report = json.loads(path.read_text())
    assert report['numerical_passed'] and len(report['images']) == 6
    print(path.stem, statistics.mean(x['inference_ms'] for x in report['images'][1:]))
PY
```
