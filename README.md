# Cheddar · ResNet20 单卡主图计时与六分类报告

在已有的 Linux CUDA 12.x 开发容器内原生编译，默认使用一张 NVIDIA H20（SM 90）。脚本自动编译 ResNet20，分别测量主图延迟和六类 CUDA kernel 耗时，最后在终端打印 Markdown 报告并保存为 `report.md`。

## 1. 准备环境

需要 CUDA 12.x 开发工具包（含 `nvcc`、NVTX 头文件）、兼容的 NVIDIA 驱动、Nsight Systems CLI、CMake 3.24 或更高版本、Python 3.10–3.12 和 pip。建议为采集保留 5 GB 以上可用磁盘空间。

Ubuntu 容器内以 root 身份安装基础依赖：

```bash
apt-get update
apt-get install -y git ca-certificates build-essential libgmp-dev libspdlog-dev python3 python3-pip
nvidia-smi
nvcc --version
cmake --version
```

如果 CMake 缺失或版本过低，在当前 Python 环境运行 `python3 -m pip install cmake==3.29.6`。若 `nsys` 不在 PATH，脚本会搜索 `/opt/nvidia` 下常见的安装目录，也可以用 `export NSYS=/实际路径/nsys` 指定可执行文件。

## 2. 从 GitHub 克隆并运行

### 首次运行，测试三组配置

在容器内执行以下命令。只需将 `CIFAR_BIN` 改为已有的 CIFAR-10 二进制测试文件的完整路径，包含文件名 `test_batch.bin`。无需提前 build。

```bash
git clone --branch cheddar_cnn_ntt_profile --single-branch https://github.com/zggl404/cheddar-fhe.git
cd cheddar-fhe

export CIFAR_BIN=/data/cifar-10-batches-bin/test_batch.bin
CUDA_ARCH=90 CONFIG=all bash scripts/profile_resnet20.sh
```

已有本分支源码时，从仓库根目录的 `export CIFAR_BIN=...` 这一步开始。只测一组时，将 `CONFIG=all` 换成 `CONFIG=1`、`2` 或 `3`。

脚本按需下载 RMM 22.12 头文件和 [ACE ResNet20 模型](https://github.com/ant-research/ace-compiler/blob/65f4493ec7475cfb6a2d9179138655a2a0f0d28f/model/resnet20_cifar10_pre.onnx)。仅在未指定 `CIFAR_BIN` 时下载 [CIFAR-10 二进制测试数据](https://www.cs.toronto.edu/~kriz/cifar.html)。自动下载的模型和测试集会经过 SHA-256 校验。权重导出后缓存在 `build/profile-deps/`。缺少 ONNX 和 NumPy 时，脚本会通过 pip 安装到该缓存目录。编译使用 Release、GMP 和 NVTX。

### 选择参数

默认运行 Config 1。三个配置均使用 N = 65536、16384 个 Boot 槽、普通 scale 40 和 CtS / EvalMod / StC = 4 / 8 / 3。

| CONFIG | Boot 输出 Level | Q limbs | P limbs | 每图 Boot 次数 |
|---|---:|---:|---:|---:|
| 1 | 8 | 41 | 11 | 38 |
| 2 | 16 | 51 | 8 | 19 |
| 3 | 16 | 51 | 7 | 19 |

```bash
# 编译并只测 Config 1
CUDA_ARCH=90 CONFIG=1 bash scripts/profile_resnet20.sh

# 已编译本分支且源码没有变化，跳过编译，重新测 Config 2
CUDA_ARCH=90 CONFIG=2 bash scripts/profile_resnet20.sh profile

# 只编译，不采集
CUDA_ARCH=90 JOBS=8 bash scripts/profile_resnet20.sh build
```

默认使用第一个可见设备。可用 `CUDA_VISIBLE_DEVICES=1` 指定设备。其他架构可设 `CUDA_ARCH=80`（A100）或 `CUDA_ARCH=89`（RTX 4090）。编译和复测时保持相同的 `CUDA_ARCH`，每个架构使用独立的编译目录。

### 复用已有文件

以下路径按需设置。使用本地 Cheddar 二进制权重时不需要安装 ONNX。已存在的 `models/resnet20.bin` 会被自动采用，也可设置 `RESNET_ONNX` 指定用于导出的模型。

```bash
export CHEDDAR_RMM_INCLUDE_DIR=/data/rmm/include
export RESNET_WEIGHTS=/data/models/resnet20.bin
export CIFAR_BIN=/data/cifar-10-batches-bin/test_batch.bin
bash scripts/profile_resnet20.sh
```

## 3. 查看报告

每次运行使用独立的 `validation/resnet20-profile-*/` 目录。终端的 `Results:` 显示本次目录，`Report:` 显示完整报告路径。标准输出为完整报告，进度和路径写入标准错误。

```bash
# 选择最近生成的完整报告
RUN=$(dirname "$(ls -t validation/resnet20-profile-*/report.md | head -1)")
cat "$RUN/report.md"

# 只看六分类时间、百分比和调用次数
cat "$RUN/table.md"

# 使用已有日志和压缩 trace 重建报告，无需 GPU
bash scripts/profile_resnet20.sh report "$RUN"
```

每个配置依次输出四部分。仓库中的[示例报告](docs/resnet20-profile.md)来自 RTX 4080 SUPER，H20 的实测数字请查看本次运行生成的 `report.md`。

| 部分 | 内容 |
|---|---|
| Performance Overview | 独立测得的主图平均值、中位数、设备、参数、Kernel Sum 和调用次数 |
| Kernel Category Breakdown | 六类 kernel 的每图累计毫秒数、占比和调用次数 |
| Operation Classification | 实际执行的 kernel 及其运算说明 |
| Detailed Operation Breakdown | 各操作时间、类内占比和占 Kernel Sum 的比例。BConv 与 IP 进一步按 NVTX 上下文拆分 |

## 4. 测量边界

每组先用第 0 张预热，三组分别测量第 1–2、3–4、5 张，五张等权平均。每组用相同的输入、权重、GPU 和参数启动两个独立进程，均使用 `--main-graph on`、预编码权重和原有多 stream 调度。

1. **Main Graph Latency** 来自关闭 Nsight、NVTX 和逐层计时的进程。输入加密后同步设备，用单调时钟从 stem 卷积前计到 FC 完成并同步所有 stream 后。包含主图内部 CPU 调度、内存操作和等待。排除模型准备、输入加密和输出解密。原始纳秒数记录在 `c*-g*.latency.log` 的 `RESULT.main_graph_ns`。
2. **Kernel Sum** 来自 Nsight Systems 进程。仅累加线性层、Boot、激活和图操作的 GPU kernel，排除预热、输入输出、拷贝及清零。每个并行 kernel 都计入完整时长。百分比以本类总时长或 Kernel Sum 为分母，不能解释为主图延迟占比。

性能构建指定 `CHEDDAR_PLAINTEXT_REFERENCE=OFF`。ResNet20 推理移除了输入、逐层和 FC 的密文解密检查，仅在计时结束后解密一次以读取预测。脚本核对两次运行的预测一致性、参数、Boot 次数和 trace 完整性，并确认所有输出阶段的 kernel 都在主图完成后执行。该核对不代表完整精度验证。单独构建的 `resnet_cifar_reference` 可用于逐层验证，不参加性能测量。

历史 trace 缺少独立主图计时，报告显示 `Not measured (legacy trace)`。新版记录缺失任一组计时日志会报错。

| 分类 | 统计内容 |
|---|---|
| NTT | 正逆变换，含融合的标量乘和 ModDown 修正 |
| BConv | 基转换矩阵乘及内部模约减 |
| IP | 密钥内积、密钥乘累加和 BSFusedKernel |
| Elem-Op | 明文乘累加、逐元素运算和 GSFusedKernel |
| Fused | 同时执行密钥内积和明文乘累加的 BSGSFusedKernel |
| Other | 置换、置换累加、ModUpToMax 等已识别操作 |

每次调用只计入一类。脚本校验参数、Boot 次数、NVTX 关联、逐图调用数和总时长。出现未知 kernel 或采集缺失时会报告错误。编译日志位于 `build/profile-sm90/build.*`，分组运行日志和原始 trace 保存在本次结果目录内。
