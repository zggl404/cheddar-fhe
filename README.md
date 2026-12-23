# Cheddar · ResNet20 单卡六分类测试

在已有的 Linux CUDA 开发容器内运行。默认使用一张 NVIDIA H20（SM 90），执行 CIFAR-10 ResNet20 密文推理。脚本直接调用 CMake、NVCC 和 Nsight Systems，完成后在终端打印 Markdown 表格，并保存为 `table.md`。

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

## 2. Clone 并一键运行

```bash
git clone --branch cheddar_ntt_bconv --single-branch https://github.com/zggl404/cheddar-fhe.git
cd cheddar-fhe
bash scripts/profile_resnet20.sh
```

首次运行会下载 RMM 22.12 头文件、[ACE ResNet20 模型](https://github.com/ant-research/ace-compiler/blob/65f4493ec7475cfb6a2d9179138655a2a0f0d28f/model/resnet20_cifar10_pre.onnx)和 [CIFAR-10 二进制测试数据](https://www.cs.toronto.edu/~kriz/cifar.html)，校验默认模型和测试集的 SHA-256，导出权重并缓存到 `build/profile-deps/`。缺少 ONNX 和 NumPy 时，脚本会通过 pip 安装到该缓存目录。编译使用 Release、GMP 和 NVTX。

### 选择参数

默认运行 Config 1。三个配置均使用 N = 65536、16384 个 Boot 槽、普通 scale 40 和 CtS / EvalMod / StC = 4 / 8 / 3。

| CONFIG | Boot 输出 Level | Q limbs | P limbs | 每图 Boot 次数 |
|---|---:|---:|---:|---:|
| 1 | 8 | 41 | 11 | 38 |
| 2 | 16 | 51 | 8 | 19 |
| 3 | 16 | 51 | 7 | 19 |

```bash
# 首次编译并依次测试全部配置
CONFIG=all bash scripts/profile_resnet20.sh

# 已完成编译，直接重新采集 Config 2
CONFIG=2 bash scripts/profile_resnet20.sh profile

# 只编译，不采集
JOBS=8 bash scripts/profile_resnet20.sh build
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

## 3. 查看表格

每次运行生成独立的 `validation/resnet20-profile-*/` 目录。终端会显示本次路径，表格列为 NTT、BConv、IP、Elem-Op、Fused、Other 和 Kernel Sum。三行分别是每图平均毫秒数、占总时长的百分比和每图平均 Kernel 调用次数。

```bash
RUN=$(ls -dt validation/resnet20-profile-*/ | head -1)
cat "${RUN}table.md"

# 从已有采集记录重新生成表格，无需 GPU
bash scripts/profile_resnet20.sh report "$RUN"
```

为控制单次 trace 大小，每组先用第 0 张预热，再分别测量第 1–2、3–4、5 张，五张等权平均。仅累加线性层、Boot、激活和图操作的 GPU kernel 时长。重叠执行的 kernel 各自按完整时长计算，排除预热、输入输出、拷贝、清零及明文验证，Kernel Sum 不能用作端到端推理延迟。

| 分类 | 统计内容 |
|---|---|
| NTT | 正逆变换，含融合的标量乘和 ModDown 修正 |
| BConv | 基转换矩阵乘及内部模约减 |
| IP | 密钥内积、密钥乘累加和 BSFusedKernel |
| Elem-Op | 明文乘累加、逐元素运算和 GSFusedKernel |
| Fused | 同时执行密钥内积和明文乘累加的 BSGSFusedKernel |
| Other | 置换、置换累加、ModUpToMax 等已识别操作 |

每次调用只计入一类。脚本校验参数、Boot 次数、NVTX 关联、逐图调用数和总时长。出现未知 kernel 或采集缺失时会报告错误。编译日志位于 `build/profile-sm90/build.*`，分组运行日志和原始 trace 保存在本次结果目录内。
