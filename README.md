# 在 Jetson 上低内存校准 AWQ

**模型能在 8 GB 的开发板上运行，能否也在同一块板上重新校准？** 本项目复现 AWQ，并通过分组矩阵乘法减少裁剪时的临时内存，通过分批计算缩放误差支持较大的校准集。实验在 Jetson Orin Nano 上完成，覆盖 Qwen2.5-0.5B 和 OPT-1.3B。

- 复现论文为 Lin 等人的 [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf)，MLSys 2024。选取表 3 的 OPT-1.3B、W3-g128 配置。
- 对照代码来自 [MIT HAN Lab 官方 llm-awq](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61)。本仓库附带实验所用的最小 Python 子集。
- 仓库只提供代码、获取资源所需的版本与校验值、测试和许可。**数据集、分词器、模型权重、官方参数缓存和生成的逐层权重均需在本地准备**。默认联网运行会自动获取所需文件。

## 快速开始

使用 Linux、Bash、Python 3.11 或 3.12，以及已安装可用 CUDA 版 PyTorch 的环境。实测平台为 Jetson Orin Nano Super 8 GB、Linux aarch64、Python 3.12.3、PyTorch 2.12.0+cu132、Transformers 4.46.0。Jetson 上应使用适配本机系统的 [NVIDIA PyTorch 环境](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)。已有环境能完成 GPU 运算即可，无需编译 TinyChat 内核。

先激活准备好的 Python 环境，再执行以下命令。

```bash
git clone https://github.com/yuanshuaili/awq-jetson-calibration.git
cd awq-jetson-calibration
export COURSE_PYTHON="$(command -v python3)"
bash one_click.sh --mode all --check
```

预检只检查解释器、PyTorch 和 CUDA 可见性并列出步骤。首次使用建议先跑一次真实权重的单层检查，再按需要启动整套实验。

```bash
bash one_click.sh --mode smoke
bash one_click.sh --mode all
```

**一条命令完整复现**可直接运行 `bash one_click.sh --mode all`。省略 `--mode` 时默认只跑 `full`。如终端的默认 Python 不是目标环境，传入 `--python /path/to/venv/bin/python`。首次联网需要能访问 PyPI 和 Hugging Face，建议至少留出 10 GiB 磁盘空间。Qwen 和 OPT 权重合计约 3.4 GiB，Pile 压缩文件约 449 MiB，每轮 OPT 还会写出约 2.25 GiB 的模拟量化层。

启动器使用 pip 把 [运行依赖](requirements-bootstrap.txt) 安装到仓库的 `.deps/`，保留原有 PyTorch。随后检查资源、运行测试并串行执行实验。每次都新建 `results/reruns/<时间戳>/`。使用 `--output-dir /path/to/new-run` 可以指定一个尚不存在的目录。

## 实验模式与输出

| 模式 | 运行内容 | 主要输出 |
| --- | --- | --- |
| `smoke` | Qwen 单层前向、校准与模拟量化 | `smoke.json` 中的 `partial_layers_no_ppl` 表示单层验证完成 |
| `edge` | 两份独立的 Qwen 24 层校准，以及两份 256 MiB 预算实验 | `qwen_{grouped,broadcast}.json`、`budget_{grouped,broadcast}.json` |
| `paper` | OPT 浮点、RTN、官方 AWQ 复评，再用 Pile 独立校准并测试 | `opt_{fp16,rtn,official,grouped}.json`、`opt_calibration.json`、`opt_layers/` |
| `full` | Qwen 三种子配对实验、验证集实验、裁剪函数基准 | `test_paired_seed{42,43,44}.json`、`validation_seed42_grouped.json`、`clipping_benchmark*.json` |
| `all` | 依次执行 `edge`、`paper`、`full`，共用一次安装和测试 | 三个同名子目录和汇总前两组的 `summary.json` |

每轮根目录的 `deployment.json` 记录命令与退出码，`deployment.log` 保留标准输出及报错。重点检查各 JSON 的 `status`、实际层数和测试块数。压力测试允许记录到预期的资源异常，启动器成功退出不代表两种方法都在限额下完成。

整套运行后可根据原始记录重新核算。将 `RUN` 指向本轮输出根目录。

```bash
RUN=results/reruns/替换为实际目录名
"$COURSE_PYTHON" -B summarize_edge.py --edge "$RUN/edge" --paper "$RUN/paper"
```

该命令读取同轮 `full/test_paired_seed42.json`，核对 Qwen 的 72 个缩放选择、输入摘要和预算结果，再检查 OPT 的校准来源、每层候选与完整测试块，按逐块负对数似然复算困惑度。三种子结果分别见 `full/test_paired_seed*.json` 的 `metrics` 字段，`awq_broadcast` 是广播基线，`awq` 是分组方案。

## 模型和数据获取

下面的链接指向固定版本。启动器下载前会检查现有文件，下载后校验 SHA256。使用这些资源时请查阅对应仓库的许可和使用条件。

| 资源及获取链接 | 用途 | 本地路径 |
| --- | --- | --- |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Qwen 原始权重、配置与分词器 | `data/model/` |
| [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | Qwen 校准、验证和测试，OPT 仅使用测试划分 | `data/{train,validation,test}.parquet` |
| [OPT-1.3B](https://huggingface.co/facebook/opt-1.3b/tree/3f5c25d0bc631cb57ac65913f76e22c2dfb61d62) | 论文同模型复现与独立校准 | `data/opt/` |
| [AWQ Model Zoo](https://huggingface.co/datasets/mit-han-lab/awq-model-zoo/tree/0e923cdca92648b7b07f76c1da5e94e218f69109) | 仅官方 AWQ 参数复评使用 | `data/opt/opt-1.3b-w3-g128.pt` |
| [Pile 验证集备份](https://huggingface.co/datasets/mit-han-lab/pile-val-backup/tree/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4) | 独立搜索 OPT 校准参数 | `.cache_pile/val.jsonl.zst`，预处理后为 `data/opt/pile_tokens.json` |

Qwen 和 WikiText 的固定版本见 [sources.json](data/sources.json)，逐文件摘要见 [hashes.json](data/hashes.json)。OPT、官方缓存和 Pile 的校验值分别见 [prepare_opt.py](prepare_opt.py) 和 [prepare_pile.py](prepare_pile.py)。

### 离线运行

如要预先准备全部资源，在已配置 PyTorch 的联网环境执行以下命令。资源应放在目标机器上对应的目录，切勿提交到 Git 或课程代码包。

```bash
"$COURSE_PYTHON" -m pip install --target .deps --no-deps -r requirements-bootstrap.txt
"$COURSE_PYTHON" -B prepare_assets.py
"$COURSE_PYTHON" -B prepare_opt.py
"$COURSE_PYTHON" -B prepare_pile.py
bash one_click.sh --mode all --offline --no-install
```

`--offline` 禁止资源下载，`--no-install` 跳过 pip。只运行 `paper` 时可跳过 `prepare_assets.py`，只运行 Qwen 时只需该脚本。离线使用 OPT 时，可保留已校验的 `pile_tokens.json` 或从本地缓存的压缩文件重建。

## 方法与代码对照

1. **分组点积裁剪。** [上游广播基线](third_party/llm-awq-local/awq/quantize/auto_clip.py) 分块计算权重与激活的四维乘积，再消去组内维度。[分组实现](src/grouped_clip.py) 把量化组当作批次，用 `torch.bmm` 直接求组内点积。以 Qwen 向下投影为例，64 个输出通道 × 512 个 token × 38 组 × 128 个 FP16 数的临时乘积占 304 MiB，归约后的输出只有 2.375 MiB。布局转换、量化和误差计算仍需额外空间。两种求和在实数下等价，浮点舍入可能改变阈值。
2. **分批缩放搜索。** [OPT 本地校准](opt_calibrate.py) 每次处理 4 条完整序列，累计候选误差后按总元素数求平均，保留全部 30,720 个 token。宽度 8192 的单份 FP32 差值缓冲从形状推算的 960 MiB 降至 64 MiB。参考输出和激活仍占内存，裁剪按上游规则等距取 512 行。
3. **尾部风险消融。** [候选选择](src/risk_search.py) 和 [缩放搜索适配](src/auto_scale_risk.py) 保留局部平均误差在最优值 1.02 倍内的候选，再最小化误差最高 10% token 的平均误差。另设仅优化尾部的对照。
4. **独立验证。** [资源对照](edge_calibrate.py) 从浮点权重独立执行两种校准。[匹配清理基准](benchmark_clipping_matched.py) 让两种函数使用相同的垃圾回收和缓存清理条件。[OPT 评估](eval_opt.py) 逐层加载，在相同 token 上计算各个测试块的损失。

## Jetson 参考结果

下列为项目已有实测，供复现时核对数量级。困惑度（PPL）越低越好。低位宽结果采用量化再反量化的浮点模拟，不能据此推断打包后的推理吞吐或功耗。

### 论文表 3 对照

OPT-1.3B 使用 W3A16、组长 128。WikiText-2 测试集按 2048 个 token 分块，保留全部 140 个完整块，合计预测 286,580 个位置。

| 方法 | 论文 PPL | Jetson PPL |
| --- | ---: | ---: |
| FP16 | 14.62 | 14.6240 |
| RTN | 119.47 | 119.4435 |
| AWQ，官方搜索参数 | 16.32 | 16.3183 |
| AWQ，在 Jetson 独立搜索 | — | 16.2849 |

独立搜索使用 Pile 的 128 条有效样本，共 60 × 512 个 token，完成 24 层，耗时 391.28 秒，含逐层写出及校验。CUDA 已分配峰值为 1873.28 MiB。官方缓存和本地搜索未经逐样本配对，0.205% 的 PPL 差距不能单独归因于裁剪改写。

### 同一 Qwen 输入下的资源对照

Qwen2.5-0.5B 使用 W4A16、组长 128。资源实验固定种子 42 和 4 × 128 个训练 token，独立进程各测一次，先分组后广播。整轮时间覆盖加载、前向、搜索、裁剪和模拟量化，排除下载、权重写出和 PPL 评估。

| 指标 | 广播 | 分组 |
| --- | ---: | ---: |
| 24 层校准时间 | 330.93 s | 91.77 s |
| PyTorch CUDA 已分配峰值 | 353.90 MiB | 90.35 MiB |
| 进程峰值 RSS | 2248.16 MiB | 1676.51 MiB |
| 256 MiB 分配器预算下完成层数 | 0/24 | 24/24 |
| 三种子测试 PPL 均值 | 35.0597 | 35.0344 |

本次整轮耗时比为 3.61 倍，CUDA 已分配峰值降低 74.47%。不限额时两版均完成。受限广播在首层门控投影裁剪时触发 NVML 内部断言，记录为 `budget_nvml_error`，与标准 CUDA OOM 分开。256 MiB 是人为设置的 PyTorch CUDA 分配器上限。Jetson 使用统一内存，CUDA 分配量和 RSS 不可相加。

精度实验使用种子 42、43、44 分别抽取校准样本，固定测试集前 64 个长度 128 的块，共预测 8128 个位置。TR-AWQ 与仅优化尾部的平均 PPL 分别为 35.1698 和 35.1893，未见稳定提升。两个模型使用的分词器和上下文不同，PPL 只在各自表内比较。

## 测试和故障排查

准备好依赖后，可在不下载数据集或模型的情况下执行测试。

```bash
PYTHONPATH="$PWD/.deps" COURSE_PRECISION_ONLY=1 OMP_NUM_THREADS=1 \
  "$COURSE_PYTHON" -B -m unittest discover -s tests -v
```

- **预检看不到 CUDA**。先检查所选解释器下的 `torch.cuda.is_available()`，再跑 `smoke` 确认实际算子可用。实测的 PyTorch 构建对 Orin 的计算能力 8.7 发出过兼容性警告。
- **下载中断或摘要不符**。保留 `.part` 后重新执行对应准备脚本。OPT 的大权重按 32 MiB 分段请求。正式文件摘要不符时应先隔离该文件，再重新获取。
- **只在最后一组 OPT 评估时中断**。对于单独的 `paper` 运行，如果前三组评估和本地校准已完成、仍有逐层权重且没有 `opt_grouped.json`，可运行 `"$COURSE_PYTHON" -B resume_paper_evaluation.py /path/to/paper-run`。它会重新执行整组评估及校验，在 `evaluation_resume/` 保留日志。
- **运行后需要提交代码**。从干净的 Git 检出目录取源码。请勿把运行后生成的 `data/model/`、`data/opt/`、Parquet 文件、`.cache_pile/`、`.deps/`、`results/` 或 `artifacts/` 一起上传。

## 来源与许可

[随附基线](third_party/llm-awq-local/) 中的 `auto_clip.py`、`auto_scale.py`、`quantizer.py`、`qmodule.py` 和 `utils/module.py` 与上述官方固定提交逐文件一致，保留 [MIT HAN Lab 许可](third_party/llm-awq-local/LICENSE)。包初始化文件仅用于隔离本实验所需的模块。[衍生缩放搜索](src/auto_scale_risk.py) 保留[上游许可](src/LICENSE.awq)。本项目只使用这些模块的模拟量化路径，完整 TinyChat 推理请参考官方仓库。模型、数据集与第三方依赖的许可分别由各来源规定。
