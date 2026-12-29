[返回首页](../README.md) / [方法与实验](experiments.md)

# 复现指南

## 1. 检查环境

实测设备为 Jetson Orin Nano Super 8 GB，系统为 Linux aarch64，使用 Python 3.12.3、PyTorch 2.12.0+cu132 和 Transformers 4.46.0。其他 CUDA 设备的耗时、内存和受限实验异常类型可能不同。

- 使用 Bash 和 Python 3.11 或 3.12。先按 [NVIDIA 指南](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) 准备适配本机的 CUDA 版 PyTorch。无需编译 TinyChat 内核。
- 联网时需能访问 PyPI 和 Hugging Face。建议至少留出 10 GiB 空间。两个模型约占 3.4 GiB，Pile 压缩文件约占 449 MiB。每轮 OPT 还会生成约 2.25 GiB 的逐层模拟量化权重。
- 以下命令在仓库根目录执行。启动器会将[依赖](../requirements.txt)安装到本地 `.deps/`，保留系统的 PyTorch。已有依赖时可加 `--no-install`。

```bash
./reproduce.sh --help
./reproduce.sh --check
./reproduce.sh smoke
```

`--check` 只检查解释器、PyTorch 和 CUDA 可见性，列出计划阶段。`smoke` 才会加载真实 Qwen 权重并执行一层校准。完成后 `smoke.json` 中的 `partial_layers_no_ppl` 表示单层验证成功。

## 2. 运行实验

```bash
./reproduce.sh all --output-dir results/run-01
```

省略模式等同于 `all`。启动器先准备依赖和资源，执行自动化测试，再串行运行下列实验。每项也可以单独启动，单独运行时输出直接写在本轮目录中。

| 命令 | 内容 | 主要文件 |
| --- | --- | --- |
| `./reproduce.sh edge` | 独立运行两种 Qwen 校准，再分别加上 256 MiB 预算 | `qwen_{grouped,broadcast}.json`、`budget_{grouped,broadcast}.json` |
| `./reproduce.sh paper` | OPT 浮点、RTN、官方 AWQ 复评和本地校准评测 | `opt_{fp16,rtn,official,grouped}.json`、`opt_calibration.json`、`opt_layers/` |
| `./reproduce.sh full` | Qwen 验证集、三个种子的测试集和两种裁剪基准 | `validation_seed42_grouped.json`、`test_paired_seed*.json`、`clipping_benchmark*.json` |

| 选项 | 用法 |
| --- | --- |
| `--python /path/to/venv/bin/python` | 指定带有 PyTorch 的 Python。也可设置环境变量 `COURSE_PYTHON`。 |
| `--output-dir PATH` | 指定尚不存在的目录。相对路径从调用位置解析，默认写到仓库的 `results/reruns/`。 |
| `--offline` | 禁止下载模型和数据。完全离线时需同时使用 `--no-install`。 |
| `--no-install` | 跳过 pip，使用现有依赖。 |

从早期版本迁移时，将 `bash one_click.sh --mode all` 改成 `./reproduce.sh`。旧版无参数启动只运行 Qwen 实验，对应现在的 `./reproduce.sh full`。新的入口也接受 `--mode paper` 等写法。

## 3. 核对结果

先看 `deployment.json` 的 `status` 和阶段退出码，日志在 `deployment.log`。受限实验会单独记录资源异常，即使整套流程成功退出，也需检查两个 `budget_*.json` 的状态和完整层数。

```text
results/run-01/
├── deployment.json
├── deployment.log
├── edge/
├── paper/
├── full/
└── summary.json
```

`all` 自动生成 `summary.json`，含 Qwen 资源对照、OPT 论文复现和输入摘要。可在本轮目录上独立复算。

```bash
RUN=results/run-01
python3 -B -m scripts.summarize --edge "$RUN/edge" --paper "$RUN/paper"
```

[汇总脚本](../scripts/summarize.py)读取同轮 `full/test_paired_seed42.json`，核对 72 个缩放选择和输入摘要，检查 OPT 校准来源、逐层候选和完整测试块，再按逐块负对数似然复算 PPL。三种子精度分别见 `full/test_paired_seed{42,43,44}.json` 的 `metrics` 字段，`awq_broadcast` 对应广播基线，`awq` 对应分组方案。

## 4. 离线准备

在联网的目标环境运行下列命令。只需要 Qwen 时执行第一条资源命令即可。只做 OPT 时依次执行后两条，OPT 准备程序也会获取 WikiText-2 测试集。

```bash
python3 -m pip install --target .deps --no-deps -r requirements.txt
python3 -B -m jetson_awq.assets.qwen
python3 -B -m jetson_awq.assets.opt
python3 -B -m jetson_awq.assets.pile
```

确认资源在对应位置后即可断网运行。

```bash
./reproduce.sh all --offline --no-install
```

| 资源 | 本地位置 | 版本与校验值 |
| --- | --- | --- |
| Qwen 和 WikiText-2 | `data/model/`、`data/{train,validation,test}.parquet` | [来源](../data/sources.json) · [SHA256](../data/hashes.json) |
| OPT 和官方参数 | `data/opt/` 内的模型、分词器及 `opt-1.3b-w3-g128.pt` | [OPT 清单](../jetson_awq/assets/opt.py) |
| Pile | `.cache_pile/val.jsonl.zst` 或已校验的 `data/opt/pile_tokens.json` | [Pile 预处理](../jetson_awq/assets/pile.py) |

[所有模型与数据获取链接](../README.md#模型与数据)。下载器在文件通过 SHA256 校验后才会将其从临时文件改名为正式文件。

## 5. 测试与故障排查

安装好依赖后，可直接运行 CPU 测试，不需要预训练权重或数据集。

```bash
PYTHONPATH="$PWD/.deps" COURSE_PRECISION_ONLY=1 OMP_NUM_THREADS=1 \
  python3 -B -m unittest discover -s tests -v
```

- **预检找不到 CUDA**。检查当前环境中 `torch.cuda.is_available()` 的返回值。多环境下用 `--python` 显式指定解释器，再跑 `smoke` 验证实际算子。本次实测的 PyTorch 构建曾提示 Orin 计算能力 8.7 的兼容性警告，单层实测通过。
- **下载中断**。保留 `.part` 文件并重试。OPT 权重按 32 MiB 分段请求。如果已有正式文件的摘要不符，先把它移到其他位置再重试。
- **单独的 `paper` 运行在最后一次评估中断**。若前三种评估及校准均已成功、逐层权重仍完整且尚无 `opt_grouped.json`，可用 `python3 -B -m scripts.resume /path/to/paper-run` 重跑最后一组评估和校验。续跑日志保存在 `evaluation_resume/`。
- **提交代码**。从干净的 Git 检出目录取源码。运行生成的 `.deps/`、`.cache_pile/`、权重、数据集和 `results/` 均不属于源码。
