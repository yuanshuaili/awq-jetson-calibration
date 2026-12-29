# Jetson AWQ · 端侧低内存校准

[论文 · MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf)　/　[官方实现](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61)　/　[复现指南](docs/reproduction.md)　/　[方法与实验](docs/experiments.md)

**一块能运行量化模型的 8 GB 开发板，能否自己完成校准？** AWQ 在搜索裁剪阈值时，会临时展开每个 token 与每个输出通道的逐元素乘积。本项目用[分组矩阵乘法](jetson_awq/calibration/grouped_clip.py)直接算出点积，再用[分批误差累计](jetson_awq/calibration/opt.py)控制大样本缩放搜索的内存开销。

![Qwen 24 层校准实测。广播与分组耗时分别为 330.93 和 91.77 秒，CUDA 已分配峰值分别为 353.90 和 90.35 MiB。](docs/assets/calibration.svg)

在 Jetson Orin Nano Super 8 GB 上，两种方法各独立运行一次，使用相同的 512 个校准 token。另设 **256 MiB 的 PyTorch CUDA 分配器上限**时，分组实现完成 24 层，广播实现在首层触发 NVML 断言。上图只衡量校准阶段，不能据此推算整机内存或推理吞吐。

## 快速开始

需要 Linux、Bash、Python 3.11 或 3.12，以及与设备兼容的 [CUDA 版 PyTorch](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)。激活环境后，在终端执行以下命令。

```bash
git clone https://github.com/yuanshuaili/awq-jetson-calibration.git
cd awq-jetson-calibration
./reproduce.sh --check
./reproduce.sh smoke
```

**一键运行三组主实验**用 `./reproduce.sh`。默认依次运行 `edge`、`paper` 和 `full`，安装依赖到 `.deps/`，自动下载并校验资源。首次运行建议预留至少 10 GiB 磁盘空间。结果写入 `results/reruns/<时间戳>/`。

| 想验证什么 | 命令 | 首先查看 |
| :--- | :--- | :--- |
| 环境能否完成单层校准 | `./reproduce.sh smoke` | `smoke.json` |
| 同一输入下的时间与内存 | `./reproduce.sh edge` | `qwen_*.json`、`budget_*.json` |
| 论文表 3 与本地独立校准 | `./reproduce.sh paper` | `opt_*.json` |
| Qwen 三种子精度与裁剪基准 | `./reproduce.sh full` | `test_paired_seed*.json` |
| 以上三组正式实验及汇总 | `./reproduce.sh all` | `summary.json`、`full/` |
| OPT 原版搜索与分批搜索对照（单独运行） | `./reproduce.sh compare` | `comparison.json` |

`compare` 会尝试在一次搜索中处理全部 60 条序列，内存压力较大，默认的 `all` 不会启动该测试。

[环境配置、离线运行与中断恢复](docs/reproduction.md) · [实验对照与指标解释](docs/experiments.md)

## 论文复现

选取 AWQ 表 3 的 OPT-1.3B，使用 W3A16、组长 128，在 WikiText-2 的 140 个完整测试块上计算困惑度（PPL，越低越好）。

| 方法 | 论文 PPL | Jetson PPL |
| :--- | ---: | ---: |
| FP16 | 14.62 | 14.6240 |
| RTN | 119.47 | 119.4435 |
| AWQ · 官方搜索参数 | 16.32 | 16.3183 |
| AWQ · Jetson 独立搜索 | — | 16.2849 |

最后一行从浮点权重出发，在板上用 Pile 重新搜索 24 层的参数。两次搜索的校准样本未逐一配对，微小的 PPL 差异不足以说明新方法精度更高。低位宽实验使用模拟量化。

**[OPT 分批搜索对照](docs/experiments.md#opt-13b-端侧校准对照)**　在同一台 Jetson 上，上游整批缩放搜索在首层触发 CUDA 分配器 NVML 断言。每批 4 条的方案完成全部 24 层。独立测量首层 fc1 时，将评分批量从 60 调至 4，CUDA 已分配峰值下降 59.79%，选出的缩放系数相同。

## 项目结构

```text
jetson_awq/
├── calibration/    分组裁剪、缩放搜索与逐层校准
├── evaluation/     Qwen 与 OPT 困惑度评测
├── benchmarks/     裁剪耗时和内存基准
└── assets/         资源获取、断点续传与校验
scripts/            实验编排、恢复与汇总
tests/              无需模型权重的回归测试
data/               固定版本与 SHA256 清单
third_party/        论文基线和上游许可
docs/               实验设计、结果与操作指南
reproduce.sh        统一启动入口
requirements.txt    Python 依赖
```

## 模型与数据

仓库不分发数据集、分词器、模型权重或校准缓存。下列链接指向实验使用的固定版本。

| 实验 | 模型 | 数据与参考参数 |
| :--- | :--- | :--- |
| Qwen | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) |
| OPT | [OPT-1.3B](https://huggingface.co/facebook/opt-1.3b/tree/3f5c25d0bc631cb57ac65913f76e22c2dfb61d62) | [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) · [Pile 验证集](https://huggingface.co/datasets/mit-han-lab/pile-val-backup/tree/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4) · [AWQ Model Zoo](https://huggingface.co/datasets/mit-han-lab/awq-model-zoo/tree/0e923cdca92648b7b07f76c1da5e94e218f69109) |

## 论文与致谢

Ji Lin et al. [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf). MLSys 2024.

感谢 MIT HAN Lab 开源 [llm-awq](https://github.com/mit-han-lab/llm-awq)。仓库保留了[实验所需的上游子集](third_party/llm-awq-local/)及其 [MIT 许可](third_party/llm-awq-local/LICENSE)，[衍生缩放搜索](jetson_awq/calibration/auto_scale_risk.py)也附有[原始许可](jetson_awq/calibration/LICENSE.awq)。各模型与数据集适用各自的使用条款。
