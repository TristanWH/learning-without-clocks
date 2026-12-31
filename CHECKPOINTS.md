# 代码和权重使用指南

主 ZIP 包含 8 个数据集的 114 份权重、完整的 SHD 单层四臂分类头与训练入口、模型定义、配置以及 14 库结果记录。解压后可离线核验，推理时需要按协议准备输入。原始数据、逐例标签与训练缓存不随包分发。

## 完整版和独立扩展

使用 SHD 单层四臂、单银行双层、Gesture、N-Cars、HAR、P12、NinaPro TCN、BTS3 和 STAG 教师时只需要本 ZIP。其他模型的源码也已随包提供。完整归档另含 SHD 三银行和五折模型、DVS-Lip 整词与 500 ms 的四族五折、SSC、WISDM 和 Speech Commands v2，共增加 138 份权重及估计器。BioTac Basic 和 NeuTouch 保留代码入口与结果记录。

要得到包含全部 252 份的完整 ZIP，请下载[扩展权重下载目录](https://drive.google.com/drive/folders/1Km9Tgh5fFgt5K6V2mxFckBfjvlStB1iu)中的所有 45 个编号分卷到同一个目录。若云盘自动打包下载，请先解压云盘生成的外层压缩包，保留 .001 至 .045 的连续原文件名。进入主包的 learning-without-clocks 目录执行下列命令，将参数换为分卷所在目录。脚本只用 Python 标准库，不联网、不修改已有权重，输入与输出目录可分开指定。

```bash
python scripts/restore_full.py "/path/to/parts"
```

完整 ZIP 写入主包根目录的上一级，可用 `--output-dir` 指定其他已存在的目录。写出前预留至少 4.34 GiB。追加 `--check-only` 可验证全部分卷及整包字节而不保存整包。若已有原本的完整版 ZIP，无需下载扩展。也可使用 7-Zip 从 .001 解压扩展文件到一个新目录，获取额外的模型。

- 完整版文件名 `Learning-Without-Clocks_Code_and_Selected_Weights_20261229.zip`
- 完整版大小 4,650,778,981 字节，SHA-256 `dd8ecb14c0ec682ff4a4e67e6591dfa0c73f496f72a8a6ac272800ccb0e1a047`
- `distribution/full.json` 记录分卷哈希、完整 ZIP 中各个权重的字节位置和长度。`distribution/zip_metadata.bin` 保存完整 ZIP 除权重以外的原始字节，以便跨平台还原相同 SHA-256。
- 完整版中 248 份 PyTorch 权重已用 CPU 合成输入核验。其余 4 份包括 SSC 原版 wide、两个 WISDM scikit-learn 估计器与一个手机参数包，均按原文件哈希核验。仅在受信任环境使用 pickle。所有成绩来自既有归档，打包期间未重跑正式测试。

## 快速开始

解压后进入 `learning-without-clocks`。下载包使用 ZIP64，请在支持大文件的文件系统上解压。Python 3.9 以上，推荐使用独立环境。

```bash
python -m pip install -e ".[test]"
python scripts/verify_checkpoints.py --checkpoint-root checkpoints
python scripts/smoke_pretrained.py
python scripts/smoke_pretrained.py --all
python scripts/recompute_public_tables.py
```

第三行只运行 SHD 四臂的 seed 23。第四行逐文件校验 SHA-256，加载全部 114 个 PyTorch 文件并执行 CPU 合成输入前向。最后一行从汇总回执复算表格和配对区间。以上命令无需原始受试者数据。训练 SHD 的数据准备、预算和命令详见 [SHD Config A](benchmarks/audio_spiking/SHD_CONFIG_A.md)。

## 按研究问题找权重

下表路径均相对 `checkpoints/`。数字来自归档协议，分数所属的完整系统可能还使用输入变换、其他折或外部实现。归档主表与独立消融的模型口径分列。

| 目录 | 文件数 | 包含内容与使用范围 |
|---|---:|---|
| shd/config_a_44ep | 12 | ADD、TM-Sym、EWS-2、TM-Dir 各 3 个种子 23、1、2。复核单层机制差异，保留 3,168 → 256 → 20 分类头 |
| shd/r6_depth | 6 | 2L1B 双层单银行 ADD 和 TM-Dir，三种子。其他深度对照见完整版 |
| dvs_gesture | 21 | R6 四臂 12 份，累计快照 ADD/CFE 6 份，R9 静态支路 3 份。251/264 对应全片组合。配置见 configs/dvs_gesture |
| ncars | 6 | 同预算标准 CFE、ADD 各三种子。主结果 8,127/8,607，使用标准卷积头 |
| uci_har | 42 | Yaw ADD/CFE 各三种子 × 七折。ADD 的 2,820/2,947 对应冻结组合 |
| physionet2012 | 18 | ADD、CFE、GRU、Decay-GRU、Grouped-GRU、GRU-D 各三种子。两队列共用。ADD 的两队列 AUROC 分别为 82.67% 和 84.29% |
| bts3 | 1 | 三指单次载荷头，812/920 |
| mit_stag | 6 | 正反向各三种子的 548 触点教师，用作全阵列参照。稀疏学生未随包提供 |
| ninapro_db2 | 2 | 两个标准人内跨重复 TCN 对照，保留 SHA 前缀区分。跨人迁移的分类器未随包提供 |

## 最小加载示例

```python
import numpy as np
import torch
from lwc.pretrained.loader import records, load
from benchmarks.audio_spiking.shd_config_a.model import prepare, scan_input, SCALES

row = next(r for r in records() if r["tag"] == "SHD_control/TM-Dir" and r["seed"] == 23)
net = load(row)
stream = prepare(np.array([8, 9, 8, 10]), np.array([0, 70, 70, 200000], dtype="i8"), 1000000)
with torch.inference_mode():
    logits = net([scan_input(stream, SCALES)])
print(logits.shape)  # 1 x 10 x 20
```

- [逐文件索引](checkpoints/INDEX.csv) 提供种子、折、用途、字节数和哈希。[机器可读清单](checkpoints/CHECKPOINT_MANIFEST.json) 同时记录源文件哈希和交付文件哈希。旧版训练回执的哈希应与 source_sha256 比较。
- [逐模型调用](scripts/smoke_pretrained.py) 给出各架构合成输入和维度示例。SHD 事件输入为微秒和 700 个通道，Gesture R6 为微秒与 x、y、极性。部分模型从已准备的特征开始，例如 N-Cars 用 32 通道空间图。实际复现需按原协议准备数据、训练折归一化、时间网格与融合步骤。未捆绑原始数据、私有缓存、逐例真值或训练机器配置。
- `load()` 返回评估模式的模型或读出头。缓存外的变换由调用者按原协议施加。Gesture 的 stats、bias 和 STAG 的中心化系数与模型同文件保存，可用 `torch.load(..., map_location="cpu", weights_only=True)` 读取。CPU 合成检查只确认接口和有限输出，不能据此断言与原 GPU 完全逐位一致。
- 所有 PyTorch 文件都以 `weights_only=True` 读取。三个 TM-Dir 旧训练快照仅提取 model，六个 Gesture 文件将 NumPy 统计量转为相同数值的张量，已逐项比对。其余文件原样保存。
- 代码版本与权重清单相互独立。原始注册记录只供追溯，未被替换为新的实验锁。DVS-Lip 的 MSTP 源文件及 Apache 2.0 许可见 [上游说明](lwc/pretrained/upstream/ORIGIN.md)。若公开分发权重，请另核对各数据集及基线的授权范围。
