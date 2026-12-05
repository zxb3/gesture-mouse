# 单指／双指点击：自训练 RGB 识别分支

本分支正在开发。目标是不使用 MediaPipe 或现成关节识别模型，直接从 RGB 图像序列学习单指点击、双指点击等动作。现有下载客户端与 PDF 仍属于上一阶段基线，尚未替换为本分支模型。

已完成官方样本检查、数据下载及索引核验、分组清单、网络及训练评估入口、小规模真实数据流程检查，以及单帧基线的 50 轮训练。帧特征平均与时序卷积实验已启动，在线鼠标效果尚未验证。

单帧基线使用片段最后一帧，在验证集上选择第 44 轮：accuracy 12.69%、macro-F1 6.75%，单指点击 F1 为 0、双指点击 F1 为 7.41%。该模型不足以接管鼠标；记录保存在 `artifacts/ipn/frame_baseline/`。这个实验针对完整动作类别，不能作为所有逐帧手指状态分类方法的结论。测试集尚未打开用于比较。

## 数据选择与已核查的问题

使用 [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) 官方原始 RGB 帧、`Annot_List.txt` 与 `metadata.csv`，不是 GitHub 中经过处理的 `ipnall.json`。原始列表共 5,649 个片段；固定仓库版本 `2b6972fd08592f949eb561f5c79ee0be708e4bc2` 的 JSON 只有 5,519 个片段，二者不能混用。

- 官方分发的 320×240 RGB 帧共 800,491 张，按其原始时间线使用 1-based、两端包含的片段索引。
- `metadata.csv` 的数量合计 800,505，14 个尾索引在目录中没有对应 JPEG；实际目录含 `desktop.ini`。只统计 JPEG 后，全部标注区间均可匹配，不需要修改动作标签。核查细节见 `artifacts/ipn/summary.json`。
- 官方示例与真实训练图均显示：`G01` 是单指点击，`G02` 是双指点击；同一点击片段包含伸直、弯曲和释放。因此它们是动作片段标签，不能直接作为逐帧的按下状态。
- 新版 IPN HandS 的重采样 640×480 时间线与原始 RGB 帧不同。此次下载的 HandS 标注 ZIP 校验值与固定版本说明不符，已排除出本分支输入；没有使用其关键点或 MediaPipe 预测。

保留全部 14 类（13 种动作＋无手势），避免把双击等含有点击的动作当成负样本。其中 `G01/G02` 计划映射为左／右键；`G08/G09` 为单指／双指双击。其他类别暂保留原始语义，不能将已有客户端的拇指滚动或拖拽能力当作本模型已经学会的动作。

## 划分与输入

保留官方 52 段测试视频；在其余 148 段视频中按命名中的采集者分组留出验证集，seed=42。

| 集合 | 采集者分组 | 视频 | 动作片段 |
| --- | ---: | ---: | ---: |
| 训练 | 30 | 120 | 3,314 |
| 验证 | 7 | 28 | 725 |
| 测试 | 13 | 52 | 1,610 |

分组键由视频名的场景前缀与局部人物编号共同构成；本版本形成 50 组，每组 4 个视频，集合间不交叉。不能只使用局部数字作为全局人物 ID。

每个片段均匀抽取 16 帧，得到 90,211 张唯一抽样图片；短片段允许重复取样。原始全量帧归档保留 SHA-256，但训练只需这些抽样图。时间均匀化针对已标注的整段动作：这是离线动作识别基线，尚不能据此声称在线滑动窗口的延迟、点击成功率或拖拽效果。

## 从零训练的网络与对比

网络实现见 `rgb_model.py`，所有权重随机初始化，不下载预训练权重。空间部分是四级卷积、GroupNorm、SiLU、深度卷积及全局池化，得到 128 维特征。

| 方案 | 时间信息 | 参数量 |
| --- | --- | ---: |
| `frame` | 仅片段最后一帧 | 168,734 |
| `mean` | 对 16 帧特征取平均 | 168,734 |
| `temporal` | 三层因果时序卷积，膨胀率 1/2/4 | 317,342 |

时序层仅使用当前及过去特征；逐时间点 LayerNorm 避免归一化泄漏未来信息。CNN 特征可以逐帧缓存，后续在线验证无需每次重复计算整个窗口。

这些是通用神经网络结构，不宣称为原创网络算法。对比目的在于检验静态外观、跨帧汇聚与动作顺序分别提供多少帮助。三组使用同一清单、输入尺寸和训练设置：160×160、50 epochs、AdamW、初始学习率 0.001、余弦调度、weight decay 0.0005。类别加权交叉熵应对片段数量不均衡。增强在整个片段内保持一致；水平翻转交换 `G05/G06` 左右挥动标签，单／双指点击类别保持不变。

验证 macro-F1 用于选型，并记录参数量和各类别结果。选型冻结后才运行测试评估，重点另看 `G01/G02` 的混淆。高离线准确率不能代替连续动作测试；后续还需测试无指令误触、动作起止、在线延迟和真实操作，并按需要补按下／释放阶段标注。

## 复现数据准备

需要现有 PyTorch、NumPy、OpenCV 环境；本分支不导入 MediaPipe。下载及清单工具只使用 Python 标准库。

```powershell
python fetch_ipn.py
python ipn_data.py --output data/ipn_rgb
python fetch_ipn.py --frames-part 1 2 3 4 5 --extract-to data/ipn_frames
python ipn_data.py --inventory data/ipn_archives --frames data/ipn_frames --output data/ipn_rgb_ready
python -m unittest discover -s tests -v
```

数据准备和实验目录不会覆盖已有输出。已有文件通过校验后复用；`--offline` 禁止联网。首次下载原始帧归档总计约 9.0 GB（8.37 GiB），另需抽样图片空间。失败下载保留 `.partial`，不会当作完整数据使用。

原始元数据中 187 段视频使用右手、13 段使用左手，分布不均衡。镜像增强提供外观变化，但不等于真实左手效果已验证。新模型的左右手能力需单独测量。

## GPU 正式实验

```bash
python train_rgb.py train --manifest data/ipn_rgb_ready/clips.jsonl --frames data/ipn_frames \
  --variant temporal --imgsz 160 --epochs 50 --batch 16 --workers 4 --device cuda:0 \
  --output runs/rgb/temporal_seed42
```

在原训练服务器可使用顺序占用一张 GPU 的作业数组，避免同时占用多张卡：

```bash
mkdir -p logs
job=$(sbatch --parsable train_rgb.slurm)
sbatch --dependency=afterok:$job evaluate_rgb.slurm
```

如服务器无法直接下载 Google Drive，可在本机运行 `python package_ipn.py`，将生成的数据包与代码转移到服务器，在项目根目录解压。数据包仅包含抽样 RGB、清单与来源元数据，不放入 Git 仓库。

`evaluate_rgb.slurm` 先通过 `select_rgb_model.py` 冻结验证集选型，再分别报告三组的测试结果。单独评估示例：

```bash
python train_rgb.py evaluate --manifest data/ipn_rgb_ready/clips.jsonl --frames data/ipn_frames \
  --checkpoint runs/rgb/temporal_seed42/best.pt --split test --batch 16 --device cuda:0 \
  --output runs/rgb/temporal_test
```

CPU 可用于流程检查，但完整训练优先使用服务器 GPU。`runs/rgb_pipeline_smoke` 只是在 14 个训练片段和 14 个验证片段上跑一轮、确认保存及加载流程，不是可用模型，不纳入准确率对比，也不参与正式选型。

训练服务器离线时，也可以顺序运行完整实验：

```powershell
python run_rgb_experiments.py --device cpu --workers 2 --threads 4 --batch 16
```

此入口会跳过参数匹配且已完成的实验，恢复有 `last.pt` 的中断实验；全部训练成功后再冻结验证集选型，随后评估测试集。状态写入 `runs/rgb/experiment_status.json`，各阶段有独立日志。锁文件防止重复启动正在运行的任务，训练源文件发生变化时停止后续阶段，避免混合不同实现的结果。

每轮原子保存模型、优化器、学习率调度器、随机数状态、历史与已选最佳模型。单独恢复可运行原训练命令并加 `--resume`；训练总轮数、batch、清单等关键设置必须一致。中断恢复已经通过“两轮连续训练”与“训练一轮后恢复”的参数一致性检查。跨设备恢复仍需记录设备变化，不能承诺 CPU/GPU 的逐位一致。

## 仅预览的在线入口

`demo_rgb.py` 可在不导入 MediaPipe、不发送鼠标输入的情况下检查模型输出。它缓存过去的 CNN 特征；时序窗口未填满或置信度不足时显示等待／不确定。

```powershell
python demo_rgb.py --weights runs/rgb/temporal_seed42/best.pt --camera 0 --events runs/rgb_preview.jsonl
python demo_rgb.py --weights runs/rgb/temporal_seed42/best.pt --video sample.avi --headless --metrics runs/rgb_video.json
```

预览默认每 100 ms 采一帧，真实窗口时间与离线均匀抽样仍有差异，因此这里只是联调入口。正式接入左右键之前，需要连续视频误触与动作起止验证；不能将片段分类分数直接当作可用鼠标能力。

## 来源

- Benitez-Garcia 等，IPN Hand，ICPR 2020：[论文](https://arxiv.org/abs/2005.02134)；[官方数据](https://gibranbenitez.github.io/IPN_Hand/)。数据许可 CC-BY-4.0。
- [固定版本 IPN HandS 时间线说明](https://github.com/GibranBenitez/IPN-hand/blob/2b6972fd08592f949eb561f5c79ee0be708e4bc2/README_HandS.md)，用于核查版本，不作为本分支训练标注。
- Bai 等，TCN：[原始论文](https://arxiv.org/abs/1803.01271)。本项目自行实现小型因果卷积模块。
