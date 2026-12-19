# 现有 IPN 训练视频的关节伪标注扩充

这一轮只扩充和整理数据，不启动新的骨架或动作模型训练，也不要求采集新视频。

已完成并验证：121,815 张预测记录，其中新增预测 68,854 张。几何筛选后有 93,892 张候选，按原动作分层导出 **23,040 张图片／标签对**：训练 18,432 张、内部验证 4,608 张。所有导出文件 SHA、68 数值标签格式、原 TRAIN 来源和 24/6 人物隔离均通过校验。可先在线查看[各类概览](artifacts/ipn/pose_expansion_20261201/overview.jpg)、[点击序列](artifacts/ipn/pose_expansion_20261201/click_sequences.jpg)和[待关注样例](artifacts/ipn/pose_expansion_20261201/needs_review.jpg)。

完整数据保存在项目本地：

```text
data/ipn_pose_expanded_20261201/
  preview/index.html        离线可筛选骨架预览，双击打开
  preview/overview.jpg      14 类原动作的骨架概览
  preview/click_sequences.jpg  单击／双击连续采样帧
  preview/needs_review.jpg  漏检、出界或其他待关注样例
  images/train/            姿态训练图片
  labels/train/            对应 YOLO 21 点标签
  images/val/              姿态内部验证图片
  labels/val/              对应标签
  sample_manifest.jsonl    每张导出图片的原动作类别、人物、帧号、来源和 SHA
  frame_quality.jsonl      全部请求帧的筛选结果；漏检不标为确认背景
  teacher_cache/           所有请求帧的 MediaPipe 预测及缺失掩码
  dataset_audit.json       最终数量、分组、筛选统计和指纹
```

## 扩充规则

只处理原有 IPN TRAIN 的 30 组人物、3,314 段动作。保留此前固定的 24 组姿态拟合人物和 6 组姿态内部验证人物。这里的 `val` 是从原 TRAIN 内部分出的姿态验证，原动作验证的 7 组人物和原 TEST 人物没有加入。

每段保留已有 16 个抽样点，再并入 24 个均匀采样点；G01/G02/G08/G09（单指单击、双指单击、单指双击、双指双击）并入 48 个采样点。对短片段去除重复帧号。共请求 121,815 张图片，复用 52,961 张原预测，新增 68,854 张独立 IMAGE 模式 MediaPipe 0.10.35 预测。

先从本机已有的五份原始压缩包中解出缺少的新帧，校验压缩包 SHA，不另找替代版本或改变原视频时间线。保留旧预测来源和新推理环境信息；它们使用同一个冻结的 MediaPipe 模型。

导出筛选检查有限坐标、已观测手部、至少 17/21 点在图像内、掌部尺度至少 8 像素、框最小边至少图像的 2%。出界点裁剪后设 visibility=0；其余点设 2。这个 visibility 是伪标注中的“点在图像内”标记，不是人工确认的可见性或遮挡真值。

按原动作分层、固定哈希选择，优先保留上一轮样本。普通类别每类姿态 train/val 上限为 1,024/256 张，点击相关四类上限为 2,048/512 张。完全相同 JPEG 按 SHA 去重，跨姿态集合重复时由内部验证持有。最终数量以 `dataset_audit.json` 为准。

## 标签含义与抽查

每个 `.txt` 每行是一个手：`0 bbox_x bbox_y bbox_w bbox_h`，后接 21 组 `x y visibility`，一共 68 个数。类别 `0` 表示 **hand**；这些是训练骨架定位模型的标签。

G01 等动作信息保存在 `sample_manifest.jsonl` 和预览页面中，来自原 IPN 动作片段注释。一个点击片段中包含手指伸展、弯曲和恢复，因此不能把其中每张图都当成“鼠标正在按下”。这一轮没有自动生成用户个人弯指规则的逐帧真值。

MediaPipe 预测仍是伪标注。通过几何检查不保证指尖定位正确，预览中的待关注样例也不是已修正标签。可先在 `preview/index.html` 中选 G01、G02、G08、G09 和“仅新增预测”，观察指尖位置、弯曲时的关节位置，以及框是否完整包住手。

## 复现

在项目根目录，使用安装了 `requirements/requirements-mouse-data.txt` 的标注环境：

```powershell
.\.capture-venv\Scripts\python.exe experiments/legacy_pipeline/expand_ipn_pose.py run
.\.capture-venv\Scripts\python.exe experiments/legacy_pipeline/export_expanded_pose.py
.\.capture-venv\Scripts\python.exe experiments/pose/validate_expanded_pose.py
```

请求清单、源文件指纹、原压缩包记录和分块预测检查点保存在数据目录。标注过程可继续同一份未变更的计划；完成的数据集不覆盖。默认使用 4 个标注工作进程，没有提交 GPU 训练任务。

公开仓库只保存代码、统计和少量抽查预览，完整图片、标签、预测缓存留在本地 `data/`。本轮审查记录见 `artifacts/ipn/pose_expansion_20261201/`。
