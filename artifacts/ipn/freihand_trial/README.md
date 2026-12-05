# FreiHAND 独立监督对照 · 已完成

主作业 `231004` 完成 15 轮 FreiHAND 监督、15 轮匹配 IPN 场景适配，以及两组各 50 轮 TCN。补充诊断作业 `231107` 测量旧版最终骨架模型在同一 FreiHAND 姿态验证集上的指标；不训练、不选型、不更改主动作结果。

## 结果

相同 725 段 IPN 动作验证、相同 176,910 参数 TCN 和 seed 42：

| 方案 | accuracy | macro-F1 | G01 单指 F1 | G02 双指 F1 |
| --- | ---: | ---: | ---: | ---: |
| 旧 YOLO＋IPN 适配 | 75.03% | 70.62% | 42.86% | 62.07% |
| FreiHAND 后直接训练 TCN | 59.03% | 54.73% | 28.57% | 40.00% |
| FreiHAND＋相同 IPN 适配 | 72.55% | 69.87% | 48.15% | 60.87% |

单指只从 12/28 增加到 13/28 正确分类，precision 从 42.86% 到 50.00%。双指从 18/28 增加到 21/28 正确分类，但假阳性从 12 到 20，precision 从 60.00% 降到 51.22%。这轮是小幅、混合的变化，旧版继续作为推荐基线；没有实机误点击率或点击延迟结论。

独立 FreiHAND 姿态验证 mAP50：初始化模型 2.64%、旧 IPN 适配模型 3.19%、FreiHAND 监督后 23.42%、FreiHAND 再经 IPN 适配后 8.34%。后续适配抵消了部分独立监督收益；仅提高静态姿态指标没有带来整体动作提高。

## 数据和核对

- 官方 FreiHAND v2 训练／evaluation ZIP 全量下载，SHA 随 `data/freihand_archives/` 记录；没有已知上游整包 SHA，训练标注内容另与此前抽查版本核对，所用 ZIP 成员 CRC 校验。
- 固定抽取 8,192 个原始训练样本、每个一个背景版本，另用 1,024 个官方 evaluation 样本作姿态验证。没有将四版本跨集合随机拆分，也不宣称按人物完全隔离。
- 2,048 张固定公开训练回放；IPN 适配沿用原 3,556／895 图和固定 24/6 TRAIN 人物划分。
- 原动作 VAL 人物不用于骨架拟合或骨架选型，不增加新 IPN TEST 评估；新扩充的 23,040 张 IPN 姿态图本轮未用。
- FreiHAND 姿态验证图与旧公开 TRAIN 18,188 图的精确 JPEG SHA 重复为 0；没有据此声称排除了所有近重复。
- 100 项本地检查通过，源文件、结果包、姿态权重及两组分类器 SHA 核对通过。旧版两个模型文件 SHA 保持不变。
- 新导出在未导入 MediaPipe 的环境完成 CPU 视频回放，不发送系统鼠标输入；只是软件集成检查。

## 入口

训练协议见仓库根目录 `FREIHAND_README.md`；主要结果见 `runs/freihand_comparison.json`、[对照图](validation_comparison.png)、`local_validation.json`。`source/` 是服务器执行时的源码快照。独立数据上的原图骨架比较保留在本机 `output/freihand_pose_comparison.jpg`，不随仓库分发原数据图片。

实验权重：`models/yolo_pose_freihand/`；推荐基线仍为 `models/yolo_pose_domain/`。

下一组应分别比较适配中回放 FreiHAND 独立标注、关节运动和角度变化特征；不能根据这次单 seed 小样本结果宣称新方案普遍更好。
