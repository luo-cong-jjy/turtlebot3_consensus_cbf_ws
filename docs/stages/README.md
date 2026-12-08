# 阶段来源与保留范围

本仓库保留当前 CV 源码以及两个静态阶段标签，原始大型实验数据和完整工程归档位于本地独立保留目录。

- `teacher/static-2026-10-20-r04`：8 项核心执行源码与当时静态 180 秒快照逐项 SHA 一致；其余通用源码／资产由保留工程补齐。
- `teacher/static-2026-10-21-r05`：控制器、leader、结果脚本、launch 等与动态改造前原始静态备份一致；共享优化器与 20 日已验证原件一致。`cbf_mpc_core.py` 的默认半径依据当时记录的单行 `.4 -> .5` 差异恢复。不是整个工作站的逐字原始镜像。
- `baseline/cv-dynamic-2026-10-24`：已验证动态算法的初始本地源码提交；标签于 10 月 26 日归档时创建，日期表示算法阶段。

静态恢复工作空间已独立构建，并通过 14 项适用数值检查；未在恢复时重跑完整 180 秒。CV 副本独立构建和 37 项检查通过，ROS 包定位核验正确。

两个 `static*_provenance.json` 保留关键文件来源和 SHA；`cv_dynamic_validation.json` 保留单次验证摘要。SHA 清单只能关联对应版本，不能把不同参数、不同半径的结果混为同一实验。

不发布内部恢复复制态标签。默认忽略实验输出；本地保留的失败记录没有删除。正式论文性能比较仍需统一评价口径并增加重复试验。

## 2026-11-01 研究阶段

- `stage/metrics-v2-2026-11-01`：误差时标及上一采用规划记录，保留原 CV 控制数学；独立阶段归档。
- `baseline/before-ca-2026-11-01`：开始 CA 前的 CV+schema 2。
- `stage/ca-prediction-validation-2026-11-01`：可切换 CA、变速场景、61 项检查与单机四组 CV/CA 对照。默认 CV；包含未通过的 CV 加速案例与 CA 减速代价。

[CA 技术说明](../ca_prediction.md)、[有限验证摘要](ca_prediction_validation.json)、[论文后续工作及失败分析](ca_prediction_research_notes_2026-11-01.md)。CA 五机及实物实验尚未验证。

- `experiment/singer-guidance-ablation-2026-11-01`：Singer／真实测量回放／速度坐标候选及14次有限验证；70项检查通过，3次终端跟踪未通过。默认CV与原引导，完整负结果见 [阶段报告](singer_ablation_research_notes_2026-11-01.md)。该标签是研究实验阶段，不表示所有候选已成为推荐方法。

- `experiment/reliability-seeded-2026-11-01`：延迟评分与平滑专家选择、固定种子和完整因果重建。79 项检查，18 次主试验＋1 次预定重复，候选未形成整体优势。默认 CV；[阶段报告](reliability_seeded_research_notes_2026-11-01.md)。

- `experiment/progress-reference-v3-2026-11-02`：f18442d 冻结 V3、18 次试验和负净距重复，源码另存。
- `experiment/progress-reference-2026-11-02`：无效参考撤销修正、两批34次试验与全部开发记录。89项检查；默认关闭，[结果与局限](progress_reference_research_notes_2026-11-02.md)。


- 2026-12-03：[邻机包络分层与仿真尺寸校准](../peer_envelope_calibration_2026-12-03.md)，聚合见 `peer_envelope_calibration_2026-12-03.json`；新入口.16，旧.20保留，运行ee881b2，11次多档有限测试通过，非实物标定。

- 2026-12-04：[外部障碍余量诊断](../external_margin_audit_2026-12-04.md)，仅历史离线重放，生产代码和候选入口不改。

- 2026-12-04：[支撑收缩实验](../cohort_contraction_2026-12-04.md)，独立开关、四闭环通过，改善有限，保留原稳定入口。

- 2026-12-08完成：[回归重定时诊断](../return_retime_2026-12-04.md)，阶段编号12-04，联合追越退化、单层隔离保留，最终默认关闭。

- 2026-12-08：[辅助参考回归主导权诊断](../return_owner_2026-12-08.md)，未证实更快回归，默认关闭，保留连接失败和五闭环。

- 2026-12-08：[协调回归转向前馈候选](../return_curvature_2026-12-08.md)，修正V1启用覆盖，V2五启用通过；保持旧入口，未声称统计优势。

- 2026-12-08：[回归耗时分解](../return_time_decomposition_2026-12-08.md)，只离线诊断；先查门槛和支撑链，不据辅助误差推断执行器滞后。
