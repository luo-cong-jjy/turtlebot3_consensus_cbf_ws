> 当前独立入口`bash src/tb3_distributed_control/scripts/run_eight_reference_circle.sh`，同箭头场景180秒，profile后缀`_reference_circle`。同时含之前待运行的同伴交会/静动态候选。[源码对照与说明](参考MPC_DCBF包络链路与圆弧改进_2026-12-22.md)。

> 当前独立入口`bash src/tb3_distributed_control/scripts/run_eight_static_dynamic.sh`，同一八字场景180秒，profile后缀`_static_dynamic`。同时含此前待测同伴交会候选，静动态分离及起停过程需完整验证。[当前说明](静动态分离与紧凑静态包络候选_2026-12-22.md)。

> 当前独立入口`bash src/tb3_distributed_control/scripts/run_eight_peer_conflict_window.sh`，同一八字场景180秒，profile后缀`_peer_conflict_window`。等待RUN_SAVED与EXPERIMENT_COMPLETED。[本轮说明](执行响应结果与同伴交会全窗候选_2026-12-22.md)。

> 当前独立候选入口`bash src/tb3_distributed_control/scripts/run_eight_execution_window.sh`，同场景180秒，profile后缀`_execution_window`。采用实测速度响应检查和全窗候选，不全局改γ。[说明](同伴制动结果与执行响应全窗候选_2026-12-22.md)。

> 当前独立入口`bash src/tb3_distributed_control/scripts/run_eight_peer_braking.sh`，同一箭头场景180秒，profile后缀`_peer_braking`。保持原速度/增量，增加条件同伴停车预测。见[本轮说明](全窗后备结果与同伴制动预测_2026-12-22.md)。

> 当前独立候选入口：`bash src/tb3_distributed_control/scripts/run_eight_full_window_backup.sh`，同箭头场景180秒，原γ/几何/速度/增量保持，profile后缀`_full_window_backup`。等待RUN_SAVED/EXPERIMENT_COMPLETED。[当前说明](原约束全窗可行后备候选_2026-12-21.md)。

> 当前独立入口：`bash src/tb3_distributed_control/scripts/run_eight_corridor_geometry.sh`，同场景180秒，profile后缀`_corridor_geometry`。物理裕量0.12m已编码，额外scalar margin=0；不是取消车体。保留signed速度[-.22,.22]。[当前诊断与边界](速度与右下通道诊断及几何候选_2026-12-21.md)。

> 2026-12-21当前独立候选：`bash src/tb3_distributed_control/scripts/run_eight_geometry_reacquisition.sh`，软触发4cm、硬裕量12cm、同一箭头场景180秒。清理前状态不等于最终保存成功，等待RUN_SAVED及EXPERIMENT_COMPLETED。[当前说明](退化重估与4厘米软触发候选_2026-12-21.md)。

> 当前独立候选入口：`bash src/tb3_distributed_control/scripts/run_eight_candidate_update.sh`，同一箭头场景180秒，profile后缀`_update_preference`。旧入口不默认开启。[当前说明](首交会自主候选审计与更新余量优先_2026-12-20.md)。

> 当前为箭头场景＋最小协助候选，起步10/73/140秒、交会40/85/150秒，命令不变，结果profile为`_arrow_minimal_support`。见[当前说明](箭头场景与最小让行候选_2026-12-20.md)。

> 本轮最新澄清：三个障碍均由轨迹内侧穿到外侧停车，O1名义交会改为40秒。入口不变，结果独立标记`_one_shot_inside_out`。[当前场景与核对](八字由内向外单次穿越_2026-12-20.md)。

> 2026-12-20最新场景调整：当前V4完整入口已使用单次单向突入场景，三障碍各走一次后停车。完整启动命令仍为`bash src/tb3_distributed_control/scripts/run_eight_circle_consistency.sh`；仅看场景使用`eight_one_shot_preview.launch`。见[时机、停车检查及命令](八字单向突入场景_2026-12-20.md)。旧版往返结果与新环境分开记录，助手不运行Gazebo。

2026-12-20更新：增量关闭诊断已完成，未采用。下一项run_eight_circle_consistency.sh为V4圆形关联修复候选，恢复原硬增量、保持场景/预测/CBF和其余设置，仍完整180秒及自动保存。新增每个原始点簇跨度和被拒绝圆形关联ID，便于复核，不共享原始雷达。[结果、修复与命令](增量诊断结果与V4圆模型一致性修复_2026-12-20.md)。下方旧短段/诊断命令保留历史复核，已不是下一项主要试验。

# 用户执行Gazebo，助手离线分析

2026-12-17用户明确要求：以后Gazebo实验由用户运行。助手负责源码/参数/启动检查、离线测试、数据保存机制和运行后的分析，不自行启动Gazebo或实验录制进程。

## 基础版到底是哪一个

| 选择 | 实际控制源码 | 含义 |
|---|---|---|
| --method baseline | scripts/tb3_controller_node.py | 用户指定的上一篇论文原分层ROS基线 |
| --method ours | scripts/tb3_controller_node_cbf.py | 当前一体化MPC-D-CBF开发版 |
| --static-tracking-diagnostic | 当前MPC的内部诊断入口 | 仅用于定位，非完整动态方法 |

基线源码SHA-256为9f95e98ef1c70bd0d4b526e8824015e3325edb5df85048d3a24b60f6073813c3，与保留原工程文件逐字节一致。基础版启动适配只绑定原main日志变量、增加准备等待、用既有bb参数将R设成0.4m；不是照搬论文当时全部launch参数。10月20日给老师看的静态一体化CBF源码是另一个tb3_controller_node_cbf.py，保存在根阶段成果归档/2026-10-26_阶段保护/01_2026-10-20_静态180秒_执行源码快照，并非method=baseline调用对象。

## 当前完整运行

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
bash src/tb3_distributed_control/scripts/run_eight_latest_full.sh
```

该入口固定180秒完整版，启动时检查关键功能与场景；跑完看全程报告，旧版比较暂缓。

## 历史定位实验（保留复核，不是当前主要待办）

先在旧仿真启动终端Ctrl+C结束旧运行，再执行：

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
bash src/tb3_distributed_control/scripts/run_eight_experiment.sh   --method ours --static-tracking-diagnostic --duration 15 --gui --rviz
```

本脚本自动source ROS和研究副本、校验rospack路径，使用隔离ROS/Gazebo端口。准备完成后运行15秒并保存。该组关闭额外主动绕行/支撑，但全部MPC硬安全约束仍启用；结果只用于定位。

原基线同场景15秒可用：

```bash
bash src/tb3_distributed_control/scripts/run_eight_experiment.sh   --method baseline --duration 15 --gui --rviz
```

完整新版开发入口（仍未通过整套8字资格）使用--method ours并去掉--static-tracking-diagnostic；总时长用--duration 180。不要用诊断结果冒充完整方法结果。

## 退出与保存

- 正常跑完后自动停止本次仿真并保存；提前结束按一次Ctrl+C，等待终端RUN_SAVED提示，别在保存期间关终端。
- RUN_SAVED表示记录收尾完成，不等于实验已启动或算法通过；正常跑满应看到EXPERIMENT_COMPLETED。exit_status.json区分完整、提前结束、启动失败和导出异常；中断的实际时间段另记，不能当180秒完成。
- 关闭Gazebo/RViz窗口本身不一定结束实验；使用终端Ctrl+C退出。
- 每次自动创建src/tb3_distributed_control/data_collect/<时间>-eight-<方法>-<模式>-结果，终端打印完整路径。可用--output指定一个尚不存在的新目录，已有目录不会覆盖。

数据包括：

| 文件 | 分析用途 |
|---|---|
| run_manifest.json、source_snapshot.tar | 原始源码/参数/场景、Git提交与脏状态、SHA-256、真实控制入口 |
| sensor_inputs.bag | 默认LZ4记录各机scan/odom/TF/控制/观测器/历史话题，可回放漏检和关联问题 |
| live/*.csv | 运行中每秒刷新，退出时fsync；包括真值、控制、leader历史及基线机器人历史 |
| world_truth.csv、command_*.csv、history_*.csv | 统一离线轨迹、控制和基线历史 |
| eight_scene.json、eight_actor_prescription.csv | 动态场景参数与实际实验时钟处方 |
| actual_params.json、launch.log、rosbag.log | 实际ROS参数和启动/记录异常 |
| tb3_*_solver_trace.jsonl、tb3_*.csv等 | 新版自身的精确求解输入、状态与后台关联记录 |
| evaluation.json、comparison_arrays.npz | 可用时间段的共同指标和绘图数据；不足数据会明确标记 |
| capture_trajectory.png、capture_position_error.png | 统一轨迹与位置误差图；新版原有图表也保留 |
| exit_status.json、RUN_SAVED | 完成/中断/异常/数据与bag关闭状态 |

默认录制原始雷达，便于继续检查右侧围栏为何进入MPC过晚。rosbag节点仅作记录，不是共享雷达给控制器；控制器仍各用自己的scan。若显式--no-rosbag则仅保留CSV/求解记录，不能恢复完整雷达输入。

本轮完成了文件/信号级离线检查：6项检查含真实子进程SIGINT/SIGTERM、末尾CSV刷新、部分运行不冒充完整、分析失败仍保留原始数据；LZ4 LaserScan文件写入/读回（含Inf/NaN）和离线图导出通过。本轮没有启动新ROS/Gazebo实验；真实Gazebo退出与rosbag record进程联动的首轮验收由用户执行。

2026-12-17启动修复：已改用完整launch路径和tar源码快照，避免包内结果副本产生同名文件冲突。两次零时长失败日志保留，见[修复记录](启动文件快照重名修复_2026-12-17.md)。

最新进度：用户18:01的15秒静态诊断已正常完成，数据/bag/source快照验证通过；下一项只增加--successor-backup-guard，详见[分析与复测](用户静态诊断分析与后继保护复测_2026-12-17.md)。该参数只允许ours静态诊断，默认关闭，不能直接提升完整方法。
