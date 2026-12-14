# 原分层基线场景：只增加往返动态障碍

2026-12-14用户确认：原轨迹/速度/时间/坐标均保持，S为原实物launch默认68秒版本。当前默认reference_mode=baseline、arena=auto、autoplay=true。只生成原world、参考线和新增动态圆柱，不生成机器人，不启动编队控制。

| scene | 原始路线 | 原参考时间 | 原world |
|---|---|---:|---|
| eight | eight_slow_slow，x起点0.3，幅值2.5，原速度 | 180s | consensus_obstacle_1.world（原大围栏＋4个原静态障碍） |
| line | real_experiment_trajectory_line，从(-0.3,0)向(3.2,3.5)的斜线，0.15m/s | 32s | consensus_obstacle_real_experiment_line.world（小围栏＋原静态障碍） |
| s | real_experiment_trajectory，直线＋两个半圆＋直线 | 68s | consensus_obstacle_real_experiment.world（小围栏＋原静态障碍） |

参考不是重新手写近似函数，而是读取原leader_node.py的保留快照并执行对应数学分支，保持原t_calc=t+0.1；原launch的起点/时长直接读取。原世界文件与工程根目录版本的SHA已比较一致。原S分段实现的接点特征也照原保留，未为平滑图形擅自更改。s_arc只作为纯双半圆的独立备查选项，不是用户确认的主S路线。

## 打开查看

先关闭上一场景的启动终端（Ctrl+C），再执行：

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch tb3_distributed_control gazebo_scene_preview.launch scene:=eight
```

换成scene:=line或scene:=s即另外两套原场景。无需指定arena，原world与路线绑定；不再把8字缩小、平移塞入实物围栏。不再默认使用之前的60s水平线、放慢8字或紧凑S设计。

打开后障碍自动持续往返；超过原参考时长也继续循环，不会一次运动后停放，不自动重置/瞬移。另终端source ROS后可用：

```bash
rosservice call /scene_preview/pause
rosservice call /scene_preview/start
rosservice call /scene_preview/reset
```

参考线为地面显示标记，不是实体机器人的实际避障轨迹。橙/绿/红为O1/O2/O3，端点标记表示完整往返区间。

## 动态障碍

半径0.12m，固定直线路段上用正弦位移往返，换向速度连续归零；峰速0.05、0.10、0.15m/s，不宣称全程恒速。每个端点的停留仅由平滑换向产生，没有长期停放。路线与相位按原名义机器人路径设置，事件中心时刻为：

- eight：30、85、140s。
- line：8、19、27s。
- s：13、32、51s。

空间检查同时覆盖半径0.4和0.5m的名义队形：每个actor都与至少一条原定时机器人路径产生小于0.25m的中心间距，具备真实的名义避障需求。仅改变动态障碍的扫掠长度来避开原静态物体，不修改参考路线或固定障碍。各actor整段往返区间与墙、原静态物体及其他actor检查分离；周期、振幅与相位写入每次scene.json。

这些是处方运动/名义交会和环境播放检查，不是实际机器人避障成功证明；实际控制后到达时刻改变可能错开某次相位，需将来接入控制再核查。预览不共享真值给任何控制器。

验证器对三套原world检查了存在的墙/静态模型、每个actor正向与反向速度、暂停/重置及对应世界实际位置。首批检查器曾在重置后读到上一时刻参数，已保留记录并修正等待，第二批三场景及9个反向动作均通过。没有运行编队。

过去缩放/拟合的设计预览保留供历史复核，仅显式reference_mode:=design时使用，不再作为默认，也不继承到原基线场景。

## 2026-12-14：恢复8字静态障碍，区分三档速度

此前8字预览误用了空围栏world，现已改回consensus_obstacle_1.world，完整保留原4个固定障碍和原围栏，未改world内容。原轨迹仍完全一致。旧窗口需Ctrl+C结束启动后重启才能加载。

每个主场景均有低、中、高三个动态障碍，颜色/编号对应关系相同：

| 场景 | 橙色O1峰速 | 绿色O2峰速 | 红色O3峰速 | O1/O2/O3完整往返周期 |
|---|---:|---:|---:|---|
| 8字 | 0.05 m/s | 0.10 m/s | 0.15 m/s | 81.68 / 40.84 / 27.23 s |
| 原直线 | 0.05 m/s | 0.10 m/s | 0.15 m/s | 81.68 / 40.84 / 27.23 s |
| 68秒完整S | 0.05 m/s | 0.10 m/s | 0.15 m/s | 50.27 / 40.84 / 27.23 s |

此前三个场景均为0.06/0.08/0.10 m/s峰速。现在扩大档位差异，便于后续观察不同速度下的规避；这是与本平台匹配的工程分档，不是论文统一标准。仍是正弦往返，瞬时速率在0到各自峰值之间连续变化，端点速度为0；不是三个恒速实验。S的O1可用往返路段较短，所以同样峰速下周期较短。

本轮7项单元检查通过，三套真实Gazebo服务器播放检查通过，全部9个反向动作均已验证，8字实际加载的静态模型含4个link。动态障碍扫掠与原静态物体保持分离；没有接入机器人控制或开展新的避障性能实验。汇总见[本阶段记录](stages/static_speeds_2026-12-14.json)。
