# 可执行参考与输入变化约束诊断

父e539cf3，活动研究副本新分支`research/feasible-reference-2026-11-30`；原src/main和历史档案不改。先诊断而非叠加上轮失败的V1/V2/V5修复，保留全部已归档负结果。

## 固定输入诊断

使用旧V4斜向3号的原后台输入，在12.232/12.532/12.832/13.132s四个样本分别用三种初值、关闭墙钟截止、最多400迭代离线重解。12.532s原参考首速度约.0079m/s，三种初值都收敛到首v≈.00554、相同目标值约82.405；12.232s也重现v≈.01618。12.832s另有更低代价局部解，但首v仍约.01489。不能把这些慢速全部归因于在线65ms预算，也不能据四个点认定全局最优或完全排除求解器作用。

同一旧斜向五机共2010条已采用命令中，28条左右轮命令变化超过名义.1m/s，最大约.44781m/s；这里统计的是命令变化，不是实测轮速加速度。原MPC默认delta_limit=false，虽然已有增量约束实现，旧研究没有启用。

实际展开URDF五台均wheelSeparation=.16m、wheelAcceleration=1、updateRate=30Hz。插件把轮缘线速度目标写成v±Lω/2，并在加速度分支按wheelAcceleration×时间推进；它在某一轮误差已接近时还有直接写目标的旁路，不能把参数1说成所有分支下严格的实际加速度保证。[Gazebo ROS Noetic官方插件源码](https://github.com/ros-simulation/gazebo_ros_pkgs/blob/noetic-devel/gazebo_plugins/src/gazebo_ros_diff_drive.cpp)。

## 第一项改造：启用已有输入增量约束

独立入口`five_turtlebot3_cbf_actuation_delta.launch`以旧V4意图支撑配置为基础，仅把已有delta_limit开启，delta_v=.06m/s、delta_w=.5rad/s。对名义dt=.1s、L=.16m，有

\[
|\Delta v\pm L\Delta\omega/2|\le .06+.08\times.5=.10\ \mathrm{m/s}.
\]

该保守车体增量盒匹配轮速命令的名义变化规模；实际控制周期抖动、插件旁路、轮胎动力学和真实硬件仍须单独验证。没有改Gazebo执行参数，更没有关闭加速度限制来让模型看起来更好。

增量不等式直接进入原CasADi/IPOPT问题，包含第一条控制相对上一实际发布命令的约束；正常后备/当前复核也检查同样增量。绝对v仍±.22、omega仍±2.84，倒车仍可行但不能瞬时从正极值切到负极值。优化变量和原目标/权重、观测/编队偏移/误差、MPC N10/dt.1、安全与不确定性处理保持；新模式实际可行域收紧，不能说问题数值完全不变。每周期增加20行增量约束，没有换求解器。

参考和种子中原有的增量处理同时启用，使预测指令与可执行命令更一致。紧急零命令仍为原失败保护，可能不满足正常增量界，必须另行计失败，不能自动认证为满足约束或物理安全。

旧入口默认不变，新入口为待验证模式。实际效果是否改善须看完整闭环，不把离线输入约束成立当作“不停顿”已解决；本阶段还没有实现新的参考治理器或运动反馈协议，通信仍12浮点。

## 预定验证

先320项回归与实际五台URDF/参数检查，冻结后依次五机斜向、迎面、追越各40s/seed211，重复斜向一次，再做相同新入口delta_limit=false的斜向对照。原.075m/s、停顿、净距、恢复与100ms工作指标不改，不改世界/噪声/障碍尺寸。若代理碰撞、缺失源输入或正常采用命令违反原/新增约束则停止调查，全部失败保留。首要评估输入增量实际是否生效，再评价运动与轨迹，不预称稳定。

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
source /opt/ros/noetic/setup.bash
source devel/setup.bash
TURTLEBOT3_MODEL=burger roslaunch tb3_distributed_control five_turtlebot3_cbf_actuation_delta.launch scenario:=active_oblique_crossing
```

本入口尚需本阶段验证后作采用决定；未做新GUI、实物或统计推广试验。
