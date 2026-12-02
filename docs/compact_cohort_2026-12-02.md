# 紧凑绕行余量验证

父b04bd11，相位协调父候选已由用户自行确认GUI效果；该确认作为用户观察记录，不伪造本机GUI日志或时延数据。本阶段在活动副本分支research/compact-cohort-2026-12-02推进，修改前完整源码独立保存，旧入口/原src/main及旧归档保持。

用户场地尺寸暂不确定，授权先减小规避幅度。新增`five_turtlebot3_cbf_cohort_compact.launch`，仅将辅助候选侧向余量由[.12,.22,.32]改为[.06,.12,.18]m。算法实际目标是预测包络侧向支撑量+所选余量，实际轨迹还受非完整运动、时标和邻机约束影响；这些数值不是机器人到障碍物的固定物理间隙或实际偏移硬上限。

原车体/障碍几何、协方差膨胀、反应裕量、DCBF/邻机安全条件、触发h≤.22、N10/dt.1、速度±.22/omega2.84、Δv.06/Δω.5、领导者.12、R.4编队、请求相位/侧别协调、所有误差和验收条件保持。控制器及求解器文件与父候选逐字节相同。两种launch展开参数，除各次独立自动run_id外，仅/cbf/mpc/spatial_lateral_extras不同；保留原宽裕入口用于回退。

342项既有回归通过，未为单纯参数配置增加镜像测试。冻结后六次5机/40s：紧凑对齐斜交211及同种子复测、迎面211、追越211、对齐斜交733，以及相同源码原余量对齐斜交211对照。沿用原安全/近停/最低1s速度.075/恢复/100ms标准。代理碰撞、正常采用命令不通过原验证或缺失源输入则停查；全部正反结果保留。场景、actor运动相位和尺寸不改。

评价实际幅度与场地占用：按独立真值五台位置计算每台最大名义侧偏；整体横向瞬时最大跨度max_t(max_i y−min_i y+2r_body)；全程横向包络max_i,t y−min_i,t y+2r_body，r_body=.13m圆代理。整体足迹不是精确车身/附件轮廓，也没有包含障碍物自身整个运动范围，不据此承诺实物场地一定放得下。未知场地边界不额外引入虚构墙体。

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
source /opt/ros/noetic/setup.bash
source devel/setup.bash
TURTLEBOT3_MODEL=burger roslaunch tb3_distributed_control five_turtlebot3_cbf_cohort_compact.launch speed_case:=low_aligned scenario:=active_oblique_crossing
```

此入口在实测前为待验证配置，旧cohort_return入口仍保留12/22/32cm。阶段源码/参数/所有失败/图与验证记录独立归档，远程仅源码与聚合记录，原始数据/论文不上传。新GUI负载/实物未验证，不能把辅助参考余量缩小直接当作安全或论文创新。

准备阶段：初次比较把正常的独立run_id算进物理/控制差异，严格断言失败；保留完整参数输出后修正比较口径，通过差异核查。5f18804准备快照未运行Gazebo，实际校验版本另存，不覆盖旧标签。
