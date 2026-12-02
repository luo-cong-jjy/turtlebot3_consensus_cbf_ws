# 邻机预测包络显示

父db4b642，活动副本新分支research/peer-forecast-view-2026-12-02，修改前完整源码独立保存。只开启已有显示，不改控制器、MPC、预测模型或安全参数。原cohort_compact入口保持。

现有publish_peer_geometry已支持peer_future（约1s末端安全包络）和peer_path（0–1s预测中心轨迹），但只在geometry_debug=true时发布。原/cbf/geometry/prediction_regions主要是外部障碍，邻机在/cbf/geometry/peers；因此控制已经使用邻机预测，先前默认界面只见当前包络。

新five_turtlebot3_cbf_cohort_peer_view.launch默认geometry_debug=true，使用新RViz文件tb3_cbf_peer_prediction_view.rviz，启用“Peer forecast +1.0s and centre path (selected observer)”显示。隐藏重复peer_body/raw/safe，显示peer_future/path/label，其他控制配置与紧凑候选相同。全参数展开差异只有debug显示与独立run_id，控制器/求解器文件与父逐字节相同。新harness只选入口、记录邻机MarkerArray和截图，不写控制。

默认geometry_observer=0，显示0号眼中的1–4号预测，0号自身不作为自己的障碍物；可改geometry_observer=1查看1号眼中的0/2/3/4。只开单一观察者，避免5套重复估计叠加。绿色表示使用本机雷达形状，灰色表示里程计圆形先验；淡轮廓为末端预测安全包络，细线为预测中心序列。包含ego裕量的安全包络不是实际车体大小，互相重叠不自动代表peer碰撞，恒定形状预测时半轴不随阶段增长。

预定只做一次隔离ROS/Gazebo、开启RViz的40s对齐斜交211检查，捕获自己的RViz窗口及预测标记，沿原motion指标记录控制效果。图形开销可能影响时延，本次不预称GUI稳定/硬实时。预测标记定量关联源输入的预定范围为任务4–39s，任务结束附近的无源/关停标记另报，不伪造已存源。

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
source /opt/ros/noetic/setup.bash
source devel/setup.bash
TURTLEBOT3_MODEL=burger roslaunch tb3_distributed_control five_turtlebot3_cbf_cohort_peer_view.launch speed_case:=low_aligned scenario:=active_oblique_crossing
```

先结束此前同名机器人仿真再运行。仅显示切换与验证，不为低影响配置新增镜像单元测试；XML/YAML/参数和实际标记核查更直接。源/配置/观察及全部原始正反日志独立保存，仅源与聚合按既有授权远程备份，不上传论文或原始数据。旧src/main/全部旧归档保持。
