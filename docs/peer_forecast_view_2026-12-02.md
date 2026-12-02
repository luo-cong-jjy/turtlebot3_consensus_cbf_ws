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

## 实际检查结果

冻结55e01f7，完成一次隔离Gazebo服务器＋真实RViz运行40s，对齐斜交211沿原运动指标通过，最低1s速度约.11084m/s、零近停/失败保护，末端队形恢复。记录solve_ms最大25.12ms，命令发布最大24.12ms，仅有限样本。现控制器和求解器字节与db4b642相同，所有优化输入和安全参数保持。

实际收到198条选定观察者peer标记消息，792未来轮廓/792预测线。预登记4–39s窗口688未来轮廓+688中心轨迹与对应已存MPC输入坐标差0，IDs正是1/2/3/4；另208相关标记在窗口外，未据此认证任意关停竞态。2010采用首步及当前候选/后台源/误差公式/增量复核通过。成功捕获本次RViz自己的窗口，不捕获用户其他窗口。

实际截图含较长原始轴长/点数标签；确认几何显示后，最终只在新RViz配置关闭peer_label及外部原始labels文字，未来轮廓/path仍启用。该纯文本显隐通过静态配置核查，保留截图不伪称截图已是去文字后的界面。原始标记仍完整发布，想查数值可自行勾回命名空间。没有改渲染几何或控制器代码。

旧compact入口默认显示不变，新增peer_view入口用于查看机器人之间预测。默认0号视角，0号自己无peer预测圈是预期行为，改geometry_observer:=1可以看1号对0/2/3/4的预测。

源/配置/截图和原始标记/完整结果/验证脚本/Git bundle及SHA清单独立封存于根阶段成果归档/2026-12-02_邻机预测显示开启。只将源与聚合备份既有远程，原始/论文不上传。原src/main和所有旧阶段保持，同盘独立备份不等于异地备份。
