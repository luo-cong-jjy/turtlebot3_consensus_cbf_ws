# Gazebo独立实验场景

2026-12-13。此入口只用于检查环境、障碍路线与时序：**不生成机器人，不启动leader、观察器、MPC或编队测试**。参考线是无碰撞地面标记，不是机器人实际轨迹；颜色橙/绿/红分别对应O1/O2/O3，箭头标运动方向，小方块为端点。

场景沿用已做文献核查的设计草案：直线3动态，S形2动态，8字3动态；实体半径0.12m，匀速段速度分别0.06/0.08/0.10m/s（S形前两项），1s加速和制动，停止后物体保留。原未围栏设计的直线/S/完整8字时长为60/47.12/292.70s；当前默认有围栏预览的比例和时长见下方围栏表。起止坐标和时序源于`docs/scenario_design/scene_suite_proposal_v1.json`，三类原始设计函数作为唯一运动来源。

先结束其他Gazebo实例，在新终端进入研究副本：

```bash
cd /home/gdut/24_LC/turtlebot3_consensus_cbf_ws/研究副本/ca_prediction_ws_2026-10-26
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch tb3_distributed_control gazebo_scene_preview.launch scene:=line
```

将`scene:=line`分别改为`scene:=s`、`scene:=eight`。这是源工作空间的开发入口，依赖研究副本中的设计清单与纯运动函数，不宣称可直接用于独立install空间。

默认暂停，便于检查布局。第二终端source相同环境后执行：

```bash
rosservice call /scene_preview/start
rosservice call /scene_preview/pause
rosservice call /scene_preview/reset
```

`reset`显式返回所设置的start_time并保持暂停；不自动循环，结束后所有障碍停在终点。场景计时采用Gazebo仿真时间。原未围栏（arena=none）参考运动时段；围栏预览以本次scene.json为准：

| 场景 | O1 | O2 | O3 |
|---|---|---|---|
| line | 9.17–26.83s | 23.25–36.75s | 34.50–48.50s |
| s | 8.48–31.15s | 21.88–39.13s | 无 |
| eight | 37.71–63.71s | 119.43–134.81s | 232.32–246.32s |

可从指定时刻查看，无需等待完整8字：

```bash
roslaunch tb3_distributed_control gazebo_scene_preview.launch scene:=eight start_time:=120 autoplay:=true
```

也可在暂停后显式改预览时刻再重置：

```bash
rosparam set /scene_preview/start_time 232
rosservice call /scene_preview/reset
rosservice call /scene_preview/start
```

这类跳转仅是人工查看工具，日志以playback_run区分，不能当作连续物理实验或算法验证。查看当前场景时间：`rosparam get /scene_preview/scene_time`；事件状态：`rostopic echo /scene_preview/status`。

默认记录到研究副本`scene_preview_output/时间戳/`，包含scene.json和**处方**运动CSV，CSV不是实际机器人/障碍测量，不放入编队data_collect。独立检查器另外从Gazebo查询实际模型位置。原控制器、原实验数据及场景配置不覆盖。

验证：每个场景短时无界面启动，核对所有模型、暂停/开始/重置，以及各个后段actor的实际位置与速度时间规律；三场景均过，实际位置误差最大约0.003m，确认无robot/controller节点。没有运行编队、避障效果或全时长实物验证。GUI视角和场地空间仍由人工查看；本轮不据此宣称输入受限避障可行或安全。

文献依据和数量/速度选择见[三类轨迹与动态障碍场景设计方案](三类轨迹与动态障碍场景设计方案.md)，Feng的静态恢复校准建议继续保留，暂不额外叠加静态或第4动态干扰。

## 2026-12-14：恢复原仿真/实物围栏

默认`arena:=simulation`，复用原`consensus_empty.world`中的8字围栏：外侧约8.5×8.5m，内净约8.20×8.20m，墙厚0.15m、高2.5m。`arena:=real`复用`consensus_empty_real_experiment.world`的实物场地围栏：内净5.55×4.95m，内边界x=[−1.325,4.225]、y=[−0.575,4.375]。这是原Gazebo文件定义，不是本次现场测量。围栏为含collision的真实墙体，不是地面装饰。原world均不修改。

```bash
# 原8字仿真围栏和原8字尺寸
roslaunch tb3_distributed_control gazebo_scene_preview.launch scene:=eight arena:=simulation

# 原实物场地大小的围栏，自动使用紧凑布局
roslaunch tb3_distributed_control gazebo_scene_preview.launch scene:=eight arena:=real
```

结束当前Gazebo后再切换场景。line、s同样支持这两种arena。`arena:=none`保留无围栏预览，便于回查旧场景。

| 预览配置 | 几何比例 | 时长 | 平移 |
|---|---:|---:|---|
| simulation/eight | 1.00，原幅值2.5m | 292.70s | 不平移，原坐标 |
| simulation/s | 1.00 | 47.12s | 不平移 |
| simulation/line | 0.90，参考长度6.48m | 54.00s | 平移进大围栏 |
| real/eight | 0.64，幅值1.6m | 187.33s | 平移进小围栏 |
| real/s | 1.00，仍R0.75m | 47.12s | 平移进小围栏 |
| real/line | 0.53，参考长度3.816m | 31.80s | 平移进小围栏 |

障碍实体半径仍0.12m、匀速段速度仍0.06/0.08/0.10m/s、加减速仍1s；参考缩小同时缩短时间，参考速度不变。为固定物理队形尺度预留空间时R0.4和车体代理0.13也不缩放，但实际不生成机器人。以墙内边界为约束，参考名义占用与障碍整段路线额外留0.35m边距；这不是实物避障路线保证。原角色/CPA结果放入source_design_diagnostics，不将缩放前结论当成新资格，原设计清单不覆盖。

start_time现在按所选配置的变换后时间计。例如小围栏8字第二障碍可用`scene:=eight arena:=real start_time:=80 autoplay:=true`。原未围栏时序表仅对应arena=none；围栏变换后的完整参数以本次输出scene.json为准。

六种组合均检查实际墙体名称、全部障碍当前及后段位置、播放/暂停/重置和不越界，均通过；依旧没有编队/控制器实验。
