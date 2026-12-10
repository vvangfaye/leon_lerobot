# NERO 筋膜枪装盒 Harness

官方 NERO 模型的桌面物理回放、RGB-D 和 Code Policy 仿真入口见 [MuJoCo 仿真说明](mujoco/README.md)。

## Code Policy（主体，无需加载动作模型）

Agent 写 Python 计算轨迹，运行时按阶段执行经校验的关节与夹爪目标。主体首版的接近、抓取、抬升、转运和入槽使用真实 EP81 的关节轨迹，经代码重定时。程序单独生成原地松夹和沿基座 Z 方向抬起 25 mm 的撤离轨迹。每一段执行前，Agent 根据当前头部和腕部图像确认前置条件，之后用实测反馈确认关节到位。

```bash
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/compile_code_policy.py
```

生成的程序保存在 `outputs/robot_harness/code_policy/body.json`。Python 源码可以审阅、修改并重新编译。服务读取经过校验的数值轨迹和 SHA-256，MCP 决策 `run_code` 每次只执行当前 `next_stage`，`chunks` 固定为 1。运行前确认编译版本、EP81 参考图、实物位置与托盘方向。EP81 起点与此前 VLA 页面使用的 EP0 起点不同。

物体位置或朝向与 EP81 不同时，用 `adapt_code_policy.py` 按新位姿重新生成轨迹（真机需要先完成相机外参和夹爪 TCP 标定）；仿真里的验证见 [MuJoCo 仿真说明](mujoco/README.md) 的「偏移适应」。

切换到此入口前先结束使用同一台机械臂和相机的现有控制进程。`--code-origin` 将「回到任务起点」配置为 EP81 的起点。回位是独立动作，先核对现场路径。

```bash
uv run --no-sync python examples/inference_platform/run.py --code-origin
```

在 `/harness` 选择 **Code Policy**，或让现场操作者确认后通过 `run.py start --executor code --task body --duration 300` 启动。校验不通过时结束或保持观察。当前仅支持固定布局主体，撤离依赖离线 NERO IK 验证，未建立环境碰撞模型或接触力反馈。桌面布局变化需要另做工作台标定和轨迹验证。

## 单目定位与专用规划（2026-12-09 移入仓库）

真机头部相机只有 RGB，没有深度。12-08 晚的真机取放用下面的模块完成「看目标 → 生成轨迹 → 抓取 → 入槽」，临时代码已从 `/tmp/claude-handoff/calib/` 移入仓库并补了测试。数据在 `calibration/`。

| 模块 | 作用 |
| --- | --- |
| `head_camera.py` | EP81 头部相机的针孔模型（1280×720），像素射线与桌面求交 |
| `track_head_features.py`、`calibrate_head_camera.py` | 在 EP81 视频里跟踪肘部三叶标记和腕部接口环，用 MuJoCo 正解求相机位姿 |
| `live_registration.py` | 真机 640×480 画面到 EP81 画面的单应矩阵。**只对桌面平面可靠**，桌面上方的点有视差 |
| `gun_pose.py` | 手柄自由端加轮廓中心线，经射线与桌面求交得到枪位姿 |
| `wrist_alignment.py` | 不做标定，直接在腕部画面里量手柄相对两指尖的横向偏差 |
| `plan_pick_place.py` | 专用规划：从枪正上方接近，工具竖直、夹爪横跨手柄；抬升到撤离由 EP81 程序按 6 自由度变形得到 |
| `stage_program.py` | 从实测状态续接后续阶段（闭合、抬升、转运、入槽、松夹、撤离），保持段用实测夹爪值 |
| `drive_harness.py` | 安装程序、启动运行、逐阶段执行、完成确认、收起并失能 |

典型流程（真机动作需要操作者在场并逐次授权）：

```bash
# 1. 量枪位姿，写入 calibration/gun_poses.json
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/gun_pose.py

# 2. 生成完整程序和只接近到枪上方 4 cm 的勘察程序
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/plan_pick_place.py \
  --output outputs/robot_harness/code_policy/planned.json \
  --survey-output outputs/robot_harness/code_policy/survey.json

# 3. 安装勘察程序并执行接近；之后在腕部画面里量手柄偏差
uv run --no-sync python examples/robot_harness/drive_harness.py install outputs/robot_harness/code_policy/survey.json
uv run --no-sync python examples/robot_harness/drive_harness.py start
uv run --no-sync python examples/robot_harness/drive_harness.py run approach --reason "枪上方勘察"

# 4. 从勘察位姿继续：横向修正、下降、闭合
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/plan_pick_place.py \
  --from-survey J1 J2 J3 J4 J5 J6 J7 JAW --lateral-mm 4.5 \
  --output outputs/robot_harness/code_policy/stage_a.json
```

之后的阶段用 `stage_program.continue_from(document, measured, resume_at, place_offset=…)` 生成，每个阶段的起点和夹爪值都取实测值。harness 的几条行为见 [HANDOFF.md](HANDOFF.md) 的「真机取放」。

一次决策属于一次观测，观测发布后 120 秒内没有决策，运行就以"决策超时"结束。需要更多时间时用 `wait --reason`：它提交"继续观察"决策，刷新观测并重新开始 120 秒窗口，机械臂不动。

```bash
uv run --no-sync python examples/robot_harness/drive_harness.py wait --seconds 300 --reason "正在测量手柄偏差"
```

一次运行最长 600 秒（服务端限制），超过后用 `stage_program.continue_from` 从实测状态续接。

**失能注意**：NERO 关节失能后没有保持力，手臂会下落。收尾用 `drive_harness.py park`（先收拢到折叠位再失能），不要用「回到任务起点」后直接失能。

### 自动驱动

`auto_pick_place.py` 把上面的流程串成一个循环，只在两处停下来等人确认（闭合后的夹爪开度、入槽后的画面）。任何一步不满足条件就停在当时的位置，不继续。

```bash
# 1. 对准、下降、闭合。枪位姿可以直接给，也可以标两个点现场测
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  pick --workdir outputs/robot_harness/auto/<时间> --gun-pose X Y YAW_DEG

# 2. 确认夹住之后：抬升、转运、入槽、松夹、撤离
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  carry --workdir outputs/robot_harness/auto/<时间>

# 3. 确认入槽之后：提交完成确认
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  finish --workdir outputs/robot_harness/auto/<时间> --reason "枪在槽内，夹爪已松开并离开"

# 4. 枪没完全进槽时：回到握把处夹住，竖直下压 N mm，再松开、撤离
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  press --workdir outputs/robot_harness/auto/<时间> --depth-mm 8

# 机械臂已经停在握把旁时（上面这一步被挡住、停在松夹位置上方几毫米）：原地夹住再压
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  press --workdir outputs/robot_harness/auto/<时间> --depth-mm 8 --here

# 把机械臂移到任务起点（头部相机能看全托盘）或移回托盘上方（撤离位置）
PYTHONPATH=examples/inference_platform uv run --no-sync python examples/robot_harness/auto_pick_place.py \
  move --workdir outputs/robot_harness/auto/<时间> --to start   # 或 carried
```

- **对准**：在枪上方 4 cm 处量手柄相对两指中线的偏差，横移到偏差不超过 1 mm，每次横移按上一次实际走到的量加提前量。测量要求手柄两边都能看到；抓取高度上手柄的阴影会盖住一侧，所以不在那里量。
- **下降**：竖直降到抓取高度，再用实测关节算横向误差，超过 1 mm 就再修正。
- **闭合**：检查夹爪停住的开度（36–46 mm），不是这个范围就停。
- **续接**：两次命令之间如果运行超时或被中止，`carry` 按实测关节判断最后完成的是哪一段，从下一段续跑。在放置位续跑时在实测位置松夹，再按规划的位移撤离。
- **下压**：`press` 先回到松夹位置（夹爪保持松夹时的开度），到位才闭合；推不动就在推到的位置松开并撤离。机械臂走不到位，实际下压量会比指令少。

Python 计算目标与机器人执行接口的分工参考 [Code as Policies](https://code-as-policies.github.io/)。可读轨迹代码和带观测证据的运行记录参考 [RoboHarness](https://github.com/BinceQu/RoboHarness)。需要适应部件位置变化时，可在相机和 TCP 标定后用 [ReKep](https://rekep-robot.github.io/) 的阶段几何约束表达抓取和槽位关系。

## VLA 与通用 Harness 接口

同一个推理平台负责相机、模型、限速和机械臂控制。Codex 或视觉模型查看当前图像，选择执行短段策略、重新观察、验收完成或请现场协助。五种部件各自使用模型登记的原始任务指令。

| 模块 | 作用 |
| --- | --- |
| [推理平台](/home/wangyu/code/leon_lerobot/examples/inference_platform/README.md) | 负责右从臂、三路相机、Xiaomi 策略、任务时限和保持动作 |
| [Harness 页面](http://127.0.0.1:7862/harness) | 选择部件和运行模式，查看相机、验收、停止 |
| [Agent 决策说明](/home/wangyu/code/leon_lerobot/examples/robot_harness/AGENT_PROMPT.md) | 规定视觉事实、可调用的动作和验收方式 |

### 真机运行

沿用你已有的 7862 启动入口和任务起点配置。平台加载新版后，顶部会出现 **Agent Harness**。模型使用 `xiaomi_five_parts_43780_20261202`，选择 NERO 单臂关节空间和同步推理，预测 30 步、执行前 5 步。确认右从臂 `can1`、头部、右腕、左腕相机。首轮按主体演示布局摆放物体与托盘，用平台已有的“回到任务起点”功能准备起点。

在 Harness 页面选择主体和 **Agent 闭环** 并启动。机械臂保持姿态，等待当前观测对应的决策。首次调试提交 `run_policy` 且 `chunks` 为 1，观察方向与抓取进展，再决定下一段。用页面按钮或 Esc 停止并保持。**旁路观察** 会在启动后执行原策略，仅记录裁决，适合后续对照实验。

应用服务只需要一套设备连接。Codex 可用下面的 CLI 看图和提交决策，也可注册 MCP 代理。代理复用本机 HTTP，不需要另配模型 API key。

```bash
uv run --no-sync python examples/robot_harness/run.py status
uv run --no-sync python examples/robot_harness/run.py observe --output /tmp/nero-harness-observation
uv run --no-sync python examples/robot_harness/run.py decide /tmp/nero-harness-decision.json
```

```bash
export UV_CACHE_DIR=/tmp/leon-uv-cache
codex mcp add nero-harness --env UV_CACHE_DIR=/tmp/leon-uv-cache -- \
  uv run --project /home/wangyu/code/leon_lerobot --no-sync --with 'mcp==1.30.0' \
  python /home/wangyu/code/leon_lerobot/examples/robot_harness/harness_mcp.py --allow-execution
```

重新打开会话后，调用 `get_harness_info`、`observe_harness`、`submit_decision`。省略 `--allow-execution` 时 MCP 只读观测和状态，仍可请求停止。已有兼容视觉模型端点时，`agent.py --base-url …/v1 --model …` 可驱动一个已启动的试验。配置远程地址会把观测图像发送到所选端点。当前实现由外部 Agent 提供视觉验收，独立感知模型和恢复策略的真机效果需要后续验证。

## 演示与验收

```bash
uv run --no-sync python examples/robot_harness/prepare_demos.py
PYTHONPATH=examples/inference_platform uv run --no-sync pytest -q examples/inference_platform/tests
```

参考图来自实际示教 episode 的视频时间戳。主体演示中，右腕相机看得到夹取和入槽过程，撤离后从头部视角能再次检查目标槽。运行数据写入 `outputs/robot_harness/runs/<run_id>/`，包含每次决策的输入图像和 `events.jsonl`、`result.json`。可额外打开完整 LeRobot 录制。

完成条件要求连续获取不同时间的观测，看到部件位于匹配槽位、被托盘支撑、姿态符合要求且夹爪已经撤离。图像差异检查用于拒绝可能过期的判断，完成依据仍由视觉审查给出。卡住或滑落时结束本次运行并请现场处理。策略重试默认关闭。打开重试只会重新调用原任务策略，且要求物体已有支撑、夹爪已松开并撤离。

先比较同一组布局下的原策略与旁路判定，再比较 Agent 闭环，记录任务完成、误报、人工接管和耗时。工具与验收协议参考 [Thea](https://eit-hai.github.io/thea/documentation/evaluation/index.html)，策略执行与诊断分工参考 [Zetta](https://github.com/air-embodied-brain/Zetta-Embodiment)。
