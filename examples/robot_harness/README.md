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
