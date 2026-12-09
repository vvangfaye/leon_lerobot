# NERO 筋膜枪装盒仿真

单右臂 MuJoCo 场景包含官方 NERO 和夹爪、桌面、刚体筋膜枪主体、托盘及两路 RGB-D。仿真执行与现有 Code Policy 相同的八维目标，前七个值是关节弧度，最后一个是总夹爪开度，单位米。回放复用现有限位和重定时函数，全程使用物理接触。

## 开始运行

在仓库根目录执行。资产下载固定到上游提交并逐个校验，本机已有缓存时也可以加 `--verify-only`。

```bash
UV_CACHE_DIR=/tmp/leon-uv-cache uv run --no-sync python examples/robot_harness/mujoco/fetch_assets.py

MUJOCO_GL=egl PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache \
  uv run --no-sync --with 'mujoco==3.4.0' python examples/robot_harness/mujoco/simulate.py \
  replay --images --video --require-success
```

首次运行会安装 MuJoCo 3.4.0 到 uv 缓存。已安装时可加 `--offline`。`--images` 和 `--video` 需要可用的 EGL 渲染，省略两项可以只做 CPU 物理回放。在准备好的机器上可将 `replay` 换成 `inspect` 采集起点 RGB-D。若 `body.json` 尚未生成，先运行上一层 README 里的 EP81 编译命令。

`--program` 接受同一 Code Policy 格式的自定义七阶段轨迹。`--gun-offset DX DY` 以右臂基座坐标的米为单位改变初始物体位置，`--gun-yaw-offset DEG` 改变朝向。把固定 EP81 程序放到偏移场景可用作对照，程序本身会保留原来的目标。

`SceneLayout` 有两个默认关闭的选项，已提交的偏移对比结果不受影响：

- `gun_model="measured"`：按 EP81 头部画面量得的枪外形建模，手柄是从 48 mm 收细到 31 mm 的三段圆柱，枪头一侧更长，原点在离手柄自由端 75 mm 的抓取点。默认的 `"box"` 是 RGB-D 定位器和偏移对比评分用的 T 形碰撞模型。
- `exclude_link5_link7=True`：官方模型的 link5 与 link7 网格在所有位姿下都重叠，求解器会报告一个最高 2.5 kN 的常驻接触；排除这一对可以去掉这个假象。

`tests/test_pick_place_sim.py` 用这两个选项把 `plan_pick_place.py` 生成的程序放到真机测得的枪位姿上回放，验收标准与 `replay` 相同。

## 偏移适应

`--gun-offset` 和 `--gun-yaw-offset` 只移动场景里的物体。把固定 EP81 程序放到偏移场景会失败：抓取位置不变，物体不在那里。`adapt_code_policy.py` 按新的物体位姿重新生成轨迹。接近、抓取、抬升按「演示物体位姿 → 新物体位姿」的刚体变换做任务空间变形；转运阶段把变形平滑释放回托盘轨迹；入槽、松夹和撤离保持 EP81 原关节。逆解的零空间锚定在 EP81 关节上，零偏移时逐点还原原程序。

```bash
# 生成适配程序（DX、DY 为米，YAW 为度；也可用 --target-gun X Y YAW_DEG 给绝对位姿）
PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache \
  uv run --no-sync python examples/robot_harness/adapt_code_policy.py \
  --gun-offset 0.035 -0.03 --gun-yaw-offset 20

# 在相同偏移的仿真里回放
MUJOCO_GL=egl PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache \
  uv run --offline --no-sync --with 'mujoco==3.4.0' python examples/robot_harness/mujoco/simulate.py \
  replay --program outputs/robot_harness/code_policy/adapted/body_dx+0.035_dy-0.030_yaw+20.json \
  --gun-offset 0.035 -0.03 --gun-yaw-offset 20 --require-success
```

`replay --localize` 不需要预先给物体位姿：先从头部相机 RGB-D 估计筋膜枪位姿（`localize.py`，假设桌面和托盘是已知夹具），再据此生成并回放适配程序。场景布局只用于评分；估计结果和误差写在 `report.json` 的 `localization` 里，估计不可信时不执行。

`--depth-noise SIGMA` 在定位前给头部深度图加上标准差为 SIGMA 米的噪声，用来检验定位器对真实传感器噪声的适应。定位器按噪声把高度带下限抬到三倍标准差以上，并且不低于枪顶高度的一半，避免噪声桌面点混进枪的点簇。

`compare_offsets.py` 在同一批布局上比较固定 EP81、按真值位姿适配、按 RGB-D 定位适配三种方案，用同一套评分，结果写到 `outputs/robot_harness/mujoco/comparison/<时间>/summary.json`。

```bash
MUJOCO_GL=egl PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache \
  uv run --offline --no-sync --with 'mujoco==3.4.0' python examples/robot_harness/mujoco/compare_offsets.py --localize
```

## Agent 接口和结果

`environment.py` 中的 `NeroSim` 支持 `reset(positions)`、`step(positions, seconds)`、`state()` 和 `observe(camera)`。`observe` 返回 RGB、米制深度、相机内参、光学坐标系到基座的变换以及当前关节反馈。`pixel_to_base` 将图像点和深度换算为基座系三维点。Agent 可从这些观测生成新轨迹，回放评分使用独立的物体真值。

每次运行在 `outputs/robot_harness/mujoco/runs/` 建立一个目录。`scene.xml` 保留完整场景，`trace.jsonl` 逐步记录关节目标、跟踪误差、物体位置和碰撞，`report.json` 记录各阶段与最终判定。开启录制时，`replay.mp4` 展示头部和右腕视角，`observations/*/latest.json` 记录对应的 RGB 图、深度数组和相机参数。`--require-success` 适用于固定布局的回归检查。

回放验收要求主体曾被抬起至少 30 mm，最终位于匹配槽内并被托盘支撑，松夹后稳定，且未检测到臂或夹爪与桌面、托盘的接触。官方模型内的已有自接触单独写进 trace。场景尺寸来自 EP81 的运动学估计，主体和泡棉槽用简化刚体表示。关节重力补偿、伺服增益、质量分布和摩擦用于这一仿真基线，真机抓持力与入槽公差需实测。

官方模型及许可来源记录在 `outputs/robot_harness/mujoco/official/provenance.json`。[AgileX NERO MuJoCo 模型](https://github.com/agilexrobotics/agx_arm_sim/tree/f8cd8b147c75d59e14f90fb0646770eefa268ed0/mujoco/agilex_arm/agilex_nero)
