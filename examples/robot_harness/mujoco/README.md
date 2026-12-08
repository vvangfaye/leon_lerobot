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

## Agent 接口和结果

`environment.py` 中的 `NeroSim` 支持 `reset(positions)`、`step(positions, seconds)`、`state()` 和 `observe(camera)`。`observe` 返回 RGB、米制深度、相机内参、光学坐标系到基座的变换以及当前关节反馈。`pixel_to_base` 将图像点和深度换算为基座系三维点。Agent 可从这些观测生成新轨迹，回放评分使用独立的物体真值。

每次运行在 `outputs/robot_harness/mujoco/runs/` 建立一个目录。`scene.xml` 保留完整场景，`trace.jsonl` 逐步记录关节目标、跟踪误差、物体位置和碰撞，`report.json` 记录各阶段与最终判定。开启录制时，`replay.mp4` 展示头部和右腕视角，`observations/*/latest.json` 记录对应的 RGB 图、深度数组和相机参数。`--require-success` 适用于固定布局的回归检查。

回放验收要求主体曾被抬起至少 30 mm，最终位于匹配槽内并被托盘支撑，松夹后稳定，且未检测到臂或夹爪与桌面、托盘的接触。官方模型内的已有自接触单独写进 trace。场景尺寸来自 EP81 的运动学估计，主体和泡棉槽用简化刚体表示。关节重力补偿、伺服增益、质量分布和摩擦用于这一仿真基线，真机抓持力与入槽公差需实测。

官方模型及许可来源记录在 `outputs/robot_harness/mujoco/official/provenance.json`。[AgileX NERO MuJoCo 模型](https://github.com/agilexrobotics/agx_arm_sim/tree/f8cd8b147c75d59e14f90fb0646770eefa268ed0/mujoco/agilex_arm/agilex_nero)
