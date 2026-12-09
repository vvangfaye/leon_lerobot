# Agentic Harness 接管记录（2026-12-08）

## 仓库与提交

- 接管分支 `claude/agentic-harness`，提交 `27e9a3ed`：Codex 未提交的 harness 与 inference_platform 工作快照（44 个文件），未推送。`codex/pi05-recap-rl` 仍在 `ec3d422b`。
- 提交 `22150c99`：按新枪位姿适配 Code Policy、头部 RGB-D 定位。提交 `42f02099`（2026-12-09）：12-08 真机取放的临时代码移入仓库并补测试（33 个文件）。均未推送。
- 仓库没有配置 `user.name` 和 `user.email`；`42f02099` 沿用了本分支此前提交的作者身份（Wang Yu `<wy892322@icloud.com>`），只对这一次提交生效，没有改 git 配置。
- 其余 Codex 未提交工作没有动：27 个已跟踪文件的改动（`model_comparison`、`nero_to_nero`、`lawam`、`src/lerobot`）和 `examples/model_comparison` 下的未跟踪文件。

## 运行状态

- 12-08 上午：7862 harness 服务（PID 1949690 和 xiaomi worker 1949748）已用 SIGTERM 正常停止，端口已释放。挂起的 codex 沙箱进程已全部结束：4 个 pytest（1577769、1579373、3015063、3015530）和 11-23 的一组 `python -`（2941636、2941643、2941723、2941724）。
- 12-08 11:51 起：`examples/inference_platform/run.py --code-origin` 在后台运行（127.0.0.1:7862），用于下面的真机取放；写交接时仍在运行。
- 12-08 晚：真机取放完成后，右从臂 can1 已回到任务起点并失能。**失能后关节没有保持力，手臂下落**，现在低位伸在桌面上：腕部法兰离桌面约 2.9 cm（腕部外壳可能贴着桌面），夹爪离桌面约 4 cm，未碰到托盘和枪；读数稳定。用户决定保持现状，明天处理。
- `outputs/robot_harness/code_policy/body.json` 已恢复为 EP81 演示程序（sha256 `66011b16…`）。

## 已验证

- 推理平台测试：原有 274 项加新增 14 项全部通过，62 项子检查通过。
- 相机（head、right、left）：以平台的 640×480@30 预览参数各读 150 帧，画面有效，无黑帧，JPEG 解码警告为 0；协商格式为 YUYV。
- `verification/server.log` 里 12-03 之后有 69 条 `Corrupt JPEG data`（最后一条在 12-08 08:13），来源未确定：预览取流走 YUYV，不经过 JPEG 解码。需要重启服务长时间观察才能复现。

## 偏移适应（MuJoCo）

Codex 路线图的第 2、3 步已实现并在仿真中验证。用法见 [MuJoCo 仿真说明](mujoco/README.md) 的「偏移适应」。

- `adapt_code_policy.py`：把 EP81 固定布局程序适配到新物体位姿。抓取前的阶段按物体位姿做任务空间变形，转运阶段把变形平滑释放回托盘轨迹，逆解的零空间锚定在 EP81 关节上。零偏移逐点还原 EP81。接受设备关节限位（与调试包络取交集）。
- `mujoco/localize.py`：从头部 RGB-D 估计筋膜枪位姿，假设桌面和托盘是已知夹具。
- `mujoco/simulate.py replay --localize`：先估计位姿再生成并回放，场景真值只用于评分。
- `mujoco/compare_offsets.py`：同一批布局上比较三种方案。

127 个布局（平移 ±5 cm、偏航 ±30° 的 5×5×5 网格，加 Codex 用过的两个布局），同一套评分：

| 方案 | 成功 |
|---|---|
| 固定 EP81 | 9 / 127 |
| 按真值位姿适配 | 122 / 127 |
| 按头部 RGB-D 定位适配 | 123 / 127 |

- 定位误差平均 0.56 mm，最大 9.0 mm，偏航最大 1.56°，没有不可信的估计。误差超过 2 mm 的 5 个布局都是偏航 −15°，位置误差沿枪身方向；这 5 个布局回放仍成功。原因未查明（12-08 写交接时更正：之前写的"疑似夹爪挡住枪头一端"没有证据）。
- 失败集中在偏移最大的角落：
  - 4 个布局（位移约 7 cm、偏航 15–30°）在接近阶段末尾指尖蹭到桌面 1–2 帧。轨迹显示第 2 关节滞后 1.4–2.1°，属于仿真伺服的粘滑滞后；基线零偏移时同一关节也有约 0.9° 的静态误差。
  - 1 个布局（dx −5 cm、dy +5 cm、偏航 +30°）需要第 6 关节超过设备限位，在生成阶段被拒绝。
- 成功案例里最差入槽偏差 23–24 mm（阈值 25 mm），偏紧。

结果在 `outputs/robot_harness/mujoco/comparison/<时间>/summary.json`，各布局的报告在同目录下。

## 已知差距

- 真机头部相机是 2K USB 彩色相机，设备列表里没有深度相机；仿真用的是 RGB-D。定位路径不能直接搬到真机，需要深度相机，或只用 RGB 加标定好的相机外参和桌面平面。
- 仿真里的筋膜枪和托盘是简化刚体，摩擦是估计值。抓持力、泡棉槽公差、松夹后主体是否被带起，无法在仿真里验证。
- 定位器假设枪的完整外形可见，被遮挡时误差会到厘米级。
- 仿真伺服在角落位姿下的粘滑滞后会让指尖蹭到桌面；仿真增益是 Codex 调过的基线，本次没有改。

## 真机取放（2026-12-08 晚）

枪不在 EP81 的位置（离基座约 40 cm、偏航约 20°），按"看目标 → 生成轨迹 → 抓取"执行，7 个阶段全部执行，枪被抓起并放入托盘，腕部画面确认枪在槽内。

- 头部相机：用 EP81 视频里的肘部三叶标记和腕部接口环标定（`/tmp/claude-handoff/calib/head_camera_link7_pin.json`，重投影 2.5 / 4.6 px）；真机 640×480 画面用单应矩阵配准到 EP81 第 0 帧（RMS 1.62 px）。单应只对桌面平面可靠，桌面上方的点（夹爪）有视差，不能用来核对夹爪位置。
- 枪位姿：手柄自由端加轮廓中心线，经射线与桌面求交得到（`gun_poses.json`）。
- 规划：从枪正上方接近，工具竖直、夹爪横跨手柄；抬升、转运、入槽、松夹、撤离由 EP81 程序按 6 自由度变形得到，入槽末点的枪位姿与 EP81 结束时一致。
- 现场修正：腕部画面量得手柄中心偏左约 4–5 mm，接近前横向修正 4.5 mm；闭合前仍偏约 2.7 mm，入槽段沿夹爪开合方向补偿 2.7 mm。
- 抓取：夹爪目标 31.5 mm，实测停在 39.9 mm（手柄撑住）。EP81 的抬升只有约 1 cm，抬高主要在转运段。
- 运行记录：最后一次运行 `25fe1140…` 7 段全部执行，但因两次完成确认未及时提交而以"决策超时"结束，harness 没有记为 success。用户没有同意补一个原地保持的确认运行。

harness 的几条行为（踩过的坑）：

- 启动时要求程序起点的夹爪值与实测相差不超过 5 mm。
- 接近、松夹、撤离三段会检查夹爪到位（目标与实测相差不超过 2 mm）；夹着东西时保持段的夹爪目标必须用实测值。
- 决策前会重拍画面，腕部画面与观测帧差异过大会丢弃决策；需要在观测发布后几秒内提交。`/tmp/claude-handoff/calib/go.py` 会自动重试。
- 决策窗口 120 秒；`finish` 的 `chunks` 必须是 1–10 的整数，且需要两次确认。

临时代码和观测帧都在 `/tmp/claude-handoff/calib/`（不在仓库里）：`drive.py`、`go.py`、`finish.py`、`park.py`、`plan_hybrid.py`、`make_stage.py`、`survey_check.py`，以及 `real/obs0…obs11` 和 `real/stageA…E.json`。

## 临时代码移入仓库（2026-12-09）

用户同意先做「移入仓库并补测试」和「提交」两项。`/tmp/claude-handoff/calib/` 里的标定、配准、枪位姿测量、专用规划、分阶段续接和驱动脚本已移入仓库，数据在 `examples/robot_harness/calibration/`。用法见 [README.md](README.md) 的「单目定位与专用规划」。

- 新模块：`head_camera.py`、`live_registration.py`、`gun_pose.py`、`calibrate_head_camera.py`、`track_head_features.py`、`wrist_alignment.py`、`plan_pick_place.py`、`stage_program.py`、`drive_harness.py`。
- 修改：`adapt_code_policy.py` 增加 6 自由度变形（`warp_targets` 等）；`mujoco/scene.py` 增加 `gun_model="measured"` 和 `exclude_link5_link7` 两个默认关闭的选项。
- 验证（不依赖 MuJoCo 的部分）：新测试与原有测试全部通过。`plan_pick_place.py` 生成的完整程序与 12-08 现场用的程序逐点一致（只差枪原点常数 0.093 与 0.0935 带来的 ≤3.8e-3 rad）；`stage_program.continue_from` 复现 12-08 的 stageB（逐点一致）、stageC（≤2.5e-4 rad）、stageD（≤3.3e-5 rad）。
- 验证（需要 MuJoCo）：`tests/test_pick_place_sim.py` 和 `tests/test_calibrate_head_camera.py` 已写好，但 12-09 再次执行时被权限分类器拦下，**尚未跑通**。执行命令：`MUJOCO_GL=egl PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache uv run --offline --no-sync --with 'mujoco==3.4.0' python -m pytest -q examples/inference_platform/tests/test_pick_place_sim.py examples/inference_platform/tests/test_calibrate_head_camera.py`。
- 移入时更正的两处：`live_registration.py` 报告的托盘角点误差原先取的是 RANSAC 内点里的最后四个，不是托盘四角；右前角实际偏 7.3 px，已改为四个角都计入。`wrist_alignment.py` 原先用固定阈值和线性外推，勘察高度的画面曝光偏暗时不准，改为逐行 Otsu 阈值加指尖处直接取带状均值。
- 仿真里量得的事实：按实测外形建模的枪重心在枪头之外，会向手柄一侧倾倒约 1–2°，抓取点比枪头中面低 3–4 mm。规划的抓取高度仍用 EP81 的 20 mm。

## 下一步

- 机械臂：用户 12-09 已把筋膜枪放进盒子。需要收尾时用服务自带的"收起并失能"（`drive_harness.py park`，先收拢到折叠位再失能）；"回到任务起点"后直接失能会让手臂下落。
- 跑通上面两个需要 MuJoCo 的测试（需要用户明确批准执行 `mujoco==3.4.0`）。
- 相机 `Corrupt JPEG data` 的来源需要重启服务后长时间观察。
- 尚未做的建议：重复性验证（同一枪位姿多次取放）、真机头部相机外参标定、场景变化阈值复核。
