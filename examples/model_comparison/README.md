# NERO: G0.5 / Xiaomi-Robotics-1 / Cosmos Policy

这套工具让三个**官方实现**使用同一份 NERO 单臂数据。数据准备运行在现有 LeRobot 环境；模型训练和推理各自在独立环境运行。它不替换现有 π0.5/FastWAM，不会打开 CAN、使能机械臂或发送运动命令。

默认数据为 `outputs/pi05_rtc_101_20261031/dataset`。默认沿用原来的 85/16 episode 划分；归一化只使用训练集。已有的全 101 集 π0.5 checkpoint 不能用于这 16 集的离线未见数据比较。

| 模型 | 官方架构及本次适配 | 评测时需要关注 |
| --- | --- | --- |
| [G0.5](https://github.com/OpenGalaxea/GalaxeaVLA) | Qwen3.5 2B 主干在同一自回归序列生成推理与动作 token；保留官方分组动作编码器和可选连续动作分支。NERO 映射到右臂关节与夹爪。 | 动作 tokenizer、分组与归一化必须一致；AR 无效 token 或缺失机械臂动作时报错，官方夹爪 no-op 保持当前观测开度。可分别比较 AR/FM 延迟与误差。 |
| [Xiaomi-Robotics-1](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1) | Qwen3-VL 与 DiT 通过 Mixture-of-Transformers 耦合。NERO 的关节目标先通过 SDK 正运动学转换成工具系相对末端动作。 | 需要正确的 FK、坐标系与夹爪单位；末端预测最终还需要 IK 才能执行。这里测试同步离线预测，未测异步真机控制收益。 |
| [Cosmos Policy](https://github.com/NVlabs/cosmos-policy) | 2B 视频扩散 Transformer 在共享潜在表示中预测动作、未来状态和价值。沿用官方三相机 ALOHA 配方，动作/状态改为 NERO 8 维。 | 还依赖视频 VAE 与真实 T5 文本嵌入；只有成功示教时，不能据此验证失败辨别与价值规划能力。 |

## 数据准备

在本仓库根目录运行：

```bash
uv run --no-sync python examples/model_comparison/run.py inspect
uv run --no-sync python examples/model_comparison/run.py prepare
```

输出在 `outputs/model_comparison/data`：

- `manifest.json`：源数据路径及哈希、训练/验证 episode、相机与动作约定。
- `lerobot/train`、`lerobot/val`：独立元数据和 parquet；视频尽量使用硬链接，跨文件系统时复制。
- `xiaomi/train`、`xiaomi/val`：官方 JSON 格式；`xiaomi/normalization.json` 为训练集统计。
- `cosmos/dataset_statistics.json`：8 维关节/夹爪的训练集统计。

已有输出目录会被拒绝，不会覆盖。保留了源数据的视频时间偏移；单臂身份固定为右臂，不按维度猜测机器人类型。

## 环境和版本

`comparison/recipes.py` 固定三个上游 Git commit。以下命令下载源码，`--install` 会创建独立 Python 环境并下载依赖：

```bash
uv run --no-sync python examples/model_comparison/run.py setup --model g05 --install
uv run --no-sync python examples/model_comparison/run.py setup --model xiaomi --install
uv run --no-sync python examples/model_comparison/run.py setup --model cosmos --install
```

G0.5/Xiaomi 使用本目录的运行依赖列表；Cosmos 使用官方 `uv.lock` 的 `cu128` / `aloha` 配置。源码中的仿真环境不是 NERO 接入的前提。Xiaomi 安装器根据 Python、PyTorch ABI 选择官方 FlashAttention 2 wheel，可用于没有 nvcc 的机器。不要把这些依赖安装到现有 LeRobot 环境。

模型权重分别来自 `OpenGalaxea/G05`、`XiaomiRobotics/Xiaomi-Robotics-1-5B` 和 `nvidia/Cosmos-Policy-ALOHA-Predict2-2B`。G0.5 的模型文件需要 Hugging Face 账号已经取得访问权限。保持权重附带的许可及配置文件。

本次已下载权重的 revision 分别为 `e312be81e90c56a55bcb26b57429bd39a335b449`、`ee21d524b5c52ac961d941e1bc7d6d92836c3d5e`、`68e3f927e98e464a954cc157fd0b37e65e185b45`。

Cosmos 的完整训练还需要 [Cosmos-Predict2-2B-Video2World](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World) 中的 `tokenizer/tokenizer.pth`。直接访问该 HF 仓库时，当前账号返回 403；本机现已通过下方同权重镜像补齐组件。通过 `--cosmos-vae /绝对路径/tokenizer.pth` 指定 VAE。`t5` 命令使用官方 T5 编码器生成本任务文本缓存；已有完整本地 T5 模型目录时，加 `--text-encoder /绝对路径/文本编码器目录`。不会用零向量代替正式文本嵌入。

也可以使用[魔搭的 nv-community 镜像](https://modelscope.cn/models/nv-community/Cosmos-Predict2-2B-Video2World)。新增下载入口只获取所需的 VAE 和 T5 文件（约 10 GB），验证与 NVIDIA 元数据一致的 SHA-256，并校验小配置文件的 Git blob ID；支持分段续传。来源、固定版本和校验结果保存在 `weights/cosmos-assets/provenance.json`。

```bash
uv run --no-sync python examples/model_comparison/run.py assets
uv run --no-sync python examples/model_comparison/run.py t5 \
  --text-encoder outputs/model_comparison/weights/cosmos-assets/text_encoder \
  --output outputs/model_comparison/runs/cosmos_t5
```

使用镜像补齐组件后，给 Cosmos 的训练/推理命令增加 `--cosmos-vae outputs/model_comparison/weights/cosmos-assets/tokenizer/tokenizer.pth`。文本缓存由本任务的真实指令生成，仍使用官方 T5 编码路径。

## 训练

下面是单 GPU、2 步的**真实训练冒烟**，不是正式收敛训练；先验证读取、反向传播和 checkpoint 保存。省略 `--dry-run` 才会训练；加上它只解析/保存配置。

```bash
uv run --no-sync python examples/model_comparison/run.py train --model g05 \
  --checkpoint outputs/model_comparison/weights/g05/g05-base/checkpoints/model_state_dict.pt \
  --assets outputs/model_comparison/weights/g05 \
  --output outputs/model_comparison/runs/g05_trial --steps 2 --batch 1

uv run --no-sync python examples/model_comparison/run.py train --model xiaomi \
  --checkpoint outputs/model_comparison/weights/xiaomi/model_states.pt \
  --output outputs/model_comparison/runs/xiaomi_trial --steps 2 --batch 1

uv run --no-sync python examples/model_comparison/run.py t5 --output outputs/model_comparison/t5_job

uv run --no-sync python examples/model_comparison/run.py train --model cosmos \
  --checkpoint outputs/model_comparison/weights/cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt \
  --output outputs/model_comparison/runs/cosmos_trial --steps 2 --batch 1
```

可以用 `--python /绝对路径/venv/bin/python` 指定已配置好的独立环境；`--gpus 4` 使用 torchrun。`--print-command` 只输出将执行的参数，不启动进程。

磁盘空间有限时，三个模型都可以加 `--weights-only`，保留模型权重、配置及训练日志，省去优化器状态。Xiaomi/G0.5 的周期保存及 Cosmos 的 DCP 保存都遵守此选项。这类检查点可用于推理或重新初始化优化器后继续微调，不能精确恢复原来的优化器状态。将 `--steps` 改为 `1000` 可进行本轮单卡稳定性训练；1,000 步仍不代表任务已经收敛。

G0.5 的官方训练循环在单 GPU 下也需要通信组，启动器会自动使用单进程 torchrun。上述示例输出目录若已存在，需要另选目录。正式训练可提高 `--steps`；默认 10,000 步并不等于该任务的最佳训练长度。

单卡 G0.5 使用 BF16、梯度检查点和 8-bit Adam；同时保留官方 AR/FM 训练目标，推理默认 AR，`--g05-decoder fm` 可以切换。Xiaomi 使用官方模型和 Lightning 训练循环，单卡使用 8-bit AdamW，保存到命令指定目录；这是显式的低显存训练配方，不声称与论文原始优化器逐位一致。Cosmos 保留官方动作/世界模型/价值函数采样与潜在帧布局，配置为 NERO 的 8 维动作。

G0.5 的 BF16 指混合精度计算，主权重保留 FP32，以兼容当前官方融合交叉熵实现。短测时 Xiaomi 的 warmup 自动缩短，避免整个测试都停留在长 warmup 内。当前数据没有独立的成败标签，Cosmos 将这些示教视为成功轨迹；有失败示教时，应先清理或补上真实标签，再用于价值模型训练。

GPU 显存是否足够需要实际测量。2 步成功不代表收敛，更不代表真机任务成功。

## 离线推理与服务

`predict` 从真实数据读取某个 episode/frame，只输出预测文件，不驱动机器人：

```bash
uv run --no-sync python examples/model_comparison/run.py predict --model xiaomi \
  --checkpoint outputs/model_comparison/runs/xiaomi_trial \
  --processor outputs/model_comparison/weights/qwen3-vl-processor \
  --episode 4 --frame 100 --output outputs/model_comparison/eval/xiaomi_ep4
```

本机已下载的 processor 位于 `outputs/model_comparison/weights/qwen3-vl-processor`；启动器会将已有的本地路径转为绝对路径。省略此参数会从 `Qwen/Qwen3-VL-4B-Instruct` 加载。

增加 `--warmup 1 --repeats 3` 可在模型常驻期间预热一次、计时三次；报告保留各次耗时与中位数。该测试重复同一观测，用于测接口和延迟，不等于任务成功率评测。G0.5 默认保留 FP32 权重并使用混合精度推理；`--g05-dtype bf16` 可单独评估低精度权重，报告会记录这一选择。

输出包含 `prediction.npz`、`prediction.json` 和原始启动参数，记录动作空间、推理耗时及 CUDA 峰值显存。G0.5 推理需要微调后保存的 NERO processor、归一化和权重；拒绝把 R1/SO-101 的配置伪装成 NERO checkpoint。

G0.5 的官方 `dropout_noop_parts` 会省略整个动作段内保持不变的夹爪 token。与上游 `serve_policy_roboarena.py` 一致，只有检查点启用该规则且返回明确的 `_absent_keys` 时，适配层才保持当前观测的夹爪开度；报告记录保持次数。缺失机械臂动作、空动作 token、未声明 no-op 的缺失夹爪仍然报错，FM 分支仍要求完整输出。

`serve` 使用同样参数，增加 `--port 8766`，提供只监听 `127.0.0.1` 的持久模型进程。`comparison.transport.request` 接收 NumPy 观测并返回 `Prediction`。协议限制消息大小，禁用 pickle。模型进程不加载机器人 SDK；Xiaomi 的 FK 锚点由机器人所在进程提供。

三者的输入均为原始 `head/left/right` RGB、8 维关节状态和任务文字。返回动作的物理含义：

| 模型 | 返回值 |
| --- | --- |
| G0.5 | `(T, 8)`：7 关节弧度 + 夹爪开度米；通过官方 processor 还原相对动作 |
| Xiaomi | `(30, 10)`：基座系 xyz 米、旋转矩阵前两列、`20*夹爪开度(m)-1`；交给现有 NERO EEF 检查与 IK 后才能执行 |
| Cosmos | `(50, 8)`：7 关节弧度 + 夹爪开度米；按保存的训练集统计反归一化 |

Xiaomi 的模型目标是**当前工具坐标系**下的 SE(3) 增量，夹爪也是相对开度。未观测的左臂、腰部和底盘在训练及推理中均屏蔽。Cosmos 没有借用原始 ALOHA 任务名：任务文字直接来自 NERO 数据，T5 缓存必须用该文字真实生成。

真机执行通过下文的部署入口接入已有推理平台，沿用动作边界、速度、反馈新鲜度和停止检查；Xiaomi 先经过受限 EEF IK 转换。不要直接把 `prediction.npz` 写入电机。

## NERO 真机推理入口

推理平台现在可选择 Xiaomi-Robotics-1、G0.5 和 Cosmos Policy。三者的模型环境分别启动，只监听本机回环地址；卸载、超时或取消预测会结束本次拥有的模型进程。加载阶段先用保存的验证集观测预热，完成后才显示已加载，避免 G0.5 首次编译超过实时观测的 10 秒时效。预热结果会丢弃，实际执行重新采集观测。平台始终使用原有设备线程发送命令，读取和加载模型本身不会连接机械臂。

当前准备好的部署目录在 `outputs/model_comparison/deployments/`：

| 目录 | 原生检查点 | 平台收到的动作 |
| --- | --- | --- |
| `xiaomi_1000` | 已完成的 Xiaomi 1,000 步检查点 | 30×8，末端动作经 NERO FK/受限 IK 转为关节弧度和夹爪米 |
| `g05_1000` | 已完成的 G0.5 1,000 步检查点，FM / BF16 | 32×8，原生 processor 还原的关节和夹爪动作 |
| `cosmos_1000` | 已完成的 Cosmos 1,000 步检查点 | 50×8，原生反归一化后的关节和夹爪动作 |

部署目录保存配置、预热观测及必要的链接，不复制大权重。配置固定到创建时的具体检查点，记录文件大小、修改时间，小配置另存 SHA-256；原文件被改动或清理后加载会失败。不要清理正在使用的检查点。模型、统计文件、任务文字与本批 **NERO 七关节单右臂、30 Hz、head/left/right 三路 RGB** 数据绑定，普通六关节 Piper 和左臂会被拒绝。

启动已有平台：

```bash
uv run --no-sync python examples/inference_platform/run.py --port 7862
```

在界面选择 `NERO → 单臂 → 关节空间`，选所需模型及其部署文件夹。默认每次只执行预测的前 **5 步**，然后重新采集观测。可调整预测/执行步数；原生模型内部仍计算完整动作段，再截取所需前段。RTC、RECAP 与人工接管训练功能暂不用于这三个后端。Xiaomi 内部使用末端表示，但界面的部署动作空间仍选“关节空间”。

加载模型后再按实物分配 `right_follower` 和三个相机用途，确认设备后才能执行。所有提示词需使用部署配置 `native_deployment.tasks` 中的原始任务文字，Cosmos 的 T5 缓存与它精确匹配。本任务为：

> Pick up the massage gun body, orient it correctly, and place it into its matching slot in the packaging tray. Gently press it down until fully seated, then release it and withdraw the gripper.

无需硬件即可验证配置或测试真实 GPU 推理：

```bash
uv run --no-sync python examples/model_comparison/deploy.py check \
  --deployment outputs/model_comparison/deployments/xiaomi_1000

uv run --no-sync python examples/model_comparison/deploy.py probe \
  --deployment outputs/model_comparison/deployments/xiaomi_1000 \
  --request outputs/model_comparison/training_20261109/eval_xiaomi.request.npz \
  --output outputs/model_comparison/deployments/my_xiaomi_probe
```

`probe` 只读取磁盘观测，保存原生预测和转换后的关节动作，结束后释放模型；它不发送动作，也不证明任务成功。模型日志位于部署目录的 `sessions/<id>/server.log`。当前 1,000 步 Cosmos 检查点在已测验证帧上的关节变化超过现有 0.20 rad 限制，规划器会拒绝该动作段；不会为使短训权重通过而放宽限制。

5 万步训练完成后，按同一命令创建新部署，三个模型的 `--checkpoint` 均可传训练输出目录：

```bash
uv run --no-sync python examples/model_comparison/deploy.py prepare \
  --model xiaomi \
  --checkpoint outputs/model_comparison/runs/train_50000_20261109_xiaomi \
  --output outputs/model_comparison/deployments/xiaomi_50000

uv run --no-sync python examples/model_comparison/deploy.py prepare \
  --model g05 --g05-decoder fm --g05-dtype bf16 \
  --checkpoint outputs/model_comparison/runs/train_50000_20261109_g05 \
  --output outputs/model_comparison/deployments/g05_50000

uv run --no-sync python examples/model_comparison/deploy.py prepare \
  --model cosmos \
  --checkpoint outputs/model_comparison/runs/train_50000_20261109_cosmos \
  --output outputs/model_comparison/deployments/cosmos_50000
```

正在训练的 `last` 链接会变化；生成部署时会固定到当时的完整文件，不会跟随它热切换权重。应在相应训练完成后生成上述正式部署。

## 测试

```bash
uv run --no-sync pytest -q examples/model_comparison/tests
uv run --no-sync ruff check examples/model_comparison
```

`NERO_TEST_UPSTREAM` 设置为上游源码父目录时，额外运行官方 Xiaomi 数据加载器及 Cosmos 采样契约测试；该测试环境需要相应依赖。测试里的零 T5 向量只用于检查张量布局，不写入正式数据，也不计为真实模型推理验证。

## 本机验收：2026-11-08

数据共 101 集、37,889 帧，按既有划分保留 85 集训练、16 集验证。以下为 RTX 4090 48GB 上的结果；两个已运行模型各训练 **2 步**。延迟来自验证集原始 episode 4 / frame 100，预热 1 次、测量 3 次，不包含模型加载和数据文件读取。

| 配置 | 实际结果 | 推理中位耗时 | 推理阶段峰值显存 |
| --- | --- | --- | --- |
| Xiaomi-Robotics-1，BF16 | 训练、参数更新、检查点重载、30×10 末端动作均通过 | 116.6 ms | 9.74 GiB |
| G0.5，AR / FP32 权重 | 训练、验证集前向、检查点重载、32×8 关节动作均通过 | 354.4 ms | 14.97 GiB |
| G0.5，FM / BF16 权重 | 同一检查点的独立连续动作分支通过，32×8 输出 | 149.6 ms | 5.97 GiB |
| Cosmos Policy | 首次验收仅通过数据、配置和权重形状检查；完整测试见下一节的 11 月 9 日补测 | — | — |

Xiaomi 两步训练峰值为 29.47 GiB。G0.5 FM 冷启动及预热峰值为 11.00 GiB，高于表中的稳态推理值。AR/FM 通过实际执行开关独立运行，训练仍保留官方两个目标。

同一个 G0.5 短训检查点在 **AR / BF16 权重**配置下未返回右夹爪 token，被当时的严格检查拒绝。11 月 9 日的 1,000 步测试进一步确认了官方夹爪 no-op 规则，并修正了这一过度拒绝；因此早期结果不能单独归因于 BF16 精度。当前仍默认保留 FP32 权重。空 action token、缺失机械臂动作不会被当成正常动作返回。这个结果不能推断模型正式收敛后的成功率。

Cosmos 官方 VAE 仓库访问仍返回 403，真实任务的 T5 缓存也尚未生成。权重形状检查排除了注意力后端的 28 个序列化附加状态，没有缺失学习参数或形状不匹配；这项检查不包含模型前向。

16 项测试全部通过，Ruff 检查和格式检查通过。完整记录位于 `outputs/model_comparison/verification.json`，JUnit 记录位于 `outputs/model_comparison/pytest.xml`。本次只进行了离线测试，没有驱动机械臂，也没有测试 H100 多卡训练。

保留的可加载检查点：

- Xiaomi：`outputs/model_comparison/runs/xiaomi_smoke_v4`。
- G0.5：`outputs/model_comparison/runs/g05_smoke_v7/last.pt`。

可直接复测现有检查点，无需重新训练：

```bash
uv run --no-sync python examples/model_comparison/run.py predict --model xiaomi \
  --checkpoint outputs/model_comparison/runs/xiaomi_smoke_v4 \
  --processor outputs/model_comparison/weights/qwen3-vl-processor \
  --episode 4 --frame 100 --warmup 1 --repeats 3 \
  --output outputs/model_comparison/eval/my_xiaomi_check

uv run --no-sync python examples/model_comparison/run.py predict --model g05 \
  --checkpoint outputs/model_comparison/runs/g05_smoke_v7/last.pt \
  --g05-decoder ar --g05-dtype fp32 \
  --episode 4 --frame 100 --warmup 1 --repeats 3 \
  --output outputs/model_comparison/eval/my_g05_check
```

将最后一个命令的参数改为 `--g05-decoder fm --g05-dtype bf16`，并换一个输出目录，可复测连续动作分支。

## Cosmos 补测：2026-11-09

已从魔搭镜像下载并校验 10 个文件（共约 10.24 GB），包括原版 VAE、两个 T5 权重分片及配套配置。二进制 SHA-256 与 NVIDIA 元数据一致，小配置文件也通过官方 Git blob ID 校验。下载来源与逐文件结果见 `outputs/model_comparison/weights/cosmos-assets/provenance.json`。

本任务的真实 T5 缓存已生成；内容为非零、有限值的 `(1, 512, 1024)` BF16 张量。VAE 也通过真实 NERO 图像的编码、解码检查。

随后在同一张 RTX 4090 48GB 上完成：

- 从官方 Policy 权重进行 **2 步微调**，确认参数发生更新；训练日志峰值显存 **29.74 GiB**。
- 保存并重载微调检查点，输出完整 `(50, 8)` 关节动作。
- 同一留出观测预热 1 次、计时 3 次，中位耗时 **738.7 ms**；推理阶段峰值 **4.72 GiB**，加载及预热峰值 **7.55 GiB**。
- **24 项测试通过**，包含镜像哈希、断点续传、单卡启动、预训练权重格式转换和导出回归检查。

原生 DCP 训练器会忽略直接传入的 `.pt` 预训练权重，因此本入口先将它转换成 DCP，再加载全部学习参数；加载日志确认没有缺失或形状不匹配。训练结束后自动导出可用于推理的 `model.pt`。转换缓存放在训练输出父目录的 `.cosmos_dcp` 下。

现有检查点可直接复测：

```bash
uv run --no-sync python examples/model_comparison/run.py predict --model cosmos \
  --checkpoint outputs/model_comparison/runs/cosmos_smoke_20261109_v5/model.pt \
  --cosmos-vae outputs/model_comparison/weights/cosmos-assets/tokenizer/tokenizer.pth \
  --episode 4 --frame 100 --warmup 1 --repeats 3 \
  --output outputs/model_comparison/eval/my_cosmos_check
```

更新后的汇总仍在 `outputs/model_comparison/verification.json`。这些是流程和延迟测试，尚未验证正式训练收敛或真机任务成功率。

## 单卡 1,000 步训练：2026-11-09

已按 Xiaomi → G0.5 → Cosmos 顺序，在本机 RTX 4090 48GB 上分别完成 1,000 个优化步。三者均从各自官方权重开始，batch=1，使用原来的 85/16 episode 划分。为控制磁盘占用，本轮使用 `--weights-only`；参数抽样比较确认相对预训练权重发生更新。

| 模型 | 训练总耗时（含加载和保存） | 训练峰值显存 | 检查点重载结果 |
| --- | --- | --- | --- |
| Xiaomi-Robotics-1 | 7 分 40 秒 | 29.47 GiB | 通过，30×10 末端动作 |
| G0.5 | 12 分 06 秒 | 34.91 GiB | AR / FP32 和 FM / BF16 均通过，32×8 关节动作 |
| Cosmos Policy | 11 分 34 秒 | 29.88 GiB | 通过，50×8 关节动作 |

重载测试使用同一留出观测（源 episode 4、frame 100），预热 1 次后测量 3 次。中位延迟依次为 Xiaomi 117.3 ms、G0.5 AR 278.0 ms、G0.5 FM 147.3 ms、Cosmos 746.6 ms。G0.5 AR 的四次调用均使用了官方夹爪 no-op 规则，夹爪列保持观测开度；FM 独立预测完整动作。该结果不是整套验证集的动作误差或真机成功率。

本轮发现并修正了对 G0.5 夹爪 no-op 的过度拒绝，保留首次失败日志。修复遵循上游 RoboArena 客户端的语义，没有改动模型权重或补造动作 token。缺失机械臂动作与无效 token 仍会报错。**27 项测试通过**，本轮 JUnit 报告、日志和汇总位于 `outputs/model_comparison/training_20261109/`。

本轮检查点：

- Xiaomi：`outputs/model_comparison/runs/train_20261109_xiaomi/last.ckpt`（推理时传其所在目录）。
- G0.5：`outputs/model_comparison/runs/train_20261109_g05/last.pt`。
- Cosmos：`outputs/model_comparison/runs/train_20261109_cosmos/model.pt`。

按本轮稳定步速估算，单卡 100,000 步约需 Xiaomi 12 小时、G0.5 18–20 小时、Cosmos 18 小时，另计保存与验证时间。尚未启动 100,000 步任务；先依据本轮结果选择模型。长训前需补充分散于留出 episode 的评估，并使用可恢复优化器状态、滚动保留检查点的保存策略。

## 顺序长训与恢复

单独训练 Xiaomi，并把有效 batch 增至 8，可使用 `--models xiaomi --batch 1 --grad-accumulation 8 --steps 100000`。这里的 `steps` 是优化器更新次数，对应 800,000 个单样本数据批次；状态文件同时记录更新次数和数据批次数，不把二者混为同一进度。保持原有 85/16 集划分和 XR-1 微调范围，不复用此前 50,000 步检查点的新训练从官方预训练权重开始。

```bash
uv run --no-sync python examples/model_comparison/train_sequential.py \
  --models xiaomi --steps 100000 --batch 1 --grad-accumulation 8 \
  --run-name xiaomi_effective8_100k_20261110 \
  --output outputs/model_comparison/xiaomi_effective8_100k_20261110 \
  --save-every 1000 --keep-checkpoints 1 --min-free-gib 20
```

`--models` 默认仍依次选择三个模型；非默认梯度累积目前只支持 Xiaomi 单模型。保留数量为 1 时，在新检查点完整写入后才删除同一训练目录的旧检查点；原有其他训练结果不受影响。为给临时保存留出空间，本次有效 batch=8 的运行选择该保留数量。

`train` 默认保存模型和优化器等训练状态，`--save-every` 控制保存间隔，`--keep-checkpoints` 控制只保留最近几份完整检查点。G0.5 写入完成后原子更新 `last.pt`，保留最终优化器状态；Xiaomi 使用可保存读取位置的 `StatefulDataLoader`。`--weights-only` 仍可用于只需推理权重的试验，但不能用这种文件进行完整状态恢复。

已实测三个模型从第 1 步恢复到第 2 步，并验证旧检查点保留数量。G0.5 的量化优化器元数据按原结构恢复，避免上游通用形状检查误删 `qmap` / `absmax` 状态；实测 553 个量化参数的优化器计数均延续到 2。长训相关适配与队列共 36 项测试通过，恢复测试记录在 `outputs/model_comparison/long_50000_20261109/verified_resume.json`。

以下命令顺序训练三个模型，各 50,000 步，batch=1，每 5,000 步保存，仅保留最近两份完整检查点：

```bash
uv run --no-sync python examples/model_comparison/train_sequential.py \
  --output outputs/model_comparison/long_50000_20261109 \
  --run-name train_50000_20261109 \
  --steps 50000 --batch 1 --save-every 5000 --keep-checkpoints 2
```

队列的 `status.json` 记录当前模型、PID、步数、日志及完成状态。三者从官方预训练权重开始，使用同一份已准备的数据。每个模型结束后进行离线重载检查，再启动下一个；G0.5 的结束检查使用 FM 分支。剩余空间低于 20 GiB 或出现非有限 loss 时，队列会停止并保留最近的完整检查点。

中断后，在原命令末尾加 `--resume`，队列会跳过已完成模型并从未完成模型的最近完整检查点继续。单模型恢复使用 `run.py train --resume /完整检查点路径`，其中 `--steps` 表示恢复后的目标总步数。Xiaomi 路径为 `last.ckpt`，G0.5 为 `last.pt`，Cosmos 为包含 `model/optim/scheduler/trainer` 的 `iter_XXXXXXXXX` 目录。

这只恢复训练状态，不代表数值计算在不同硬件或软件版本上逐位一致。单帧重载检查也不能替代独立验证集评价或真机成功率测试。

## Xiaomi 迁移到 SCO 四卡：2026-11-11

本次从单张 RTX 4090 的第 **30,000 个优化步**迁移到 **4 × H100 80GB**，目标仍为 100,000 个优化步。每卡 batch=1、梯度累积=2，有效 batch=8，与原单卡 batch=1、梯度累积=8 相同。四个 rank 分别核对恢复的模型、优化器步数和学习率调度器步数；只有全部 rank 完成至少 20 次新更新、loss 有限且集群状态仍在运行时，迁移控制器才停止原本机训练。

检查点和数据经私有 AOSS 上传、再由集群内网下载到 AFS，并校验完整 SHA-256；SSH 仅用于签名、代码和状态查询。集群环境保存在 AFS，使用 Python 3.12、PyTorch 2.8.0+cu128、FlashAttention 2.8.3 和无 GUI 依赖的 OpenCV。环境准备阶段实际验证了模型导入，随后用独立四卡任务验证了恢复和参数更新。

单卡检查点里的 `StatefulDataLoader` 游标不能直接用于四卡的较短分片。迁移时仅重建数据读取顺序，保留权重、优化器、学习率和全局优化步；不是从头训练。新检查点记录卡数、每卡 batch 和梯度累积配置，以后同配置恢复保留数据游标，配置变化时重建游标。

相关入口：`migrate_xiaomi.py` 上传并校验文件，`sco_stage_xiaomi.py` 准备集群环境，`train_sco_xiaomi.py` 启动四卡训练，`continue_sco_migration.py` 校验训练后切换本机状态。上传、提交、逐 rank 恢复和本机停止结果保存在 `outputs/model_comparison/sco_migration_20261110/`。

初次四卡验证任务为 `nero-xr-b8-resume-1111b`。AFS 训练目录为 `/mnt/afs/260010165/leon_lerobot/outputs/model_comparison/runs/xiaomi_sco_effective8_100k`，其中 `runtime_status.json` 记录实际优化步和逐 rank 校验结果，`driver.log` 记录训练日志，`resume_rank_*.json` 记录恢复与更新证据。每 500 个优化步保存一次完整检查点，仅保留最近两份；`last.ckpt` 指向可恢复的最新检查点。任务有 30 小时时限，单次占用上限为 120 GPU 小时。

## 四卡吞吐优化与固定样本预算：2026-11-11

在同一份 30,500 步完整断点上，各方案分别预热 20 个优化步、计时 60 步。每个 rank 独立验证优化器和学习率状态、有限 loss、完整 batch 和训练参数数量；所有方案均保持 4,724,266,496 个可训练参数。跨 batch 大小时按样本吞吐比较，避免把单步耗时误当作完成同等训练量的时间。

| 每卡 batch / 累积 | 重计算 | 秒/优化步 | 样本/秒 | 峰值预留显存/卡 |
| --- | --- | --- | --- | --- |
| 1 / 2 | 前馈与视觉开启 | 1.257 | 6.37 | 47.5 GiB |
| 2 / 1 | 前馈与视觉开启 | 0.737 | 10.85 | 49.8 GiB |
| 4 / 1 | 前馈与视觉关闭，梯度缓冲复用 | 0.728 | 21.98 | 57.6 GiB |
| 8 / 1 | 前馈与视觉关闭，梯度缓冲复用 | 0.891 | 35.93 | 77.2 GiB，余量不足 |
| **8 / 1** | **前馈与视觉开启，梯度缓冲复用** | **0.965** | **33.18** | **52.5 GiB** |

当前选用 `NERO_XR_PRESET=capacity8_checkpoint`，全局 batch=32。当前任务为 `nero-xr-speed-1111a`；先进行上述有界对比，再自动继续正式训练。原始对比数据和逐 rank 记录保存在 AFS 的 `outputs/model_comparison/speed_tuning_20261111/`。本机 `outputs/model_comparison/sco_migration_20261110/` 保留代码版本、切换过程与验收记录。

用户要求保持原计划的约 800,000 个训练样本。30,500 步已经按 batch=8 处理 244,000 个样本，剩余 556,000 个样本按 batch=32 需要 17,375 次更新，因此最终累计更新步改为 **47,875**。目录名仍保留初次运行时的 `effective8_100k`，实际预算以 `runtime_status.json` 为准。

学习率不重新预热，也不直接把原来的 100,000 步余弦计划压成 47,875 步：原计划中的进度按已处理样本数映射，例如新训练的一个更新对应原计划的四个更新。新检查点保存 `nero_sample_budget`；恢复时从已消耗样本数计算剩余更新次数，继续原学习率范围与样本进度。

## 后续两模型各 80 万样本：2026-11-11

**最新状态：用户已暂停 G0.5 和 Cosmos Policy 的自动接续，把后续 H100 时间用于其他任务。控制器已停止，取消标记阻止自动重建或重启；现有权重、数据和运行记录保留。Xiaomi 当前训练继续。下述内容为暂停前的计划。**

当前授权顺序为 **Xiaomi 完成 → G0.5 → Cosmos Policy**，两个后续模型各处理约 **800,000 个训练样本**。这里按优化器实际消耗的观测样本计数，包括重复抽取同一训练集，不是新增 80 万个不同的采集帧。它们从各自官方基础权重开始，继续使用相同 85/16 集划分；之前单卡 50,000 步的结果独立保留。

控制器部署在 `slai-jiang2-local` 的 `/mnt/data1/faye/code/leon_lerobot_followup_800k_20261111`，`status.json`、`plan.json` 与 `controller.log` 保存状态、冻结参数和日志。先核对 Xiaomi 与资产准备任务的准确 UID 和成功终态，再顺序提交两个四卡任务；每次最多占用四张保留额度 H100，每个任务最长 30 小时。失败时停止队列；接近时限且已有完整断点时，只允许一次受控恢复。

计划中的作业名分别为 `nero-g05-800k-1111a` 和 `nero-cosmos-800k-1111a`。它们会在同一份官方权重上分别测试每卡 batch=8、4、2、1，每组预热 20 次更新后测量 60 次，核对全部四个 rank 的步数、有限梯度/损失、吞吐和显存，再选峰值预留显存低于 75 GiB 且吞吐最高的一组。正式更新数为 `800000 / (4 × 每卡 batch)`；例如每卡 batch=8 时为 25,000 步，每卡 batch=4 时为 50,000 步。正式训练保存完整优化器断点，每 1,000 步保存、保留最近两份；达到样本目标且最终断点校验通过后才启动下一个模型。

大权重和本机已验证的原生 CUDA 扩展通过私有 AOSS 上传并由集群内网下载，每个文件校验 SHA-256；SSH 只传签名、少量代码和状态。资产准备任务重建 Python 3.10 的两个独立环境，保留各自已验证的依赖版本。CPU 阶段检查导入、训练/验证集和真实 T5 缓存，Cosmos 完整配置与反向传播仍须在 GPU 阶段检查，CPU 导入成功不能替代四卡验收。

本机 RTX 4090 已分别完成 G0.5 与 Cosmos **80 次真实优化器更新**，新增进度和吞吐记录可用；这只是单卡入口短测，不是四卡性能结果或任务成功率。记录在 `outputs/model_comparison/followup_800k_20261111/local_smoke/`。

相关脚本：`prepare_followup_assets.py` 生成和上传资产；`stage_followup_on_sco.py` 下载并准备环境；`prepare_followup_plan.py` 冻结代码及样本预算；`deploy_followup_queue.py` 部署未启动后续模型的控制器；`followup_queue.py` 管理作业顺序；`run_sco_followup.py` 在四卡任务内完成 batch 测试、训练与断点验收。AFS 输出为 `/mnt/afs/260010165/leon_lerobot/outputs/model_comparison/followup_800k_20261111/runs/{g05,cosmos}/`。本地的 `followup_800k_20261111` 目录保留上传、代码版本、控制器部署及验证回执。

## Xiaomi 四卡结果取回与界面接入

`return_xiaomi.py` 对应本轮最终 **47,875 步 / 800,000 个样本**。它提交独立 CPU 导出任务，等待训练结果和最后断点均完成后，经过私有 AOSS 取回完整 checkpoint、模型配置及数据统计；不延长 H100 的训练任务，也不恢复已暂停的 G0.5/Cosmos 队列。认证保留在 slai-jiang2，短期签名通过内存和 FIFO 交付。

```bash
uv run --no-sync python examples/model_comparison/return_xiaomi.py
```

下载直接按范围写入一个可恢复的临时文件，校验完整 SHA-256 后才公布最终文件，避免存放两份完整大权重。原始完整训练断点保存在 `outputs/model_comparison/runs/xiaomi_sco_800k_20261111/`；下载、来源及校验记录在 `outputs/model_comparison/return_800k_20261111/`。该入口保留唯一作业及上传回执，重试先核对已有任务，不重复创建。

校验通过后创建部署 `outputs/model_comparison/deployments/xiaomi_800k_20261111`，由现有推理界面的 checkpoint 扫描直接发现。界面选择 **NERO → 单臂 → 关节空间 → Xiaomi → xiaomi_800k_20261111**，默认执行前 5 步；沿用原来的相机、动作边界和设备确认流程。模型加载可以独立于机械臂连接进行；离线验证记录不等于实物抓取成功率。

2026-11-11 已完成取回：完整 checkpoint 为 19,829,524,545 字节，SHA-256 与 AFS 导出一致；本地验证模型、优化器均到 47,875 步。RTX 4090 已完成真实模型加载与保存观测的离线预测，返回 30×8 有限动作，本次预测约 832 ms。原 7862 服务已更新并默认加载新模型，保留原有 5 个 π0.5 选项、相机分辨率和任务起点。服务仍使用原来的 `outputs/pi05_200k_deploy_20261104/serve.py` 入口；旧启动器备份及完整验收记录位于 `outputs/model_comparison/return_800k_20261111/`。重启后设备保持未连接，执行前仍需在界面连接并确认本次设备。
