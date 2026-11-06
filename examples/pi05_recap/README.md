# NERO π0.5：带原策略保护的宏动作离线 RL

该实验从原始无 RTC 的 π0.5 SFT 检查点更新动作专家，面向右从臂抓取筋膜枪主体、
放入包装槽、轻压就位并撤回。实现采用 RECAP 的价值与优势条件思想，不是原论文的完整复现。
当前版本使用完整宏动作的 MC 优势、整集交叉拟合价值模型、可信成功动作筛选与冻结原策略的约束。

第一轮出现能力退化：限速插值后的实际命令被作为原始动作监督，短时优势标签又用于整段50点目标，
总体验证还掩盖了自主成功组的价值误差。默认入口现已禁止使用这些逐帧标签继续训练actor。
原文件、原SFT检查点和首轮实验结果保留用于审计。

参考：[Physical Intelligence RECAP](https://www.pi.website/blog/pistar06)、
[RLinf RECAP](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html)。

## 采集与动作合同

使用现有推理页面：原无RTC π0.5、右从臂can1、三路相机和原任务指令。
开启「RL经验采集」与保存，关闭RTC。单集由Linux按时限运行，可以切换Mac界面；
关闭或刷新页面仍请求停止。持续执行和回位保留原有页面监护。右主臂人工干预采集现由推理界面的独立开关启用，使用 v2 分段记录；见 `examples/inference_platform/README.md` 的“右主臂人工干预采集”。混合人工的记录须通过 `intervention_data` 导出分段掩码，不能直接混入原自主 RECAP 管线。

停稳并保存后，由操作者按实际结果标注成功或失败。到时、停止和成功是不同事件。
没有标签、设备异常、保存失败的集不用于策略更新。

新采集代码在重启推理进程后生效，分别记录：

- LeRobot `action`与`rl_provenance.jsonl`：owner实际下发的目标，用于执行审计。
- `inference.json`完整宏动作：模型实际看到的录制帧、图像/状态时间戳、原始预测、
  限速计划、完整下发命令和执行完成状态，用于actor监督。

策略从已写入的观测帧取输入，避免按预测结束时间猜训练图像。
严格审计只接受未裁剪、完整执行且能与输入帧及真实命令核对的原始动作段。
未执行尾巴不作为标签；原始数据不原地改写。

旧记录缺少精确输入锚点时，默认严格入口的`--allow-legacy-timestamp-estimate`只用于审计。
下文另有显式授权的近似实验入口；两种合同和模型元数据分开保存。
旧健康轨迹仍可用于价值拟合。反馈龄超过100ms的帧只在离线监督中屏蔽，不改变真机停止阈值。

## 价值与整段标签

奖励默认每秒成本1、失败终态额外成本120、成功终态额外成本0，按实际时间计算。
这些是实验参数，不是传感器测得的物理量。

价值拟合采用来源/结果/episode平衡、低容量正则ensemble。每个训练观测的标签只能来自未训练过
该整集的OoF成员；原验证集不参与拟合或超参选择。分别报告成功与失败的误差、基线、整集离散程度
和不确定性，总体改善不能覆盖分组退化。逐结果MSE门槛是实验保守筛选，并非Bayes价值的理论必要条件。

完整动作段只使用一个MC优势：`G(anchor) - V_OoF(anchor)`。
不再强制选前30%，也不把两帧的标签广播到未来50帧。
优势需超过ensemble分散程度和训练OoF残差门槛，并获得成员符号支持；这些门槛不是已校准置信区间。
价值不合格时，actor阶段明确停止。

本轮保守版本仅用可信成功宏动作更新actor；失败与不确定轨迹用于价值学习。
默认75%专家、25%合格自主宏动作，来源内先按整集再按段采样。
保留原85/16条示范划分；新经验按整集划分，actor训练和验证都需合格宏动作。

## 命令

在项目根目录执行，输出使用新目录。先检查宏动作审计，再进行后续阶段。

```bash
UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap prepare \
  --checkpoint outputs/train/pi05_no_rtc_fascia_gun_101_20261102/checkpoints/100000/pretrained_model \
  --demo-root outputs/pi05_rtc_101_20261031/dataset \
  --split-plan outputs/pi05_rtc_101_20261031/training_plan.json \
  --rollouts outputs/rl_experience/nero/fascia_gun --skip-invalid-rollouts \
  --output outputs/recap_corrected/manifest.json

UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap audit-chunks \
  --manifest outputs/recap_corrected/manifest.json --output outputs/recap_corrected/chunk_audit.json

UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap cache-features \
  --manifest outputs/recap_corrected/manifest.json --output outputs/recap_corrected/features \
  --failure-penalty 120 --time-cost-per-second 1 --gamma-per-second 1

UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap train-value \
  --cache outputs/recap_corrected/features --output outputs/recap_corrected/value

UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap label-advantages \
  --manifest outputs/recap_corrected/manifest.json --cache outputs/recap_corrected/features \
  --value outputs/recap_corrected/value --output outputs/recap_corrected/advantages

UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap train-policy \
  --manifest outputs/recap_corrected/manifest.json --labels outputs/recap_corrected/advantages \
  --output outputs/train/pi05_recap_corrected \
  --steps 200 --learning-rate 2e-7 --batch-size 1 --grad-accumulation 4 \
  --demo-fraction 0.75 --anchor-weight 1
```

首轮131集旧清单/冻结特征可用于审计和价值实验；旧actor标签不能续训。
`train-value`质量不足时写完整模型及blocked报告再报错，篡改JSON的passed不能绕过重新验收。
`label-advantages`缺严格宏动作时同样先写审计与blocked原因再停止。

## 复用旧记录的近似离线实验

`legacy_alignment`提供单独的显式实验合同。它估计旧预测的输入帧，并用真实下发命令核对原始
动作路径、时钟偏移和完成度，输出时间不确定性、执行证据、来源哈希和逐段排除原因。
未执行尾段、不确定路径、失败集不会成为actor目标；原文件保持不变。
近似记录不会被重命名成严格对齐记录，原85/16示范与自主轨迹的整集划分保留。

旧30集的独立价值验证显示，首状态的验证集成功预测AUC仅0.50；`G−V`符号实际上完全跟随
最终成功/失败标签。因而本轮选择**最终成功筛选的原始动作 + 原SFT teacher约束**，
不使用这个critic的优势权重，不声称是已经验证的RECAP更新。查看
`outputs/recap_legacy_pilot_20261103/value_validation/value_validation.json`可复核整集评估。

```bash
UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync python -m examples.pi05_recap.legacy_pilot \
  --manifest outputs/pi05_recap_round1_20261103/manifest.json \
  --labels outputs/recap_legacy_pilot_20261103/alignment.json \
  --output outputs/train/pi05_legacy_outcome_pilot_20261103 \
  --allow-approximate-pilot --steps 200 --learning-rate 2e-7 \
  --demo-fraction 0.75 --anchor-weight 2 --batch-size 1 --grad-accumulation 4 \
  --production-url http://127.0.0.1:7862 --cuda-memory-cap-gib 24
```

近似实验继续使用原任务文本，导出`offline_pilot.json`而非`recap_policy.json`，因此部署时不会
自动添加正优势提示词。训练只写新候选目录，不替换推理页面中的原模型。
指定`--production-url`后，若页面启动真机任务或服务不可读，离线GPU进程退出以释放资源；
不会停止推理服务或向机械臂发指令。先比较固定留出观测的动作漂移、净运动幅度与分来源验证损失，
再决定是否做现场对照；这些离线指标本身不能证明抓取成功率提高。

## 原策略保护与验收

修正轮从原SFT重新出发，不从退化RL1000继续。teacher只复制动作专家参数，共享未变的冻结VLM，
无需第二套完整模型。teacher使用原任务和相同观测、噪声、flow时间；student条件与部署保持一致。
优化有效物理动作维的FM loss，加全部latent维的reference velocity loss；两者均屏蔽无效时间步。
teacher没有梯度，不随student更新。

新训练会在每个保存步的`pretrained_model`旁写`training_state.pt`，原子保存AdamW状态、
PyTorch CPU/CUDA与NumPy随机状态、固定验证样本、历史指标及原teacher文件哈希。
它不改变部署模型的格式；只有模型权重的旧导出不能当作精确恢复的训练检查点。
当前CLI未提供自动恢复入口，恢复训练时必须先从原SFT重建teacher，再恢复student与优化器状态。

先保存固定验证基线，分别记录动作拟合与reference漂移，不再只看一个flow loss。
保存的模型是候选，离线损失不代表成功率提升。最终按相同摆放分布对比原模型与候选，
记录自主成功率、耗时与反复纠正情况。部署使用正条件分支scale=1，继续关闭RTC。

```bash
UV_CACHE_DIR=/tmp/nero-uv-cache uv run --no-sync pytest examples/pi05_recap -q
PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/nero-uv-cache \
  uv run --no-sync pytest examples/inference_platform/tests -q
```

离线阶段不会连接或移动机械臂。真机动作由现场操作者在推理页面启动。
