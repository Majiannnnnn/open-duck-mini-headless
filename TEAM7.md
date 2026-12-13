# Team7 原地踏步和低速前进

小规模试训在本机 WSL 运行。更大步数的训练留给服务器。下列三个 PPO 配置都从零均值修正开始，互不续训。模型仅在仿真中测试。

| 训练配置 | 任务 | 采样总数 | 每次存档间隔 |
|---|---|---:|---:|
| [ppo_step.json](configs/ppo_step.json) | 原始踏步试训 | 12,779,520 | 3,194,880 |
| [ppo_step_balance.json](configs/ppo_step_balance.json) | 以同一个原地参考动作检查稳定性 | 3,194,880 | 1,597,440 |
| [ppo_step_forward.json](configs/ppo_step_forward.json) | 固定 0.02 m/s 直行 | 1,474,560 | 737,280 |

## 在 WSL 或 Linux 单卡服务器复现

从工程根目录执行。已有可用环境时直接激活。以下安装命令针对 Python 3.12 和 CUDA 12。使用调度器时，先申请一张 GPU 并进入分配到的节点。脚本只在当前机器运行。

```bash
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python -r requirements.txt 'jax[cuda12]==0.9.2'
uv pip check --python .venv-gpu/bin/python
source .venv-gpu/bin/activate
JAX_PLATFORMS=cpu python -m miniduck.cli validate
JAX_PLATFORMS=cpu python -m miniduck.env.step_checks
JAX_PLATFORMS=cpu python -m miniduck.cli validate-alignment
```

GitHub 版本的辅助脚本在 `experiments/team7`，Windows 实验目录的脚本在 `runs`。以下命令先核对采样计划，不会创建训练目录。

```bash
tools=experiments/team7
if [[ ! -d $tools ]]; then tools=runs; fi
bash "$tools/run_trial.sh" configs/ppo_step_balance.json runs/balance-01 --plan
bash "$tools/run_trial.sh" configs/ppo_step_forward.json runs/forward-01 --plan
```

去掉 `--plan` 启动对应试训。以下是前进命令。使用新的输出目录，避免覆盖先前数据。脚本会检查 GPU 后端、保存计划、训练并导出，在 CPU 上执行 6 秒和 12 秒两组标准评估。

```bash
bash "$tools/run_trial.sh" configs/ppo_step_forward.json runs/forward-01
```

训练目录是 `runs/forward-01/train`，独立评估在 `runs/forward-01/review`。训练状态 `budget_complete_unvalidated` 只表示采样结束，须另查 `review/6s/comparison.csv` 和 `review/12s/comparison.csv`。同一台机器上训练期间使用 `JAX_PLATFORMS=cuda,cpu`，为 Brax 指标回调保留 CPU。

若要扩大预算，在服务器上另存选定的 PPO 配置。保持原采样设置时，每批 1,024 × 2 × 60 = 122,880 步。`num_timesteps` 应为 122,880 和保存区间数 `num_evals - 1` 两者乘积的整数倍。用新文件执行 `--plan` 核对总数和存档间隔。旧的 `ppo.json` 对应另一套六方向任务。

## 控制和评价

两种模式均保留 1 秒静站、50 Hz 控制、60 帧步态周期、左右相差半周期、实际关节限位与 Team7 舵机响应。网络输出十个关节的修正量，需配合同版本运行时和导出的 ONNX、JSON、NPZ。策略输入不含仿真世界坐标。

- 原地的 `[1, 0, 0]` 是二值开关。稳定性试训将最大修正从 0.015 rad 收到 0.005 rad，离地高度达到 4 mm 后不再增加高度分。偏航、机身漂移和双脚中点漂移达到各自限值的 80% 时开始增加额外惩罚。三个分量到达各自限值时分别饱和，原有连续惩罚仍然生效。训练同时改变了多项权重，不能把差异归因于某一个改动。
- 低速前进用独立协议 `team7_slow_forward_v1`，只接受静止或 `[0.02, 0, 0]`。从起步时的朝向计算匀速移动目标，奖励、价值网络和独立回放都减去同一段目标位移。实际前进距离按双脚中点位移在初始朝向上的投影计算。机身位置另记在 `root_forward_cm`。
- 每组 40 个起点。6 秒和 12 秒组的摩擦系数与初始姿态不同。起步前 0.2 秒不计离地事件。连续 3 帧脚底离地超过 1 mm、无接触且对侧承重达到体重的 35% 计一次。6 秒每脚至少 3 次、交替 5 次，12 秒每脚至少 7 次、交替 12 次。两侧峰值离地均至少 3 mm，最后一秒仍有新事件，须完成全程且不跌倒。
- 综合通过还要求峰值偏航不超过 15°、机身和双脚中点相对目标的最大平面误差分别不超过 8 cm 与 5 cm、每侧膝目标触限占比不超过 10%。前进还要求最终前进距离在目标的 ±25% 内，后半程前进距离至少达到该半程目标的 50%。以上为仿真筛查标准。

### 单独验证与录像

新版原地参考动作单独保存在 [step_steady.json](configs/step_steady.json)。稳定性 PPO 仍使用 [step_balance.json](configs/step_balance.json) 中的原始参考动作。前进 PPO 使用 [step_forward.json](configs/step_forward.json)，对照组使用同一参考轨迹并将修正置零。

```bash
export JAX_PLATFORMS=cpu
python -m miniduck.inference.step_study --reference --baseline team7_steady_v1 --extended --output runs/ref-steady
python -m miniduck.inference.step_study --reference --baseline team7_slow_forward_v1 --extended --output runs/ref-forward
python "$tools/contact_check.py" runs/contact-ref --baseline team7_slow_forward_v1
python "$tools/contact_check.py" runs/contact-actor --baseline team7_slow_forward_v1 \
  --policy-stem runs/forward-01/review/export/000001474560/actor
```

`contact_check.py` 使用额外 24 个起点，摩擦系数为 0.56、0.78、1.04，初始横滚 ±1°、俯仰 ±2°，起步相位 0 或 30。按 50 Hz 计算足底材料在地面接触点的速度，用法向力加权。记录切向速度大小和沿初始朝向的有符号分量。前者包括往复滑动，后者可能相互抵消。两项是诊断数据，不改变综合通过判定。

带图表的固定机位录像可选。依赖 Pillow、中文字体、FFmpeg 及 MuJoCo 离屏渲染。将下例字体替换成当前机器的中文字体文件。脚本会验证模型指纹、逐帧数据和视频解码。

```bash
MUJOCO_GL=egl python "$tools/trace_video.py" runs/forward-01/review/12s/000001474560 runs/actor.mp4 \
  --policy-stem runs/forward-01/review/export/000001474560/actor --font /path/to/chinese-font.ttc
```

### 离线参考动作来源

已提供选定的 15 个关节轨迹系数，训练不依赖重新搜索。复核搜索时需要 Linux、GCC 和 OpenMP。运行以下命令会在新目录中按代保存候选。

```bash
python "$tools/forward_search.py" runs/slow-01
python "$tools/forward_search.py" runs/slow-02 --refine --seed-candidate runs/slow-01/candidate-07.json
python "$tools/forward_search.py" runs/steady-01 --refine
```

前进采用第二次搜索的 `candidate-08.json`，原地采用 `steady-01/candidate-31.json`。搜索只用仿真粗筛，最终看实际控制链下的独立回放。
