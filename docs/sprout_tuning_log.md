# SuperMimic-GenCoord-Sprout 工程调优与调试日志

本文档完整记录将 **SuperMimic**（可微世界模型全身运动跟踪框架）适配至 **Fauna Robotics Sprout**（27 DoF、17 跟踪刚体、`SPROUT_ACTION_SCALE = 0.25` 严格对齐真机部署）的全过程调试记录、关键问题定位、损失与闭环精度演进，以及可复现命令。

> **当前最优权重**：`logs/SuperMimic-GenCoord-Sprout/2026-12-07_16-53-44`（Stage 5b，`action_rate_l2=-0.025` + `soft_joint_pos_limit_factor=0.95` + Sim/WM 奖励一致性修复 + `lr=1e-5` 退火）
> **零 DR 确定性 63 段闭环成绩**：**63 / 63（100%）满 10.00 s 零摔倒** ｜ **In-Domain 7 类均值 `3.11 cm / 5.35°`**（`walk1` `2.06 cm` 反超单动作专精）｜ **严格未见 OOD 5 条均值 `3.37 cm / 5.95°`** ｜ **全 63 段中位数 `2.89 cm`** ｜ 动作平滑度仅 `1.76°/步`。

![Stage 1 到 Stage 5b 完整优化演进与 12 条确定性对照结果](figures/lafan28_ar0025_breakthrough.png)

---

## 1. 全阶段损失与闭环精度总览（Stage 0 → Stage 5b）

> 注：Stage 3 起启用零 DR 确定性名义物理评测脚本（关闭启动随机 `base_com / encoder_bias / foot_friction` 抽样方差），消除 `±0.15 cm` 随机波动，实现严格 A/B 对照。

| 阶段 | 权重目录 | 核心改动 | 训练 `WM Loss/state` | 训练 `Mean rew` / `ep_len` | 满 10s | ID 7 类均值（38 段） | OOD 5 条均值（25 段） | 全 12 条综合 / 63 段中位数 | 动作步幅 `\|Δq_t\|` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0** | `2026-12-07_00-29-01` | 单动作 `walk1_s1` + 17 刚体夹爪修复 | `0.0021` | `43.2 / 500` | — | `2.24 cm`（仅 `walk1`） | `9.99 cm / 16.30°` (13/25) | — | — |
| **Stage 1** | `2026-12-07_01-00-24` | 扩至 29 条平地 LAFAN1，从零 10k 步 (`lr=2e-4`) | `0.0107` | `31.79 / 438.3` | 63/63 | `4.24 cm / 8.72°` | `4.14 cm / 7.51°` | `4.20 cm` / `3.83 cm` | — |
| **Stage 2** | `2026-12-07_10-32-46` | 续训 +15k 步（仍 `ReturnSampler + lr=2e-4`） | `0.0083` | `33.4 / 473.7` | 62/63 | `4.02 cm / 7.07°` | `3.99 cm / 6.31°` | `4.01 cm` / `3.53 cm` | — |
| **Stage 3** | `2026-12-07_11-42-00` | 剔除倒立翻腾异常帧（28 条）+ `uniform` + **`lr=5e-5`** (+6k) | **`0.0025`** | `41.44 / 500.0` | **63/63** | `3.47 cm / 6.75°` | `3.61 cm / 6.17°` | `3.53 cm` / `3.23 cm` | — |
| **Stage 4a** | `2026-12-07_13-04-56` | 对照：同 `lr=5e-5` 再续训 +12k 步（验证恒定 LR 平台） | `0.0022` | `41.67 / 500.0` | **63/63** | `3.54 cm / 6.70°` | `3.70 cm / 6.58°` | `3.61 cm` / `3.29 cm` | — |
| **Stage 4b** | `2026-12-07_15-29-03` | 从 S3 做 **`lr=1e-5`** 短退火 +5k 步 | `0.0023–0.0027` | `42.29 / 500.0` | **63/63** | `3.45 cm / 6.40°` | `3.61 cm / 6.20°` | `3.52 cm` / `3.13 cm` | `1.52°/step` |
| **Stage 5a** | `2026-12-07_16-32-19` | **`action_rate_l2=-0.025` + `soft_limit=0.95` + Sim/WM 一致性** (`lr=5e-5`, +4k) | `0.0025–0.0026` | `42.97 / 500.0` | **63/63** | `3.16 cm / 5.39°` | `3.41 cm / 5.94°` | `3.27 cm` / `2.96 cm` | `1.78°/step` |
| **Stage 5b ★** | **`2026-12-07_16-53-44`** | **从 S5a 做 `lr=1e-5` 退火收口 (+3k)** | **`0.0025`** | **`43.87 / 500.0`** | **63/63** | **`3.11 cm / 5.35°`** | **`3.37 cm / 5.95°`** | **`3.22 cm` / `2.89 cm`** | **`1.76°/step`** |

---

## 2. 逐项调试与优化记录（根因 → 改动 → 实测收益）

### 优化 1：Sprout 硬件真机参数严格对齐与 17 刚体夹爪修复
- **现象**：初期 15 刚体配置下，右侧夹爪在行走闭环中无故张大到 **`67.5°`**，而左侧保持闭合。
- **根因定位**：SuperMimic 奖励只约束 `SPROUT_TRACKED_BODIES` 的刚体位姿，不直接惩罚原始 `joint_pos`；此前 `left/right_gripper_upper_link` 未列入跟踪刚体，且左右夹爪关节限位镜像对称（左 `[-0.192, 1.361]`、右 `[-1.361, 0.192]`），微小负偏置导致左侧闭合、右侧全张开。
- **代码改动**：
  - `src/supermimic/assets/sprout/sprout_constants.py`：将 `SPROUT_TRACKED_BODIES` 从 15 刚体扩为 17 刚体（`torso_link` 固定索引 0，加入双侧 `gripper_upper_link`）；严格保留官方 5-SKU 电机参数（`stiffness=32.5, damping=1.0`）、17 块 AABB 盒体碰撞、`HOME_KEYFRAME (z=0.643)` 与 **`SPROUT_ACTION_SCALE = {".*": 0.25}`**。
- **效果**：右夹爪误差从 `67.5°` 降至 `2.4°`（单动作）与 `6°–8.5°`（28 动作通用策略双侧对称闭合）。

### 优化 2：并行 GMR 重定向、零泄漏划分与异常高空翻腾帧清洗
- **现象**：Stage 1 → Stage 2 续训 +15k 步后，`Loss/state` 在 `0.0083` 平台横盘，且常规动作 `aiming2` 从 `3.00 cm` 轻微回调至 `3.74 cm`。
- **根因定位**：
  1. 排查 `ReturnSampler` 分布发现，`fightAndSports1_subject4` 包含物理不可达的倒立高空翻腾帧（`z = 0.98 m, up_z = -0.16`，高出 Sprout 站高 `34 cm`），`ReturnSampler(steepness=25)` 把高达 **29.3%** 的全部环境复位锁死在这一帧上，挤压了其余 28 条动作的梯度更新；
  2. SuperMimic 默认 Muon/Adam 全程恒定 `lr=2e-4` 无学习率衰减，权重在 `~4.0 cm` 谷底振荡。
- **代码与数据改动**：
  - `src/supermimic/scripts/retarget_lafan1_sprout.py`：支持 `--cfg.workers` 多进程并行重定向全部 47 条平地 LAFAN1 BVH；剔除 13 条趴地/爬行动作（`z < 0.35 m`）与 1 条倒立翻腾异常动作，构建严格零泄漏的 **28 条训练集（`motions/lafan1_sprout_train/`）+ 5 条未见测试集（`motions/lafan1_sprout_eval/`）**。
  - `src/supermimic/runners/supermimic_runner.py`：新增 `--runner.resume-dir`（`load_local_world_model` / `load_local_policy`）支持本地断点续训与分段学习率退火。
- **效果（Stage 3）**：切换 `uniform + lr=5e-5` 后，**`Loss/state` 暴降 3.3×（`0.0083 → 0.0025`）**，`ep_len` 达 `500.0/500.0`，ID 误差降至 `3.47 cm`，OOD 降至 `3.61 cm`。

### 优化 3：恒定 LR 平台验证与 `lr=1e-5` 短退火 + 零 DR 确定性评测
- **对照实验**：从 Stage 3（`15.5k`）分两条支路验证：
  - **Stage 4a（恒定 `lr=5e-5` 再训 +12k 步 → `21.5k`）**：带 DR 训练奖励升至 `41.67`、`WM Loss` 降至 `0.0022`，但无噪声名义基准上 ID `3.47 → 3.54 cm`、OOD `3.61 → 3.70 cm`，验证了恒定 `lr=5e-5` 同样会卡在 `~3.5 cm` 平台并出现轻微过拟合。
  - **Stage 4b（降 5× 至 `lr=1e-5` 短退火 +5k 步 → `18k`）**：名义基准全面超越 S3 与 S4a——ID **`3.45 cm / 6.40°`**、OOD **`3.57–3.61 cm / 6.16–6.20°`**、全 63 段中位数 **`3.13–3.15 cm`**、P90 降至 **`4.99–5.01 cm`**。
- **评测修复**：发现带默认启动 DR（`base_com / encoder_bias / foot_friction`）单次评测有 `±0.15 cm` 抽样噪声；编写零 DR 确定性名义物理基准脚本 `eval_nominal_63segs.py`，锁定严格可重复 A/B 对照。

### 优化 4（最大单步突破）：`action_rate_l2` 物理尺度对齐 + 软限位放宽 + Sim/WM 奖励一致性修复
- **根因定位（逐关节误差拆解）**：
  1. **隐性惩罚放大 4.8×**：SuperMimic 默认 `action_rate_l2 = -0.1` 是针对 Unitree G1（`action_scale ≈ 0.55`）调的；Sprout 真机对齐采用 `SPROUT_ACTION_SCALE = 0.25`（小 `2.2×`），产生相同关节角速度时网络输出步幅 $\Delta a$ 需大 `2.2×`，导致平方项 $\|\Delta a\|^2$ **被等效放大了 $(0.55/0.25)^2 \approx 4.84\times$**，强行扼制了高速奔跑、格斗与舞蹈的关节响应速度。
  2. **World Model 奖励硬编码 Bug**：排查发现 `src/supermimic/utils/tracking_reward.py` 第 86 行把 `0.1 * action_rate` 与 `2.0 * joint_limit` 写死在可微世界模型奖励中，未读取 `env.cfg.rewards`！若仅改 `env_cfgs.py`，BPTT 策略优化完全感受不到权重变化。
  3. **肩部软限位冲突**：`dance2_subject1 sf=6500` 中参考肩关节俯仰角贴近 `+150°` 机械极限，原 `soft_joint_pos_limit_factor = 0.90` 从 `135°` 起施加 `-2.0` 重罚，导致策略被迫停在 `73°`（单关节误差高达 `113.5°`）。
- **代码改动**（`ruff` 零告警、`pytest` **209/209** 通过）：
  - `src/supermimic/utils/tracking_reward.py`：`tracking_reward()` 新增可选参数 `action_rate_weight: float = 0.1`、`joint_limit_weight: float = 2.0`（完全向后兼容 G1）。
  - `src/supermimic/representations.py`：`StateRepresentation.bind()` 自动从 `env.cfg.rewards` 读取 `action_rate_l2` 与 `joint_limit` 权重并透传至 `tracking_reward()`，保证仿真与世界模型严格 1:1 一致。
  - `src/supermimic/tasks/env_cfgs.py`：`sprout_gencoord_env_cfg()` 设置 `cfg.rewards["action_rate_l2"].weight = -0.025`（精确对齐 G1 物理平滑度）。
  - `src/supermimic/assets/sprout/sprout_constants.py`：`soft_joint_pos_limit_factor` 从 `0.90 → 0.95`（仍保留 `5%` 机械安全余量）。
  - `tests/test_sprout_task.py`：新增 `test_sprout_reward_weights_and_wm_parity()` 单元测试校验 Sim/WM 奖励一致性。
- **训练与实测效果（Stage 5a + 5b）**：
  - 训练带 DR `Mean reward` 从 `42.29 → 42.97 →` **`43.87`**；`error_joint_pos` 从 `0.7643` 最低杀至 **`0.5485`（-28%）**；`motion_body_ori` `0.8057 → 0.8574`；`motion_body_lin_vel` `0.8347 → 0.8744`；`error_anchor_pos` `0.4625 → 0.3875`。
  - **12 / 12 条测试动作全线刷新纪录**（详见第 3 节）：
    - **ID 7 类均值**：`3.45 cm / 6.40° →` **`3.11 cm / 5.35°`**（**-9.9% / -16.4%**）
    - **OOD 5 条均值**：`3.61 cm / 6.20° →` **`3.37 cm / 5.95°`**（**-6.6% / -4.0%**）
    - **全 12 条综合均值**：`3.52 cm / 6.32° →` **`3.22 cm / 5.60°`**（**-8.5% / -11.4%**）
    - **全 63 段中位数**：`3.13 cm →` **`2.89 cm`**（首次跌破 3 cm）
    - **最难长尾 `dance2 sf=6500`**：`9.12 cm / 33.8° →` **`7.11 cm / 9.6°`**（暴降 **`-2.01 cm` / `-24.2°`**！）
    - **真机安全平滑度校验**：平均每步目标角变化 `|Δq_target|` 仅从 `1.52° → 1.76°/20ms`（`walk1` 仅 `0.95°/步`），零高频抖动。

---

## 3. Stage 5b vs Stage 4b 零 DR 确定性逐条明细（12 条 / 63 段）

| 分组 | 动作片段 | Stage 4b (`ar=-0.1, lim=0.90`) | Stage 5a (`ar=-0.025, 5e-5`) | **Stage 5b (`+1e-5` 退火)** | 误差变化 `Δbody / Δjpos` | 动作步幅 `\|Δq_t\|` | 终版双夹爪 | 路程比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID** | `walk1_subject1` (8 段) | `2.29 cm / 4.5°` | `2.16 cm / 4.3°` | **`2.06 cm / 4.1°`** | **`-0.23 cm / -0.3°`** | `0.83 → 0.95°` | `8.5° / 8.4°` | `104.5%` |
| **ID** | `aiming2_subject2` (5 段) | `2.51 cm / 5.2°` | `2.31 cm / 4.8°` | **`2.32 cm / 4.9°`** | **`-0.19 cm / -0.2°`** | `0.95 → 1.09°` | `8.5° / 8.3°` | `98.8%` |
| **ID** | `jumps1_subject1` (5 段) | `2.85 cm / 4.7°` | `2.74 cm / 4.7°` | **`2.69 cm / 4.6°`** | **`-0.16 cm / -0.1°`** | `1.56 → 1.83°` | `8.5° / 8.3°` | `103.2%` |
| **ID** | `pushAndStumble1_subject5` (5 段) | `3.42 cm / 6.3°` | `3.03 cm / 5.5°` | **`2.89 cm / 5.4°`** | **`-0.53 cm / -0.9°`** | `1.37 → 1.57°` | `8.5° / 8.3°` | `97.4%` |
| **ID** | `sprint1_subject2` (5 段) | `3.43 cm / 5.6°` | `3.25 cm / 5.3°` | **`3.27 cm / 5.3°`** | **`-0.16 cm / -0.3°`** | `1.87 → 2.18°` | `8.5° / 8.4°` | `95.8%` |
| **ID** | `fight1_subject2` (5 段) | `3.91 cm / 6.3°` | `3.71 cm / 6.1°` | **`3.63 cm / 6.1°`** | **`-0.28 cm / -0.2°`** | `1.85 → 2.13°` | `8.5° / 8.4°` | `93.0%` |
| **ID** | `dance2_subject1` (5 段) | `5.76 cm / 12.3°` | `4.94 cm / 7.0°` | **`4.93 cm / 7.0°`** | **`-0.83 cm / -5.3°`** | `2.10 → 2.44°` | `8.5° / 8.2°` | `95.0%` |
| **OOD** | `walk1_subject5` (5 段) | `2.74 cm / 4.5°` | `2.79 cm / 4.7°` | **`2.66 cm / 4.5°`** | **`-0.08 cm / 0.0°`** | `1.35 → 1.55°` | `8.5° / 8.4°` | `93.6%` |
| **OOD** | `walk2_subject1` (5 段) | `3.05 cm / 5.4°` | `2.88 cm / 5.4°` | **`2.85 cm / 5.3°`** | **`-0.20 cm / -0.1°`** | `1.18 → 1.34°` | `8.5° / 8.3°` | `100.0%` |
| **OOD** | `aiming1_subject1` (5 段) | `3.45 cm / 6.7°` | `3.00 cm / 6.0°` | **`3.01 cm / 6.3°`** | **`-0.44 cm / -0.3°`** | `0.99 → 1.08°` | `8.4° / 8.2°` | `104.8%` |
| **OOD** | `run1_subject5` (5 段) | `3.92 cm / 5.8°` | `3.76 cm / 5.8°` | **`3.79 cm / 5.9°`** | **`-0.13 cm / +0.0°`** | `2.18 → 2.52°` | `8.5° / 8.4°` | `93.3%` |
| **OOD** | `dance1_subject1` (5 段) | `4.91 cm / 8.6°` | `4.61 cm / 7.9°` | **`4.52 cm / 7.8°`** | **`-0.39 cm / -0.9°`** | `2.05 → 2.46°` | `8.4° / 8.3°` | `98.5%` |
| **总计** | **ID 7 类 / OOD 5 条 / 全 12 条** | `3.45` / `3.61` / `3.52 cm` | `3.16` / `3.41` / `3.27 cm` | **`3.11` / `3.37` / `3.22 cm`** | **`12 / 12 全线改善`** | **`1.52 → 1.76°`** | **`8.5° / 8.3°`** | **`98.1%`** |

---

## 4. 关键复现命令

```bash
# Stage 5a: 在新奖励与软限位配置下适配微调 (+4k 步, lr=5e-5)
WANDB_MODE=offline .venv/bin/python src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-Sprout \
  --motion-file "motions/lafan1_sprout_train/*.npz" \
  --num-envs 1024 \
  --runner.resume-dir logs/SuperMimic-GenCoord-Sprout/2026-12-07_15-29-03 \
  --runner.actor-obs proprio --runner.history-length 4 \
  --runner.sampling-mode uniform \
  --runner.wm.lr 5e-5 --runner.wm.batch-size 1024 --runner.wm.num-batches 8 \
  --runner.policy.lr 5e-5 --runner.policy.batch-size 2048 --runner.replay-ratio 32 \
  --runner.max-iterations 4001

# Stage 5b: 低学习率退火收口 (+3k 步, lr=1e-5)
WANDB_MODE=offline .venv/bin/python src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-Sprout \
  --motion-file "motions/lafan1_sprout_train/*.npz" \
  --num-envs 1024 \
  --runner.resume-dir logs/SuperMimic-GenCoord-Sprout/2026-12-07_16-32-19 \
  --runner.actor-obs proprio --runner.history-length 4 \
  --runner.sampling-mode uniform \
  --runner.wm.lr 1e-5 --runner.wm.batch-size 1024 --runner.wm.num-batches 8 \
  --runner.policy.lr 1e-5 --runner.policy.batch-size 2048 --runner.replay-ratio 32 \
  --runner.max-iterations 3001
```

---

## 5. Optional SLAM（Inner-Map 相对轨迹）MLP Append 实验（分支 `feat/sprout-slam-append`）

### 5.1 动机与核心发现
- **问题**：原版 SuperMimic（上游 `origin/main` `5fb9229`）出于无 SLAM 纯 IMU 真机部署考虑，虽然已在 `assemble_anchor_window()` 中通过 `subtract_frame_transforms(root_pose, ref_pose)` 计算出未来 10 帧的本体系相对位置 `motion_anchor_pos_b`（30 维，供 Critic / World Model 使用），但在 `extract_actor_goal()` 与 `exporter.py` 中将其显式剔除，且 Actor `history` 仅包含 `[projected_gravity(3), base_ang_vel(3), joint_pos(27), joint_vel(27), actions(27)]`（87 维）。因此 Actor 在全局 XY 平面处于开环状态，Stage 5b 即使全身姿态跟踪已达 `3.11 cm`，训练期全局根部位置漂移均值 `error_anchor_pos` 仍达 **`38.75 cm`**。
- **坐标不变性**：由于 `rel_pos_b` $= R(q_{\text{robot}})^T (p_{\text{ref}} - p_{\text{robot}})$ 与 `rel_ori_b` $= \text{rot6d}(q_{\text{robot}}^{-1} \otimes q_{\text{ref}})$ 同属机器人本体系相对量，世界坐标系原点与地图大小在变换中完全消去，无论机器人在 inner-map 中走到何处都不会发生位置 OOD。

### 5.2 模型与输入设计（MLP Tail-Append + Zero-Init 热启动）
从干净的 Stage 5b（`sprout-locomotion-stage5b` `03efb56`）切出独立分支 `feat/sprout-slam-append`，新增任务 `SuperMimic-GenCoord-Sprout-SLAM`（表征 `slam_gencoord`）：

1. **World Model 与 Critic 100% 保持原样**：`Dynamics`（`rep_state=64` 已含 `z(1)` 与 `v_b(3)`，且积分全局 `root_pos` 误差近零）与 `Critic`（`725` 维已含完整 `wm_goal` 的 30 维 `rel_pos_b`）无需改动维度，直接无损加载 Stage 5b `world_model.pt` 与 `critic.pt`。
2. **Actor 输入尾部追加（严格保持本体状态与目标语义对称）**：
   - **`history`（`87 → 92` 维/帧 × 4 帧）**：尾部追加 5 维本体运动学 SLAM 特征 `[slam_lin_vel_b(3), slam_root_height(1), slam_valid(1)]`（噪声半宽 `±0.05 m/s`、`±0.02 m`、`0.0`）。
   - **`goal_motion`（`600 → 631` 维）**：在 `[command(540), rel_ori_b(60)]` 尾部追加 `[rel_pos_b(30), slam_valid(1)]`（真实感 SLAM 位置抖动：每帧采样单一世界系 `±2 cm` 偏移 `dp_w` 统一平移全部 10 个未来路点）。
   - **双向 `slam_valid` 门控**：同时提供给 Encoder 与 Decoder，避免 Encoder 将 `slam_valid=0` 时的全零 `rel_pos_b` 误解为“已在目标原地”；当 `slam_valid=0` 时，先加噪再强制清零所有 SLAM 通道（`history[..., 87:92] = 0`、`goal_motion[..., 600:631] = 0`）。
3. **函数等价 Zero-Init 热启动（`expand_actor_state_dict_zero_init`）**：
   - `obs_normalizer`（`87 → 92`）与 `goal_normalizers.motion`（`600 → 631`）原有统计量原样拷贝，新增通道初始化为 `mean=0, var=1, std=1`（既匹配物理量 `O(1)` 尺度，又保证 `slam_valid=0` 时归一化后仍严格为 `0`）。
   - `encoders.motion.0.weight`（`600 → 631`）与 `decoder.0.weight`（`32+4×87=380 → 32+4×92=400`，按帧精确拷贝）新增列严格初始化为 `0.0`，第 0 步输出与 Stage 5b 误差 `< 1e-5`。
4. **模态 Dropout 与 BPTT 漂移恢复训练**：
   - `on_prob = 0.5`：50% SLAM ON / 50% SLAM OFF，防止遗忘无 SLAM 纯本体模式。
   - `sim_toggle_prob = 0.002`（真仿真每 10s 平均约 1 次中途通断）/ `bptt_toggle_prob = 0.005`（32 步 BPTT 中约 15% 发生中途切换），训练平滑切换。
   - `bptt_xy_perturb = 0.25 m`（`bptt_xy_perturb_prob = 0.5`）：在 50% 的 SLAM-ON BPTT 起点对平移不变的 `aux_state[:, :2]` 注入 `±25 cm` XY 偏移，直接通过可微世界模型与原版 `motion_global_root_pos (w=0.5, std=0.30m)` 奖励端到端学习闭环纠偏步态。

### 5.3 训练命令与实验结果
- 旧 27-DoF 实验分支（`sprout-locomotion-stage5b` / `feat/sprout-slam-append` / `feat/sprout-carry-contact` / `feat/sprout-obj-controlnet`）已归档保留；`main` 现已升级至 **v2.0 31-DoF 三指机械手 + 闭环 Optional SLAM Diff + 高难躺地爬起/跳跃基座模型**（详见第 6 节）。

---

## 6. Main v2.0：31-DoF 真实三指手 + Closed-Loop SLAM Diff + 高难爬起/跳跃基座模型

> **当前 `main` 最优黄金权重**：`logs/SuperMimic-GenCoord-Sprout-SLAM/2026-12-09_12-32-36`（Stage 4 终版退火，累计 `41,004` iters，总耗时 ~79 分钟）
> **零 DR 确定性 18 类动作（148 段 × 10s）闭环成绩**：
> - **ID 全 10 类（含 4 类摔倒/趴地爬起 + 2 类跳跃跨栏）**：**`41 / 41 (100.0%)` 满 10s** ｜ 全身 **`4.12 cm / 8.4°`** ｜ 三指 **`8.1°`**（`walk1` `5.1°`、`ground1` `4.7°`）｜ **SLAM ON 终态漂移 `9.2 cm`**（vs OFF `41.0 cm`，**-77.6%**）｜ 平滑度 `1.80°/步`
> - **严格未见 OOD 8 类**：`walk1_s5` **5/5 (`2.81 cm`, XY `9.6 cm`)**、`run1_s5` **4/4 (`3.75 cm`, XY `23.2 cm` vs `111.5 cm`)**、`jumps1_s2` **4/4 (`4.21 cm`, 指 `6.5°`, XY `12.7 cm` vs `108.1 cm`)**、`fallAndGetUp3` & `ground2_s3` 各 **3/4**；30 cm 初始偏移恢复 **4/4**（`2.70 cm`, 终态 `7.8 cm`）；4 秒 SLAM 断线恢复 **4/4**（`2.78 cm`, 终态 `8.2 cm`）。

![v2.0 31-DoF 三指 + 闭环 SLAM + 高难爬起/跳跃综合评测](figures/sprout_v2_3finger_slam_eval.png)

### 6.1 核心架构与物理升级（全部合入 `main`）
1. **31-DoF 真实可动三指机械手（`sprout_constants.py`）**：
   - 将双腕原 1-DoF 蛤壳夹爪替换为每手 **1 拇指 + 2 对指**（`{left,right}_{thumb,index,middle}_joint`，31 DoF，`SPROUT_ACTION_SCALE = {".*": 0.25}` 严格不变）。
   - 统一正向约定：`q = 0` 张开 `10.8 cm`，`q = 0.30` 默认放松 `7.4 cm`，`q = 0.85` 三指精密对捏 `1.95 cm` 零穿模；6 个手指刚体原点置于指尖（非零 `jnt_pos` 锚点），全部纳入 `SPROUT_TRACKED_BODIES`（21 刚体），`ForwardKinematics` 四通道与 `mujoco.mj_forward` 误差 `< 2.4e-7`。
   - 新增微舵机 PD 驱动 `SPROUT_ACTUATOR_FINGER`（`kp=12.0, kd=0.4, effort=2.5 Nm, armature=0.005`，临界阻尼 $\zeta \approx 0.81$）。
2. **全身 `condim=3` 地面摩擦与多接触求解器升级**：
   - 修复此前非脚部肢体地面碰撞 `condim=1`（零摩擦冰面）的隐患：全部 29 个碰撞体统一升级为 `condim=3, friction=0.75`（脚底 `priority=1, friction=0.6` + `foot_friction` DR），`env_cfgs.py` 提升 `nconmax=128 / njmax=450 / ls_iterations=35`、`anchor_pos=0.25`，支撑手/肘/膝/躯干撑地发力爬起且零求解器溢出告警。
3. **Closed-Loop Optional SLAM Diff 与分阶段图编译**：
   - `SuperMimic-GenCoord-Sprout-SLAM`（31-DoF 下 `obs_dim=104`, `wm_goal=710`, `actor_goal=711`）原生支持可选 `[rel_pos_b(30), slam_valid(1)]` 与 `on_prob=0.5` + `±25 cm` BPTT 纠偏；
   - `WorldModelEnv.compile_step_stages()` 拆分动力学/奖励/指令/观测四阶段编译，避免 21 刚体深度 FK + 32 步 BPTT 的 Inductor 单体编译卡死，RTX 3090 实测达 **`7,600 steps/s`**。
4. **44 条清洗后高难数据集 + 全身贴地 + 撑地安全三指合成（`gmr_retargeter.py` / `finger_motions.py`）**：
   - 全身 29 个解析碰撞体精确贴地对齐（兼顾躺地零穿地与跳跃腾空弧线），筛除高台箱子 `obstacles1/2/4/5/6` 与高空倒立异常帧 `fightAndSports1_subject4`，构建 **44 条训练轨迹（`motions/lafan1_sprout_3f_train`，470,395 帧 / 157 min）+ 12 条严格未见 OOD（`motions/lafan1_sprout_3f_ood`）**，包含 10 条摔倒爬起/趴地爬行 + 9 条跳跃/跨栏/综合动作。
   - 自动注入 7 类平滑 `C^2` 三指动作（协同抓握、夹持-保持-释放、双指捏取、指点独立、三指波浪、单拇指运动、静态保持），并在手掌靠近地面（`z < 0.16 m`）时平滑张开手掌避免撑地折指。
5. **消除腕指平行轴零空间（`motion_joint_pos`, `w=0.75, std=0.30`）**：
   - Stage 2 抽测发现 `wrist_pitch` 与三指铰链同轴于 `±X`，导致手腕偏 `+25.9°` 而三指反向补偿 `±20°`（世界系刚体姿态几乎抵消）；在 Sim 与 WM 两端严格 1:1 加入轻量 `motion_joint_pos` 跟踪项后，`error_joint_pos` 直接腰斩（`2.88 → 1.15`），行走三指误差由 `19.1°` 暴降至 **`5.1°`**，趴地三指降至 **`4.7°`**。

### 6.2 分阶段训练曲线（Stage 1 → Stage 4，带全量 DR）

| 阶段 | 权重目录 | 配置 | 步数 / 耗时 | `Loss/state` | `Mean rew` / `ep_len` | `err_body_pos` | `err_jpos` | `SLAM ON / OFF` | `Term pos / ori` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | `2026-12-09_11-08-24` | 从零，`return`, `lr=2e-4`, `bs=1024` | `12k` / 29m | `0.0191` | `21.87 / 381.2` | `15.9 cm` | `3.12` | `76.8 / 90.3 cm` | `0.54 / 0.14` |
| **S2** | `2026-12-09_11-39-04` | 续训，`return`, `lr=1.5e-4`, `bs=1536` | `+15k` / 24m | `0.0117` | `32.00 / 458.0` | `9.52 cm` | `2.88` | `28.9 / 53.7 cm` | `0.23 / 0.03` |
| **S3** | `2026-12-09_12-11-06` | **`uniform` + `motion_joint_pos`**, `lr=5e-5` | `+8k` / 11m | `0.0060` | `44.97 / 500.0` | `6.17 cm` | `1.49` | `17.6 / 36.8 cm` | `0.06 / 0.02` |
| **S3b** | `2026-12-09_12-22-39` | `uniform`, `lr=3e-5` | `+8k` / 9.4m | `0.0052` | `47.87 / 500.0` | `4.86 cm` | `1.15` | `16.2 / 24.6 cm` | `0.02 / 0.02` |
| **S4 ★** | **`2026-12-09_12-32-36`** | **`uniform`, `lr=1e-5` 退火收口** | **`+6k` / 7.1m** | **`0.0052`** | **`47.09 / 500.0`** | **`4.38 cm`** | **`1.18`** | **`9.8 / 20.1 cm`** | **`0.00 / 0.00`** |

### 6.3 复现命令（Stage 4 终版退火命令示例）

```bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-Sprout-SLAM \
  --motion-file "motions/lafan1_sprout_3f_train/*.npz" \
  --num-envs 512 \
  --runner.resume-dir logs/SuperMimic-GenCoord-Sprout-SLAM/2026-12-09_12-22-39 \
  --runner.actor-obs proprio --runner.history-length 4 \
  --runner.sampling-mode uniform \
  --runner.wm.lr 1e-5 --runner.wm.batch-size 1536 --runner.wm.num-batches 8 \
  --runner.policy.lr 1e-5 --runner.policy.batch-size 1536 --runner.policy.horizon 32 \
  --runner.replay-ratio 32 --runner.max-iterations 6001
```
