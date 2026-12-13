# Orin NX profiling 与独立计算 Plant

日期：2026-12-13

范围：
- 在 Jetson Orin NX 上实测 APP-OP，结果用于建立仿真的计算 plant；
- 用另一组录像重新标定控制器的 Orin 标称参数；
- 再用第三组录像做验证。

约束：没有修改 DARO 优化算法、模型的函数形式和 EVIS 事件数；没有用 HIL；原 TX2 后端保留，默认仍为 TX2。

## 1. 硬件与软件

| 项目 | 值 |
|---|---|
| 板卡 | Jetson Orin NX Engineering Reference Developer Kit，16 GB |
| 软件 | JetPack 6.2.1（L4T R36.4.7），kernel 5.15.148-tegra，nvpmodel MAXN |
| CPU | 8 核，cpufreq policy 0–3 / 4–7，可用频率 115.2 MHz–1.984 GHz |
| 功率测量 | INA3221（`1-0040/hwmon2`）：VDD_IN（整板输入）、VDD_CPU_GPU_CV、VDD_SOC |
| 温度 | `cpu-thermal`、`tj-thermal`；冷却设备 `cpufreq-cpu0/4`；风扇保持原状态（3/3） |
| 原有频率配置 | governor userspace，两个 policy 的 min = max = setspeed = 1.984 GHz。每次运行后都已恢复并核对；原始配置保存在 Orin 上的 `~/daro_profiling/original_cpu_config.txt` |

没有启动电机，没有改动机器人服务、驱动或系统软件包；密码只通过 stdin 传给 sudo，没有写入任何文件。

## 2. 应用

- **APP-OP（真实代码）**：`catkin_ws_chen` 中 `chen_appl_{edge_image, denoising_filling, distance_surface, optical_flow}` 的原始源码。
  - 测量工具 `orin/app_op/app_op_replay.cpp`：只把 ROS 接口换成 shim，算法源码不改；`fetch_sources.sh` 拷贝源码并记录 SHA256。
  - 参数与原 launch 文件一致：累积窗口 25 ms，346×260，去噪 (1, 4)，距离面 exponential，光流金字塔 3 层，max_flow 15。
  - 流程：四个阶段各一个线程，阶段之间是 FIFO（容量 10000），按 edges → DF → DS → OF 串联。
- **APP-DT 缺失**：He 2021 的 Fast-Dynamic-Vision 代码在 PC、Orin 和备份中都找不到。
  - `chen_appl_tracker` 是需要 APS 帧的 EKLT 类跟踪器，不是 APP-DT，所以没有使用，也没有用占位应用代替。
  - 计算 plant 的 QoS **只按 APP-OP 判定**：q_DT 取 q_OP，并标记 `app_dt_missing`；也可选用旧 TX2 拟合（`app_dt: tx2_fit`）。
  - 因为没有 APP-DT，也就没有 APP-DT 与 APP-OP 并发运行的数据。
- **两种映射**：
  - 原部署：OF 跑在 GPU 上（flowfilter，`useGPU = (mapping == 2)`），其余三个阶段在 CPU；
  - CPU 映射：四个阶段全部在 CPU 上，OF 使用 Farneback。
  - 两种映射都测了，结果见第 5 节。

## 3. 负载与测量方法

- **事件输入**：co-sim 录制的 EVIS 事件，直接按批次回放，事件数 N 不做任何改动。
  - 录像为 66 s 的速度阶梯（0–5 m/s，每档 12 s），EVIS 阈值 C = 0.2，low / medium / high 三个场景，各录 3 个 seed。
  - 每个录像取 6 段，每段 60 批，对应 0、1、2、3、4、5 m/s 各一段。
- **数据集划分**（按录像，互不重叠）：

| 用途 | 录像 | N 范围（批均值） |
|---|---|---|
| 计算 plant 标定 | seed 7（low/medium/high）+ `k1_extreme` | 0.3k–72k；k1 为 79k–118k（p95 150k） |
| 控制器标定 | seed 8 | 同量级 |
| 验证 | seed 9 | 0.3k–72k |

`k1_extreme` 来自更早的一个 EVIS 配置（抗锯齿关闭、HDR），用来覆盖 "very high / extreme" 负载。它和其他录像的差别不只是 N，见第 4 节。

| 负载档 | 覆盖情况 |
|---|---|
| idle | 每个频率测量前采空闲功率（3 s），另有 v = 0 的段（约 300–1000 事件/批） |
| low 10–20k | 有 |
| medium 30–40k | 有 |
| high 50–60k | 有 |
| very high 70–80k | 有（s7–s9 最高约 72k，k1 最低 79k） |
| extreme | k1：均值 118k，p95 150k |

- **频率档**：
  - plant：12 档，0.4992–1.984 GHz；QoS = 25 附近加密为 0.96、1.0368、1.1136 GHz；
  - 控制器标定：6 档；验证：6 档，含 0.96 GHz。
  - 最高档为 1.984 GHz：Orin 没有 TX2 的 2.0352 GHz，控制器的最高档映射到 1.984 GHz。
  - 频率通过 min/max（userspace 模式下加 setspeed）锁定。实测频率与设定值一致，最小值/设定值 = 1.000。
- **测量模式**：
  - capacity：批次尽快输入，测吞吐率 q_OP（batch/s）；
  - paced：按 25 Hz 实时输入（与部署一致），测整板功率 VDD_IN、CPU 利用率（/proc/stat，8 核平均）和延迟。
  - 每个点先预热 5 批，重复 3 次，取中位数。
- **规模**：CPU 映射 2808 次运行，468 个点（plant 252、控制器 108、验证 108）。
- **重复性与热状态**：
  - 重复测量之间的差（max − min）/中位数，p95 分别为：q 2.3%，P 2.1%。
  - CPU 温度最高 49.2 °C，冷却状态始终为 0，没有降频。
  - 每个窗口只有 60 批（paced 模式约 2.4 s），**没有测长时间的热稳态**。

## 4. 结果（CPU 映射）

| 频率 GHz | q_OP（N ≤ 72k） | q_OP（k1，79–118k） | P_in（paced, W） | CPU 利用率 | paced 平均延迟 | paced 实际完成批数/60 |
|---|---|---|---|---|---|---|
| 0.499 | 13.0–13.4 | 12.0 | 6.01 | 0.17 | 1.14 s（过载） | 31 |
| 0.806 | 20.9–21.5 | 19.3 | 6.19 | 0.16 | 0.26 s（过载） | 51 |
| **0.960** | **25.0–25.5** | 22.9 | 6.27 | 0.16 | 44 ms | 59 |
| 1.037 | 27.2–27.4 | 24.7 | 6.28 | 0.14 | 41 ms | 59 |
| 1.114 | 28.9–29.5 | 26.4 | 6.28 | 0.14 | 38 ms | 60 |
| 1.421 | 36.2–37.3 | 33.1 | 6.28 | 0.11 | 30 ms | 60 |
| 1.728 | 44.4–44.8 | 39.7 | 6.43 | 0.09 | 25 ms | 60 |
| 1.984 | 49.8–51.2 | 45.0 | 6.92 | 0.08 | 22 ms | 60 |

空闲功率约 5.6–6.1 W。

主要发现：
1. **在 0.3k–72k 范围内，q_OP 基本不随 N 变化**（同一频率下差异约 ±1%），只随频率近似线性增长。
   - 原因：Farneback 光流按整帧计算，在 1.98 GHz 时约 23 ms/批，占主导；edges / DF / DS 合计约 3 ms。
   - 这和 TX2 吞吐率模型"随速度/复杂度下降"的形式不同。
2. **k1 的吞吐率低约 10%**。但 k1 的 EVIS 配置不同（HDR、无抗锯齿），事件的空间分布也不同。目前的数据**无法区分**这是 N 的影响还是配置的影响。
3. **QoS = 25 的边界正好在 0.96 GHz**：
   - 中位数为 25.0–25.5，单次重复的最小值约为 24.8；
   - 1.0368 GHz 及以上都满足 QoS，0.806 GHz 及以下都不满足。
4. **功率随负载变化很小**：paced 模式下从 6.0 W（0.5 GHz）到 6.9 W（1.98 GHz），主要取决于频率。CPU 利用率是 8 核平均，最高只有 0.17，因为流水线只用到约 1–2 个核。
5. **过载时的 paced 延迟取决于窗口长度**：q < 25 时队列持续增长，平均延迟随窗口变长而增大。表中的数值只对 60 批的窗口有效，不能作为稳态延迟。

## 5. GPU 映射（原部署：OF 在 GPU 上）

- **数据**：只有 plant 标定录像（s7）。3 个 CPU 频率档 × 18 段 × 3 次重复 × 2 种模式，共 324 次运行。
- GPU 频率没有锁定，保持系统默认的 governor。

| CPU 频率 GHz | q_OP (batch/s) | P_in（paced, W） | CPU 利用率 | paced 延迟 |
|---|---|---|---|---|
| 0.499 | 121–124 | 6.81–6.89 | 0.09 | 16 ms |
| 1.114 | 132–133 | 6.89–6.94 | 0.05 | 12 ms |
| 1.984 | 136–138 | 7.73–7.93 | 0.04 | 10 ms |

- **QoS 始终满足**：即使在 0.5 GHz，吞吐率也约为 QoS 门限的 5 倍。因此在部署映射下，CPU 频率**不影响 QoS**。DVFS 只影响功率：最高档比最低档多约 1 W。
- **N 的影响很弱**：0.3k–70k 范围内，吞吐率在 121–124 之间。
- **局限**：
  - 重复性比 CPU 映射差，q 的 p95 为 7%；
  - 没有控制器标定集和验证集，也没有 k1；
  - 因此 GPU 表只用于说明部署映射下的行为，**没有经过独立验证**。
  - 选用方式：`orin_mapping: gpu`。
- **默认用 CPU 映射的原因**：
  - DARO 的决策变量是 CPU 频率。在部署映射下，这个变量与 QoS 无关，计算侧的权衡几乎消失。
  - CPU 映射保留了"频率—QoS—功率"的权衡，但它**不是原部署方式**。
  - 用哪种映射代表实际系统，需要作者决定。

## 6. 计算 plant（`cosim/orin_compute.py`）

- **数据**：`cosim/data/orin_app_op_{cpu,gpu}.json`，只用 plant 标定集（s7 + k1）。
- **查表方式**：
  - 输入：EVIS 的每批事件数 N 和频率档；
  - 输出：q_OP、P_in、利用率和延迟；
  - 每个频率档内对 N 线性插值，频率之间对 kHz 线性插值。
- **不外推**：
  - N 超出实测范围时取边界值，并标记 `orin_n_beyond_measured`；
  - 频率超出范围同样处理。
- 没有使用 EVENT_N → c_eq 的反推；DT 与 OP 不共用模型（DT 缺失时标记）。
- **配置**：
  - `plant_model: {compute_platform: orin_nx, orin_mapping: cpu|gpu, app_dt: missing|tx2_fit}`；
  - `run_cosim.py` 默认使用 `orin_nx`、`cpu`、`missing`；
  - 直接使用 `DaroCoSimEnv` 时默认仍为 TX2。

## 7. 控制器标定（只重新标定参数，函数形式与算法不变）

- **拟合内容**：用 s8 重新拟合 THR_A..R、COMP_P0_W、COMP_K_U_W_PER_GHZ；k_dyn = 1.5 W 和事件容量 C 保持不变。
  - 保存到 `envs/orin_nx_nominal.json`；
  - 启用方式：`robot_env.set_platform_nominal('orin_nx')`，或 `computing.controller_nominal: orin_nx`。
- **拟合结果**：q RMSE 0.52 batch/s，P RMSE 0.28 W。
  - THR_B ≈ 0，THR_D ≈ 0，即吞吐率与 v·c 无关，与第 4 节的发现一致；
  - **K_U = −0.11 W/GHz，略为负值**：最小二乘的结果没有约束符号；由此造成的功率差异不超过 0.23 W，如实保留。
- **频率候选集**：控制器的 11 档频率不变，最高档映射到 1.984 GHz。

## 8. 验证（s9，108 个点；三个模型都没有用过 s9）

| 模型 | q MAE / RMSE / 偏差 (batch/s) | P MAE / RMSE / 偏差 (W) | 利用率 MAE | QoS 误判 | 实际 < 25 但预测可行 | 实际不可行点数 |
|---|---|---|---|---|---|---|
| 计算 plant（s7 表） | 0.14 / 0.27 / −0.06 | 0.010 / 0.014 / +0.001 | 0.006 | 1 / 108（保守方向） | 0 | 36 |
| 控制器，Orin 标称（s8 拟合） | 0.42 / 0.52 / +0.05 | 0.26 / 0.29 / −0.11 | **0.43** | 0 / 108 | 0 | 36 |
| 控制器，旧 TX2 标称 | 11.3 / 15.1 / −7.6 | 3.02 / 3.47 / +3.02 | 0.35 | 40 / 108 | **13** | 36 |

- **plant**：误判的 1 个点在 0.96 GHz、medium 5 m/s 处，预测值 24.69，实测 25.32。方向偏保守（预测不可行，实际可行）。
- **控制器**：
  - 0.96 GHz 时预测 25.02–25.17，**离门限只有约 0.1–0.2 batch/s**；单次重复的最小值低于 25。
  - 在 T7 闭环中，控制器基本选择 0.96 GHz，87 个周期中有 1 个 QoS 违约。
  - **利用率模型不适用于 Orin**（MAE 0.43）：u = q·N/(C·f) 中的事件容量 C 是 TX2 的参数，而 Orin 的计算量按帧而不是按事件。按要求只重新标定了参数，没有改模型形式；功率拟合吸收了这一偏差（P RMSE 0.29 W）。
- **旧 TX2 标称**在 Orin 上不可用：13 个点在实际不可行时被预测为可行，功率高估 3 W。

## 9. 局限

- APP-DT 缺失，QoS 只按 APP-OP 判定；没有 DT 与 OP 并发运行时的数据。
- 极端负载只有 k1 这一个、配置不同的录像。plant 在 N > 118k 时取边界值，没有经过验证。
- 测量窗口短（60 批），没有长时间热稳态；风扇为原配置（满速）。
- 默认的 CPU 映射不是原部署映射。原部署（OF 在 GPU 上）下 CPU 频率不影响 QoS，见第 5 节。
- 功率是整板 VDD_IN，包括空闲的 GPU 和外设，但不包括电机。

## 10. 复现

```bash
# PC：导出批次文件（不重新运行 Isaac）
cd ros2_isaacsim && $PY cosim/run_cosim.py --config cosim/configs/orin_recording.yaml ...   # 录像（已有，不需要重跑）
for c in low medium high; do for s in 7 8 9; do R=../logs/cosim/orin_recordings/${c}_s$s
  python3 orin/profile_orin.py export --h5 $R/events.h5 --batches-csv $R/batches.csv \
    --out ../logs/orin_profiling/recordings/${c}_s${s}_sub.bin --ranges 38:60,238:60,538:60,838:60,1138:60,1438:60; done; done
bash orin/app_op/fetch_sources.sh    # 拷贝 APP-OP 源码 + SHA256；把 orin/、*.bin 拷到 Orin 的 ~/daro_profiling/{orin,rec}/
# Orin（ssh user@<orin>；需要 sudo，按提示输入密码，不要写进脚本）
cd ~/daro_profiling && cmake -S orin/app_op -B orin/app_op/build && cmake --build orin/app_op/build -j
# GPU 版本：cmake -S orin/app_op -B orin/app_op/build_gpu -DWITH_GPU=ON
sudo bash orin/run_campaign.sh s7 cpu; sudo bash orin/run_campaign.sh k1 cpu
sudo bash orin/run_campaign2.sh s8 cpu; sudo bash orin/run_campaign2.sh s9 cpu; sudo bash orin/run_campaign2.sh s7 gpu
# PC：建表、标定控制器、验证
rsync -az user@<orin>:daro_profiling/raw/ ../logs/orin_profiling/raw/
python cosim/analysis/orin_tables.py && python cosim/analysis/orin_tables.py --mapping gpu
```

`k1_extreme.bin` 由更早的 EVIS 测试录像导出，测量段为 `--segments 20:60,120:60,200:60`。它只保存在本地的 `logs/orin_profiling/recordings/` 中，与 `events.h5` 一样被 gitignore，没有提交到仓库。

原始日志：`logs/orin_profiling/raw/`（每次运行一行 CSV，另有 stdout 日志和逐批时间）。汇总：`logs/orin_profiling/{aggregate,summary,validation}_*`。
