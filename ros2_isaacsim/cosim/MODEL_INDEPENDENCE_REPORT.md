# Simulation Plant 与 Controller 模型独立性报告

日期：2026-12-13　分支：`sim/evis-cosim`（仅本地）　范围：`ros2_isaacsim/cosim/` 协同仿真

本报告不涉及论文，不修改 DARO 算法、目标函数、权重和 SOH 估计器。第一阶段没有使用新的硬件测量；第二阶段的 Orin NX 实测见下文"更新"一节。
下文所有数字都来自本仓库的日志（`logs/cosim/independence/`、`logs/cosim/system_tests/`、
`logs/cosim/evis_calibration/`），可用文末的命令复现。

## 更新：第二阶段（Orin NX 计算 plant、电池 OCV 修正）

本节优先于下文的旧结论。下文保留第一阶段的原文，其中与本节冲突的地方以本节为准。

| 模块 | 第一阶段 | 第二阶段默认（`run_cosim.py`） | 等级 |
|---|---|---|---|
| 计算：吞吐率、功率、利用率 | plant 与控制器共用 TX2 拟合（L1），通过 c_eq 反推 | plant 使用 Orin NX 实测表（APP-OP 真实代码，s7 + k1 录像）；控制器使用 s8 录像重新标定的解析模型；s9 录像独立验证 | **L4（仅 APP-OP、CPU 映射）** |
| APP-DT | 与 APP-OP 共用模型 | 代码缺失，plant 中标记为缺失，QoS 只按 APP-OP 判定 | 无 |
| 电池 OCV 与 ECM | 共用 `_voc`（带负载的端电压）+ 按伪 OCV 辨识的 R，IR 压降重复计算 | 控制器：静置 OCV + 单体 1–2 重新辨识的 R；plant：单体 3–4；单体 5 留出验证 | L3（单体数据，不同单体），不是电池组数据 |
| SOH 估计 | 在模型一致时误差 ≤ 0.02（依赖旧 OCV 人为的 SOH 偏移） | 12 km 任务下不可辨识：门控关闭，沿用先验 1.0，误差 +0.10/+0.20 | 见电池报告第 4 节 |
| 退化（Xu / Ah） | 同一 Xu 模型 | 未改动 | 模型一致的预测退化，不是独立证据 |
| 运动、事件 | Isaac PhysX、EVIS | 未改动 | L3 |

验证结果（s9 录像，108 个点）：
- **Orin 计算 plant**：q MAE 0.14 batch/s，P MAE 0.01 W，QoS 误判 1 次（保守方向）。
- **控制器 Orin 标称模型**：q MAE 0.42 batch/s，P MAE 0.26 W，QoS 误判 0 次。利用率 MAE 为 0.43，这个模型形式不适用于 Orin。
- **旧 TX2 标称模型**：有 13 个点在实际不满足 QoS 时被预测为可行。

电池（留出单体 5）：端电压 MAE 为 Original 174 mV、Corrected 30 mV、Independent 12 mV。

集成测试：
- T1–T6：50/50 通过（`logs/cosim/integration_v2/`）；
- T7 Isaac 闭环冒烟测试：通过；
- 离线测试：68/68 通过。

详见 `ORIN_NX_PROFILING_REPORT.md`、`BATTERY_MODEL_VALIDATION_REPORT.md`、`KNOWN_ISSUES.md`。

## 0. 结论摘要

1. **默认配置下，plant 与 controller 的机械、计算、电池和退化模型完全相同（L1）。** 两者调用
   `envs/robot_env.py` 中同一组函数和参数。真正独立于控制器模型的只有两部分：运动（Isaac Sim PhysX）
   和事件负载（EVIS 渲染生成）。但这两部分也都是仿真，不是硬件数据（L3，而不是 L4）。
2. 电池在默认配置中有 L2 扰动：逐回合的单体差异（R0 ×U(0.8, 1.3)、OCV ±20 mV、老化形状 ×U(0.7, 1.3)），
   以及 BMS/传感器噪声。这是参数扰动，不是独立模型。
3. 本阶段新增了可选的 plant-only 变体（`plant_model:`，控制器看不到），见第 4 节：
   - `lipo_ocv_ecm`：OCV 来自留出的 LiPo 单体 3/5，对 OCV 而言是 L3 交叉数据；
   - 吞吐率查找表：与拟合模型使用同一份数字化数据，只是函数形式不同（弱 L3）；
   - 若干 L2 扰动。
4. **主要发现：SOH 估计只在模型一致时准确。** plant 与控制器共用 OCV/ECM 时，DA-Lag-RLS 的 SOH 估计误差
   在 0.02 以内。换成留出单体的 OCV 后，估计停在 0.98–1.00，真实 SOH 为 0.9/0.8 时误差分别为 +0.10/+0.18；
   R0 ×1.5 时误差为 −0.04 至 −0.08。估计器给出的误差界始终约为 0.025，**在模型失配下过于乐观**（第 5.5 节）。
5. 退化评价存在循环：评价指标与 DA-Lag-RLS 使用同一个 Xu 模型和同一组参数。默认设置下的退化结果
   应称为"模型一致的预测退化"（model-consistent predicted degradation）。
6. 没有任何模块达到 L4。缺少的硬件数据列在第 7 节。

## 1. 验证等级定义

| 等级 | 含义 | 本仓库中的例子 |
|---|---|---|
| L1 | 同模型功能测试：plant 与 controller 结构、参数都相同，只验证实现正确、接口和守恒关系 | 默认的电机功耗、计算功耗、吞吐率、ECM |
| L2 | 同结构、独立参数或扰动：参数偏离 controller 的标称值，或加入人为的未建模项 | 单体差异、传感器噪声、`motor_scale`、`battery_r_scale` 等 |
| L3 | 交叉模型：plant 使用不同的模型结构或不同来源的数据，但仍不是目标硬件的数据 | Isaac 运动、EVIS 事件、`lipo_ocv_ecm`、吞吐率查找表、Ah 衰减模型、PyBaMM |
| L4 | 独立的真实硬件数据：在目标机器人、TX2 和电池组上测得，且未参与 controller 的标定 | **无** |

本报告中，任何 L1/L2/L3 结果都不作为 L4 证据。

## 2. 模块对比（Plant vs Controller，默认配置）

"同结构/同参数/同数据/同函数"都指 plant 相对于 controller。"GT 泄漏"指 controller 是否能读到 plant 的
真值。"独立硬件数据"指仓库中是否有未参与 controller 标定的实测数据。

| 模块 | Plant 实现 | Controller 模型 | 同结构 | 同参数 | 共享标定数据 | 同一函数 | GT 泄漏 | 独立硬件数据 | 循环验证 | 默认等级 | 可选变体等级 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 机器人动力学/运动 | Isaac Sim PhysX + daro_sim 路径跟随，实测速度、加速度、距离 | 无动力学模型；速度命令即速度（有加速限制假设） | 否 | — | 否 | 否 | 否 | 否（仿真） | 否 | L3 | — |
| 事件负载 | EVIS（渲染→事件，阈值 0.2，346×260，40 ms 批） | `EVENT_N(v, c)` 表（论文 Table II，图读数）及其逆 `events_complexity` | 否 | — | 否 | 否 | 否 | 否：没有同场景的真实相机数据 | 部分：plant 用控制器同一张表的逆求 `c_eq` | L3 | — |
| 机械功耗 | `motor_power(v, a)`，稳态拟合 1.1625 + 1.14005v + 0.10893v³，加速度项 1.5\|a\|v 和绕组热模型为示意值 | 同一函数 | 是 | 是 | 是（拟合系数，无原始数据） | 是 | 否 | 否 | 是 | L1 | L2：`motor_scale`、`motor_const_w`、`motor_turn_w_per_radps` |
| 计算功耗 | `EventComputeModel`：P0 + K_U·W + k(f/2)³，W 由实测事件数和吞吐率计算 | `util_compute_power(v, f, c)`（N 取自事件表） | 是 | 是 | 是（`COMP_TABLE_W`，图读数） | 等价：N 取事件表值时逐位相等（离线测试误差 0） | 否 | 否 | 是 | L1 | L3（同数据）：`compute_power: measured`；L2：`compute_power_scale` |
| CPU 利用率 | W/f，W = min(q_s·N/C, f) | `cpu_utilization`（同一公式） | 是 | 是 | 是 | 等价 | 否 | 否 | 是 | L1 | 随计算变体变化 |
| 吞吐率（APP-DT/APP-OP） | `compute_throughput(v, f, c_eq)`，两个应用共用 | 同一函数及其逆 | 是 | 是 | 是（high 复杂度曲线，图读数） | 是 | 否 | 否 | 是 | L1 | 弱 L3：`throughput: table`（同一份数据） |
| 电池电压 | 2RC ECM，OCV `_voc`（另一电池的截图放电曲线），R/τ 来自 LiPo 单体 1、2 的脉冲拟合；加单体差异 | SOH 估计器和规划器使用标称 ECM 与 `_voc` | 是 | 标称参数相同，真值有 L2 扰动 | 是 | 是 | 否：只观测含噪的端电压和电流 | 部分：LiPo 单体 1–5 有数据（约 1 Ah，不是实际电池组） | 是 | L1+L2 | L3（OCV）：`lipo_ocv_ecm`；L2：`battery_r_scale` |
| SOC | 按真实容量 Q_n·SOH 做库仑积分 | BMS 按额定 Q_n 计数（有偏），控制器自己估计 SOH | 是 | 是 | — | 是 | 否：控制器只看到 BMS SOC | — | 是 | L1 | L2：`battery_capacity_scale` |
| SOH / 容量 | Q_act = Q_n·SOH（设定值） | SOH 估计器：用标称 OCV/ECM 拟合端电压残差 | 是（同一个 OCV/R(SOH) 模型） | 是 | 是 | 是 | 否（观测中 SOH 通道恒为 1） | 否 | **是**（第 5.5 节） | L1 | L3/L2 变体下误差显著 |
| 内阻 | R0(SOC)·(1 + 1.25(1−SOH))·r0_scale，R1/R2 随老化变化 | 同一参数（标称 r0_scale = 1） | 是 | 标称相同，真值有 L2 扰动 | 是 | 是 | 否 | 部分（LiPo 脉冲，单体 3 在时域验证中 RMSE 12 mV） | 是 | L1+L2 | L2：`battery_r_scale` |
| 长期退化 | 回合内 SOH 不变；评价时用 Xu 模型（`xu_mission_fd`）计算任务衰减 | DA-Lag-RLS 的 `XuMissionModel`：同一个 Xu 模型、同一组参数 | 是 | 是 | 是（k_cyc 由 LiPo 单体 1、2 的 k_eff 迁移得到） | 是 | 否 | 否（LiPo 协议不是任务工况） | **是** | L1 | 弱 L3：Ah 吞吐量衰减（单体 3–5） |

## 3. 数据来源与标定记录

| 数据 | 文件 | 来源 | 被谁使用 | 说明 |
|---|---|---|---|---|
| 电机功耗系数 | `envs/robot_env.RobotParams` | "robot measurements" 的稳态拟合，仓库中无原始数据 | plant 和 controller | 加速度项和热模型为示意值 |
| 计算功耗表 `COMP_TABLE_W` | `envs/robot_env.py` | 从能耗建模工具的图上读数 | plant 和 controller（util 拟合 RMSE 0.42 W） | 无 TX2 原始数据 |
| 吞吐率曲线 | `paper/figures/data/throughput_high_complexity.csv` → `cosim/data/throughput_table.csv` | 从论文图像素读出（±0.1 batch/s），v2、v3、v5 只有两端频率 | 拟合模型（controller 和默认 plant）与 table 变体 | 两者是同一份数据 |
| 事件表 `EVENT_N` | `envs/robot_env.py` | 测量图读数，场景不同 | controller；plant 只在求 `c_eq` 时使用 | EVIS 标定结果见 `SIMULATOR_VALIDATION_REPORT.md` |
| OCV `_voc` | `battery_model/real_battery_discharge/`（daro_backup） | 另一电池放电曲线的截图，包含负载 IR 压降，并非 OCV | plant 和 controller | 与 LiPo 1C 曲线相比偏差 −115 mV（第 5.6 节） |
| R、τ | `battery_model/pulse_rc_fit.json` | LiPo 单体 1、2 的 1C 脉冲（训练），单体 3 验证（时域 RMSE 12 mV） | plant 和 controller | 按 R ×0.8082 缩放到电池组 |
| 留出单体 OCV | `cosim/data/lipo_pack_ocv.json`（`analysis/build_plant_data.py`） | LiPo 单体 3、5 的 1C 充放电平均曲线（伪 OCV），按 SOH 插值，×4 串 | 仅 `lipo_ocv_ecm` | SOH 节点 1.00–0.70；单体 4 无 EIS 充放电记录 |
| Xu k_cyc | `battery_model/lipo_fit_parameters.json` | 单体 1、2 的 k_eff = 4.81e-4 /循环，通过文献 Xu 形状迁移；单体 3 验证 RMSE 6.7 个百分点 | 评价和 DA 控制器 | 迁移假设 |
| Ah 衰减 | `cosim/data/lipo_ah_fade.json` | 单体 3–5 的 Capacity_std：k = 7.24e-4 /等效全循环（单体 3/4/5 分别为 8.6/10.3/5.3e-4） | 仅独立评价 | 无应力因子 |
| PyBaMM 可行性 | `logs/cosim/independence/pybamm_feasibility.json` | PyBaMM 26.12 SPMe，6 组文献参数，与单体 3–5 的 1C 曲线比较 | 未接入 plant | 见第 5.6 节 |

## 4. 可选的独立 plant 变体（`cosim/plant_variants.py`）

配置键 `plant_model:` 只传给 `CoSimPlant`，不进入 `plant_cfg`，也就不会传给任何控制器。Part C 和离线测试
都验证了这一点。

| 变体 | 作用 | 等级 | 局限 |
|---|---|---|---|
| `battery_backend: lipo_ocv_ecm` | `ECMBattery` 子类，OCV(SOC, SOH) 改用留出单体的伪 OCV 表；复位后接管电池状态（SOC、SOH、RC、单体差异） | OCV 为 L3 交叉数据；R/τ 与 controller 相同 | 1C 伪 OCV 而不是静置 OCV；约 1 Ah 的单体只按电压缩放，不是实际电池组；无温度依赖 |
| `throughput: table` | 对数字化数据在 (s = v·c/3, f) 上做分段线性查找；缺失格由 v1/v4 两列线性插值，再按两端频率的残差修正 | 弱 L3（同数据，不同函数形式） | 对数据格点逐点复现（离线测试误差 0）；s < 1 和 s > 5 时线性外推 |
| `compute_power: measured/util` | 只改 plant 的计算功耗模型 | `measured` 为同数据下的 L3 | 同一张 `COMP_TABLE_W` |
| `battery_r_scale`、`battery_capacity_scale`、`compute_power_scale`、`motor_scale`、`motor_const_w`、`motor_turn_w_per_radps` | 参数扰动和人为的未建模项 | L2 | 幅值是人为设定的，没有硬件数据支撑 |
| Ah 吞吐量衰减（`AhFade`） | 独立的退化评价器，与 Xu 并列输出 | 弱 L3 | 没有 SOC、DoD、温度依赖；只用于检查排序 |

**PyBaMM SPMe 后端（未接入，理由如下）。** 在可选的 venv 中，用 6 组 PyBaMM 文献参数做 1C 放电，
与 LiPo 单体 3–5 比较（容量归一化，截止 3.0 V）。最接近的 Marquis2019（LCO/石墨 Kokam 软包）RMSE 约 48 mV，
其余为 80–192 mV；单体之间的差异约 2 mV。没有一组参数是为这个电池标定的。按要求，不把未经验证的
PyBaMM 默认参数当作"更真实"的 plant，因此保留 ECM。若要做 SPMe plant，至少需要对该 LiPo 单体做参数辨识
（OCP、扩散系数、电导率），并在留出单体上验证。

## 5. 独立性验证结果

命令：`$PY cosim/analysis/build_plant_data.py && $PY cosim/analysis/independence_tests.py`
（用时 1679 s，结果在 `logs/cosim/independence/independence_results.{md,json}`）。

### 5.1 固定动作序列：回放 Isaac Sim + EVIS 运行（Part A）

回放 9 次 EVIS 标定运行（low/medium/high × 种子 7/8/9；每次 162 s，速度 0→5 m/s 阶梯）中实测的运动和逐批
事件数。DVFS 采用固定序列（每 10 s 依次切换 10/7/4/0 档）。运动和事件不依赖 plant，因此各个变体的输入
完全相同。下表是 9 次运行的平均，Δ 相对于标称 plant。标称 plant 等于 controller 的模型在实测输入上的取值，
所以这些 Δ 也就是 controller 模型的预测误差。

| 变体 | Δ电机功耗 % | Δ计算功耗 % | Δ吞吐率 batch/s | QoS 违约 % | ΔSOC 降 % | Δ平均端电压 V |
|---|---|---|---|---|---|---|
| 标称（L1） | 0 | 0 | 0 | 39.2 | 0 | 0 |
| L2 电机 ×1.15 | +15.2 | 0 | 0 | 39.2 | +7.4 | −0.015 |
| L2 电机 +1.5 W | +16.9 | 0 | 0 | 39.2 | +8.2 | −0.017 |
| L2 转向 2 W/(rad/s) | +2.6 | 0 | 0 | 39.2 | +1.3 | −0.003 |
| L2 R0 ×1.5 | 0 | 0 | 0 | 39.2 | +0.7 | −0.093 |
| L2 容量 ×0.93 | 0 | 0 | 0 | 39.2 | +7.5 | 0 |
| L2 计算功耗 ×1.10 | 0 | +10 | 0 | 39.2 | +5.3 | −0.011 |
| L3 吞吐率查找表 | 0 | +3.8 | +1.5 | 41.0 | +2.0 | −0.004 |
| L3 计算功耗（measured 表） | 0 | −7.4 | 0 | 39.2 | −4.0 | +0.008 |
| L3 电池 lipo_ocv_ecm | 0 | 0 | 0 | 39.2 | −7.3 | **+1.16** |
| 组合（L3 电池 + 查找表 + L2 机械/R0） | +32.2 | +3.8 | +1.5 | 41.0 | +9.6 | +1.06 |

- 所有变体、所有运行的能量和电荷守恒都成立：P_load = V·I 的最大相对误差 1.6e-16；
  ΔSOC = ∫I dt/(η·Q_act) 的最大相对误差 7.5e-14。仿真时间等于周期数，每个周期 25 批完整。
- QoS 违约率较高，是因为固定 DVFS 序列中有 0 档（0.50 GHz）；这是测试设计，不是控制器行为。
- 换成留出单体的 OCV 后，端电压平均高 1.16 V（伪 OCV 在 SOC 1 时为 16.8 V，`_voc` 为 15.06 V）。
  在恒功率负载下电流随之降低，SOC 下降减少 7%。这是数据源之间的差异，**两者都不是实际电池组的测量值**。

### 5.2 闭环：相同控制器、不同 plant（Part B，合成后端）

1500 m，SOC0 0.6，SOH 0.9，c = 2，电池 realism 开启。合成后端用事件表生成负载，没有横摆，所以转向项不起作用。

- 4 种控制器（DA-Lag-RLS w=16000、Lag-RLS、BA-EPD、固定 3 m/s）在 11 种 plant 下全部完成任务，QoS 违约均为 0。
- 能耗随 plant 改变：例如 DA-Lag-RLS 在标称 plant 下为 8.54 kJ，组合变体下为 9.94 kJ。任务时间在 388–433 s。
- 在这个短任务和低负载下，各控制器的排序和行为对 plant 变体不敏感。这一点只说明控制器在该工况下稳健，
  不能外推到高负载或长任务。

### 5.3 真值隔离（Part C）：60/60 通过

- `controllers.py`、`methods/{lag_rls,baselines,soh_estimator,degradation_aware}.py` 中都没有
  `plant_variants`、`CoSimPlant` 或 `plant_model` 的引用。
- 11 种变体下：观测中的 SOH 通道恒为 1（BMS 模式）；控制器配置中没有 `plant_model` 的任何键；
  控制器内部的标称 `RobotParams` 保持不变（例如 plant 改用 `measured` 时，控制器仍是 `util`）；
  `SensorBus.battery` 拒绝访问；`SensorBus` 只暴露白名单中的 7 个量。
- 控制器能感知 plant 变化的唯一途径是观测量（端电压、电流、BMS SOC、速度、吞吐率）和白名单传感器。

### 5.4 退化：Xu 与 Ah 吞吐量衰减的交叉比较（Part D）

固定速度 1–5 m/s，1000 m，SOC0 0.9，SOH 0.9。

- Xu 与 Ah 模型的速度排序完全一致（Spearman 1.0），最优速度都是 3 m/s（3 m/s 与 4 m/s 非常接近）。
  两者比值为 0.99–1.36，Xu 的数值在 Ah 模型三个单体的范围（5.3–10.3e-4 /等效全循环）之内。
- 解释：在这样小的放电深度下，两个模型都由放电电荷量主导，因此排序一致是必然的，
  **并不说明 Xu 模型的 SOC、DoD、温度应力因子得到了验证**。

### 5.5 SOH 估计在 plant 失配下的表现（Part E）

DA-Lag-RLS，12 km，SOC0 0.6（终止时 SOC 约 0.25–0.35，让 OCV 斜率足以辨识 SOH），合成后端。

| plant | 真实 SOH | 真实容量比 | 估计 SOH | 误差 | 门控放行 | 估计器误差界 |
|---|---|---|---|---|---|---|
| 标称（L1） | 1.0 / 0.9 / 0.8 | 同左 | 0.98 / 0.90 / 0.78 | −0.02 / 0.00 / −0.02 | 是 | 0.025 |
| L2 R0 ×1.5 | 1.0 / 0.9 / 0.8 | 同左 | 0.95 / 0.86 / 0.72 | −0.05 / −0.04 / −0.08 | 是 | 0.025 |
| L2 容量 ×0.93 | 1.0 / 0.9 / 0.8 | 0.93 / 0.837 / 0.744 | 0.97 / 0.88 / 0.74 | +0.04 / +0.04 / 0.00 | 是 | 0.025 |
| L3 lipo_ocv_ecm | 1.0 / 0.9 / 0.8 | 同左 | 1.00 / 1.00 / 0.98 | 0.00 / **+0.10** / **+0.18** | 是 | 0.025 |

- 在模型一致的 plant 上，估计误差不超过 0.02（L1）。论文中 SOH 估计的表现属于这一等级。
- 当 OCV 来自另一来源时，估计几乎不随真实 SOH 变化，门控仍然放行，给出的误差界（0.025）明显小于实际误差。
  估计器的先验偏差界（`soh_r0_tol` = 0.25，`soh_ocv_tol_v` = 0.02 V）不足以覆盖这两个 OCV 来源之间的差异。
- 这不说明实际电池上的估计会是 +0.1 的误差：哪一个 OCV 更接近实际电池组，目前没有数据可以判断。
  它说明的是：**估计精度依赖 OCV 模型与电池的一致性，目前没有 L4 证据。**
- 按任务要求，本阶段不修改 SOH 估计器。

### 5.6 电池模型与 LiPo 单体的一致性（PyBaMM 可行性检查附带结果）

1C 恒流放电，与单体 3–5 比较（容量归一化，截止 3.0 V）：

| 模型 | RMSE mV（单体 3/4/5） | 平均偏差 mV |
|---|---|---|
| 仓库 plant ECM（电池组 ÷4） | 142 / 142 / 144 | −115 |
| PyBaMM Marquis2019 | 49 / 47 / 49 | −6 至 −9 |
| PyBaMM Chen2020 / Ai2020 / Mohtat2020 / Ecker2015 / Ramadass2004 | 约 80 / 91 / 116 / 130 / 192 | — |

仓库 ECM 偏低约 115 mV，与 `_voc` 是带负载的端电压曲线、ECM 又减去了 I·R 的已知问题一致
（`robot_env.VOC_LOAD_DROP_V` 的注释）。这只是与 LiPo 单体的比较；LiPo 单体并不是机器人的电池组。

### 5.7 功率/能量与仿真时间一致性（Isaac 系统测试）

见 `SIMULATOR_VALIDATION_REPORT.md` 的 Test 7 和 Test 8：

- P = V·I 的相对误差 5.7e-16（1028 个周期）；cell 侧能量 = OCV·I·dt；ΔSOC 误差 1.5e-16。
- headless、realtime+ROS、20 ms 墙钟延迟、GUI 和重复运行下，控制时序在仿真时间上完全一致；
  事件数差异 ≤ 0.5%（GPU 渲染的非确定性）。

## 6. 离线 profiling 脚本（`tx2/profile_event_replay.py`）

仓库中没有 TX2 profiling 数据，所以提供离线事件回放脚本，在 TX2 上测量真实的计算 plant：

- PC 端：把 EVIS HDF5（cosim 配置 `event_camera.save_events_h5: true`）和 `batches.csv`（逐批速度）
  转换为 NPZ，TX2 上只需要 numpy。
- TX2 端：对每个 DVFS 档位，逐段（默认 250 批 = 10 s）回放，测量：
  - 吞吐率（批数/忙碌时间）；
  - `/proc/stat` CPU 利用率；
  - INA3221 VDD_IN 功率和该档位的空载功率。
- 两种模式：`capacity`（各应用在独立进程中并发、背靠背处理，测处理能力）和 `paced`（按 25 batch/s 实时投放，
  测实际服务率、丢批、功耗）。
- 应用接口与 `daro_tx2_agent.py` 相同（`--app NAME=module:Class`），可以直接替换为真实的 APP-DT/APP-OP。
  默认的 `reference_apps` 是**占位应用**，输出中标记 `placeholder_apps=1`。
- 本阶段只在 PC 上以 `--dry-run` 测试过（不切换 DVFS，功率为 NaN，`dry_run=1`），HDF5→NPZ 转换也已测试。
  **没有 TX2 测量结果。** 拿到数据后，可以由 (档位, 每批事件数, 速度) → (功率, 利用率, 吞吐率) 建立实测查找表，
  作为计算 plant（真正的 L4 候选）。

## 7. 缺失的硬件数据

1. **机器人电机功耗原始记录**：不同速度、加速度、转向、坡度、载荷下的电压和电流（目前只有拟合系数）。
2. **TX2 profiling 数据**：每个 DVFS 档位下，APP-DT/APP-OP 的吞吐率、CPU 利用率、板级功率与事件负载的关系
   （可用第 6 节的脚本采集），以及真实的 APP-DT/APP-OP 实现。
3. **真实事件相机记录**：在与仿真场景可比的环境中，DAVIS346 在不同速度下的事件数（用于 EVIS 阈值和噪声标定）。
4. **实际 4S 电池组的静置 OCV(SOC)**（GITT 或小电流充放电）、脉冲内阻，以及不同老化程度下的数据。
5. **温度数据**：电池和电机在任务中的温度（热模型参数目前标注为"需要标定"）。
6. **任务工况下的长期循环数据**（实际电池组按任务功率曲线循环），用于验证 Xu 的应力因子，或替换为其他退化模型。
7. **真实任务的端到端数据**（论文 Table V 对应的实测）：任务时间、能耗、SOC 轨迹。

## 8. 仍未解决的循环验证问题

1. 默认配置下机械、计算、电池模型与控制器完全相同，所有基于默认 plant 的性能数字都属于 L1/L2。
2. 评价用的 Xu 退化模型与 DA-Lag-RLS 内部模型相同（同参数）。默认的退化结果只能称为
   "model-consistent predicted degradation"。Ah 模型只能检查排序，而且在小 DoD 下这种比较的区分度很低。
3. plant 计算 `c_eq` 时用的是控制器同一张事件表的逆，吞吐率和计算功耗仍在控制器的参数化之内。
4. SOH 估计器和 plant 电池使用同一个 OCV/ECM。在默认 plant 上，SOH 估计的准确度是模型一致的结果（第 5.5 节）。
5. 吞吐率查找表与拟合模型来自同一份数字化数据，只能说明对函数形式的敏感性。
6. EVIS 本身没有经过物理标定，其事件数随速度的形状与 Table II 不同。

## 9. 本阶段修改和新增的文件

- 新增：
  - `cosim/plant_variants.py`
  - `cosim/data/{lipo_pack_ocv.json, throughput_table.csv, lipo_ah_fade.json}`
  - `cosim/analysis/{build_plant_data.py, independence_tests.py, pybamm_feasibility.py}`
  - `tx2/profile_event_replay.py`
  - 本报告
- 修改：
  - `cosim/plant.py`：`plant_model` 参数，`EventComputeModel` 支持可替换的吞吐率函数和功耗缩放，电机扰动；
  - `cosim/env.py`：`plant_model` 参数，也可按回合设置；
  - `cosim/run_cosim.py`：`plant_model` 配置段；
  - `tests/test_cosim_offline.py`：新增 9 项检查，共 61/61 通过；
  - `cosim/README.md`；
  - `cosim/KNOWN_ISSUES.md`（第 21–26 条）。
- 默认行为不变：`plant_model` 为空时与修改前逐位相同（离线测试中有专门检查）。

## 10. 复现

```bash
cd ros2_isaacsim
PY=~/miniconda3/envs/env_isaacsim/bin/python
$PY tests/test_cosim_offline.py                       # 61 checks
$PY cosim/analysis/build_plant_data.py                # cosim/data/
$PY cosim/analysis/independence_tests.py              # Part A-E, 约 28 min，需要 logs/cosim/evis_calibration
# PyBaMM（单独 venv：python3 -m venv pybamm_env && pybamm_env/bin/pip install pybamm pandas）
$PY cosim/analysis/pybamm_feasibility.py --ecm ../logs/cosim/independence
pybamm_env/bin/python cosim/analysis/pybamm_feasibility.py ../logs/cosim/independence/pybamm_feasibility.json
```
