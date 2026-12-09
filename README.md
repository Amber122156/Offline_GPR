# FIFO 单通道周期 GPR 离线训练工具

从同一样机、固定频率附近的悬停日志中恢复 FIFO 样本，使用 FFT 和临时 GPR 跟踪共同相位；逐周期去均值和独立拟合，再按原始完整度加权融合。

## 运行

Python 3.10 或更新版本，在本目录打开终端：

```powershell
python -m pip install -r requirements.txt
python run_training.py
```

按提示输入日志完整路径，或直接传入：

```powershell
python run_training.py "E:\Codex\Log\18hZ.ulg"
```

`config.py` 的 `analysis_start_s/analysis_end_s` 是使用者选定的悬停范围；`frequency_min_hz/frequency_max_hz` 应包含实际测量频率，不能仅凭文件名决定。主峰位于搜索带边界的窗口不用于初始化或更新。

在 `config.py` 中设置 `training_channel = "wx"`、`"wy"` 或 `"wz"`，选择本次训练的陀螺仪通道，默认 `wy`。一次运行只训练一个通道。
`CHANNEL_OVERRIDES` 按通道填写需要单独设置的参数，例如：

```python
training_channel = "wx"
CHANNEL_OVERRIDES = {
    "wx": {"frequency_min_hz": 9.0, "frequency_max_hz": 18.0},
    "wy": {"frequency_min_hz": 8.0, "frequency_max_hz": 19.0},
    "wz": {},
}
```

未覆盖的参数沿用 `Config` 默认值，上述数值仅演示配置方法。支持覆盖现有训练参数，通道名和参数名错误会直接报错。结果目录包含通道名；`config_used.json` 保存所选通道及本次实际生效的完整参数。模型、报告和图表同步标明通道。

每次运行在 `output_root` 下创建独立文件夹，默认在本工具的 `results/` 中。原始日志不修改，来源路径、SHA-256 和全部运行参数随结果保存。

## 数据和计算

1. `sensor_gyro_fifo` 每包只读取所选轴的 `samples` 个有效值，`wx/wy/wz` 分别对应 `x/y/z`。时间为 `timestamp_sample-(samples-1-j)*dt`，角速度为所选轴数组值乘以 `scale`，单位 rad/s，FRD 板坐标系。
2. 实测记录稳定排序；完全重复记录去重；同一时刻的冲突记录全部删除。短缺口局部线性增补，长缺口切段。保留的实测值不覆盖。
3. FFT、相位跟踪和 GPR 使用实测及短缺口局部补点；完整度评分始终依据原始真实样本。
4. FFT 窗口去均值、加 Hann 窗。采样间隔取 `(最后时间-最初时间)/(点数-1)`，按该平均间隔近似解释窗口内的采样时间。保留实测点，不建立整体重采样时间轴。FFT 长度取满足窗口点数及频率网格间距的 2 的幂，补零细化搜索网格；补零不产生时间观测，也不提高物理分辨率。
5. 每段先积累有效 FFT 窗口，再按频率积分相位。第一段初相位任意；最近 `temporary_cycles` 个完整周期各自去均值后建立临时 GPR。之后每个完整周期结束时更新临时模型，历史相位标签沿用，模型不重新选择零点。
6. 预测按生成时的模型和相位保存；实测/预测历史覆盖 `correlation_cycles` 个周期后启动互相关。搜索整数样本位移，换算为相位误差，先乘增益再按固定上限及单步推进量比例限幅。积分步长使用实际相邻时间差；长断点后等待有效窗口，并与保留的模型匹配共同相位。未锁定周期不进入最终融合。
7. 完整周期由展开相位跨越整数 `2*pi` 划分；每个训练点的相位来自同一份实测及局部补点序列上的跟踪结果。
8. 每个周期独立计算修复后训练数据的算术均值，扣除该均值后拟合，保留 rad/s 振幅。
9. `coverage=min(1, real_count*nominal_dt/T)`；`max_missing_fraction` 衡量最大连续缺失。`score=coverage**coverage_power*exp(-gap_penalty*max_missing_fraction)`，插值不增加评分。
10. 周期 GPR 使用共同 H 阶核 `k=2*F(phi_a).T*F(phi_b)`。单位圆球面聚类中心初始化在实际相位上，依次选取距已有中心最远的观测。簇内方差作观测噪声。在等价权重空间求后验均值，先验系数协方差 `2I`。
11. 各周期系数统一为 `[A1,B1,...,AH,BH]`，以归一化 score 融合。周期间离散矩阵 `S=sum(a_c*(b_c-bmean)*(b_c-bmean).T)`，相位方差 `F.T*S*F` 表示周期波形重复性，不是 GP 后验方差或置信概率。
12. 临时 GPR 按时序学习全分析范围，最终模型由全部合格周期融合。开发验证单独重放末尾连续时间范围：只用分界前周期融合的冻结模型，执行 FFT 和互相关，全程不拟合 GPR。未来观测不参与分界前模型的学习。独立验证周期与全量学习周期分别记录；谐波投影及残差指标不等同于姿态精度验证。

## 参数

全部数值在 `config.py`，输入入口统一检查一次：

| 参数 | 含义 |
|---|---|
| `spectrum_window_s` | FIFO FFT 窗口时长，s |
| `spectrum_update_s` | FFT 更新间隔，s |
| `frequency_step_hz` | FFT 补零后的频率网格最大间距，Hz |
| `frequency_filter_tau_s` | 频率单极点低通时间常数，s |
| `correlation_update_s` | 互相关更新间隔，s |
| `temporary_cycles` | 临时 GPR 每次使用的最近完整周期数 |
| `correlation_cycles` | 启动和更新互相关所需的历史周期长度 |
| `short_gap_max_s` | 可局部插值的最大时间间隔，s |
| `segment_edge_trim_s` | 连续片段两端排除长度，s |
| `harmonics/cluster_centers` | 共同谐波阶数、相位聚类数 |

其余覆盖率、评分、锁定和导出误差参数均有单位和作用注释。FFT 窗口须容纳临时 GPR 所需完整周期；最高谐波和聚类数量须适合 FIFO 典型采样间隔。程序不自动改参数重试，不吞掉数值或解析错误。

## 输出

```text
日志名称_通道_日期时间/
  summary.md                  本次结果说明
  run.log                     运行进度
  config_used.json            参数快照
  processing_log.csv          原始区间的插值、删除、重排、切段及排除记录
  cycle_summary.csv           全量学习的周期评分、最终权重、拟合误差及时间归属
  validation_cycle_summary.csv 冻结模型验证的周期筛选记录
  metrics.json                开发验证及最终全量拟合指标
  model/
    model.json                模型定义、相位跟踪约定和周期间离散矩阵
    cycle_models.npz          各周期系数、评分和权重
  px4/
    periodic_gpr_model.hpp    模型数组及跟踪参数
    integration_notes.md     接入说明
  figures/
    data_quality.png
    frequency_phase.png
    cycle_models.png
    fused_model.png
    compensation.png
```

终端分别输出时序学习和冻结验证的临时模型拟合次数。冻结验证拟合次数为 0。`frequency_phase.png` 显示全量学习的相位跟踪，`compensation.png` 显示独立冻结验证的合格周期，周期间不连接。

## PX4

模型格式版本为 3。头文件提供最终模型的 `predict_oscillation(phi)`、通道标识 `kTrainingChannel` 及 FFT / 相位跟踪默认参数。导出说明中的补偿量对应本次选定通道。使用相同 FRD 板坐标系 FIFO 输入，不额外扣除训练周期均值，不执行临时 GPR 拟合。

头文件只提供模型，不包含完整的 PX4 相位跟踪模块。接入模块须按真实时间语义实现跟踪；更新模型文件后重新编译刷写。候选适用频率范围来自配置，不代表已有日志覆盖了整个频带。

原始输入没有施加后续传感器校准、板到机体旋转或低通。在另一层级接入时，须明确对应的信号变换。离线补偿结果不证明姿态估计已改善。

## 检查

```powershell
python -m unittest discover -s tests -v
```

检查 FIFO 时间及局部插值后的 FFT、高频干扰、互相关修正方向、原始值保留、聚类、核矩阵等价性、时序学习不使用未来观测、断点重新定相、冻结验证和单精度导出。

依赖版本：NumPy 2.2.4、Matplotlib 3.10.1、pyulog 1.2.4。

## 依据

- 原论文第 II 节：周期核、频率低通、相位积分、互相关和相位聚类。
- https://github.com/XJX-UAV/Flapping-wing-State-Estimation ：作者的历史预测互相关和 GPR 实现。
- https://gaussianprocess.org/gpml/chapters/RW2.pdf ：GP 权重空间和函数空间表示。
- https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/msg/SensorGyroFifo.msg ：FIFO 数据定义。
- https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/src/lib/drivers/gyroscope/PX4Gyroscope.cpp ：FIFO 发布和缩放。
