# PX4 接入约定

模型编号：`cd8e5620c255bf08`，阶数：3。

1. 将 `periodic_gpr_model.hpp` 包含到自定义补偿模块中；更新文件后重新编译、刷写。
2. 在线输入必须与训练输入一致：`sensor_gyro_fifo.y[j] * scale`，FRD 板坐标系，rad/s。
   FIFO 时间为包末采样时间，按 `timestamp_sample-(samples-1-j)*dt` 恢复。
   本工具没有施加额外校准、板到机体旋转或低通滤波。若接入另一级信号，需先核对传递关系。
3. 频谱直接使用真实 FIFO 时间戳与观测值，积分使用实际相邻采样时间差。
   使用 `predict_phase_reference(phi)` 和历史真实 wy 做互相关，建立共同相位坐标。
   窗口、更新间隔以秒定义；频率搜索、积分、校正默认参数在头文件中。
   该头文件不是完整的相位跟踪或 PX4 模块实现。
4. 锁定且处于允许工况时：`wy_corrected = wy_measured - offline_gpr::predict_oscillation(phi)`。
   不额外减去训练周期均值；其他通道不做此补偿。实际送入 EKF 的位置由 PX4 模块决定。
5. 相位更新要保证正向推进；未锁定或超出允许频率时，按模块约定停用补偿。
6. `kRuntimeFrequencyMinHz/MaxHz` 是配置生成的候选范围，不表示训练已覆盖该范围内全部工况。
7. `model.json` 的离散矩阵仅描述周期之间波形差异，不是置信概率或飞行效果保证。

单精度波形检查最大绝对误差：2.81607545e-07 rad/s。
本工具只生成离线模型及头文件，不包含 PX4 完整固件编译或飞行验证。
