"""读取 sensor_gyro_fifo；只恢复采样时间和物理量，不做信号修复。"""
import numpy as np
from pyulog import ULog
from data_types import RawGyroData
from config import CHANNEL_AXES


def read_fifo(log_path, instance):
    """读取外部日志。输入：路径和 FIFO 实例；输出：ULog 对象及原始字段字典。"""
    ulog = ULog(str(log_path), message_name_filter_list=["sensor_gyro_fifo"])
    return ulog, ulog.get_dataset("sensor_gyro_fifo", instance).data


def decode_fifo(log_path, ulog, fifo, training_channel="wy"):
    """恢复 FIFO 所选通道的有效样本。输入：入口已校验字段；输出：未排序、未修复的 RawGyroData。

    PX4 FIFO 内数组按时间从旧到新排列，timestamp_sample 对应包末采样时刻：
    t[j] = timestamp_sample - (samples - 1 - j) * dt。只读取 j < samples。
    原始 int16 乘以每包 scale，得到 FRD 板坐标系角速度 rad/s。
    """
    axis = CHANNEL_AXES[training_channel]
    counts = fifo["samples"].astype(int)
    columns = np.arange(32)
    used = columns[None, :] < counts[:, None]
    sample_time_us = (fifo["timestamp_sample"].astype(float)[:, None]
                      + (columns[None, :] - counts[:, None] + 1) * fifo["dt"][:, None])
    values = np.column_stack([fifo[f"{axis}[{i}]"] for i in range(32)])
    channel = (values * fifo["scale"][:, None])[used].astype(float)
    time = (sample_time_us[used] - ulog.start_timestamp) * 1e-6
    return RawGyroData(time, channel, np.arange(len(time)),
                       float(np.median(fifo["dt"])) * 1e-6,
                       int(ulog.start_timestamp), int(fifo["device_id"][0]), str(log_path))
