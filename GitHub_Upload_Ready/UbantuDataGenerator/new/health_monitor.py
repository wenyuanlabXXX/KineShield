#!/usr/bin/env python3
import os
import glob
import time
import numpy as np

# 监听路径对齐原始数据集目录
WATCH_DIR = os.path.expanduser("~/px4_ros_ws/raw_datasets")
if not os.path.exists(WATCH_DIR):
    WATCH_DIR = os.path.expanduser("~/px4_ros_ws/raw_datasets")
    os.makedirs(WATCH_DIR, exist_ok=True)


def analyze_chunk(file_path):
    filename = os.path.basename(file_path)
    try:
        with np.load(file_path) as data:
            raw = data['raw_data']  # 提取 23 维原始时序矩阵

        print("\n" + "=" * 55)
        print(f"[*] 实时体检报告: 最新归档 [{filename}]")
        print("=" * 55)

        # 1. 维度校验 (二维连续阵列: N 帧 x 23 通道)
        shape_ok = (raw.ndim == 2 and raw.shape[1] == 23 and raw.shape[0] > 100)
        status_shape = "[✓] 正常" if shape_ok else f"[✗] 异常 (Shape: {raw.shape})"
        print(f"[*] 1. 矩阵拓扑: 连续帧数={raw.shape[0]}, 特征通道={raw.shape[1]} -> {status_shape}")

        # 2. 内存健全性校验
        if np.isnan(raw).any() or np.isinf(raw).any():
            print("[✗] 2. 内存数值: [✗] 致命错误！检测到 NaN/Inf (传感器采样异常)")
        else:
            print("[✓] 2. 内存数值: [✓] 纯净 (无 NaN/Inf)")

        # 3. 严格时序连续性校验 (Ch 20: Timestamp)
        timestamps = raw[:, 20]
        dt_arr = np.diff(timestamps)
        max_dt = np.max(dt_arr) if len(dt_arr) > 0 else 0.0
        # 20Hz 标称 dt=0.05s，大于 0.09s 判定有明显丢帧/卡顿
        is_continuous = (max_dt < 0.09) and not np.any(dt_arr <= 0.0)
        status_time = f"[✓] 严格连续 (Max dt={max_dt:.3f}s)" if is_continuous else f"[✗] 不连续/丢包 (Max dt={max_dt:.3f}s)"
        print(f"[*] 3. 时序连续: {status_time}")

        # 4. 刚体姿态四元数单位模长校验 (Ch 6~9: qw, qx, qy, qz)
        q_norms = np.linalg.norm(raw[:, 6:10], axis=1)
        max_norm_err = np.max(np.abs(q_norms - 1.0))
        status_quat = "[✓] 合法" if max_norm_err < 1e-2 else f"[✗] 畸变 (偏差={max_norm_err:.4e})"
        print(f"[*] 4. 姿态物理: 四元数单位模长 -> {status_quat}")

        # 5. 攻防标签分布 (Ch 21: Label)
        y = raw[:, 21].astype(int)
        counts = np.bincount(y, minlength=3)
        total = len(y)
        print(f"[*] 5. 标签分布 (总样本: {total}):")
        print(f"    - Normal (0) : {counts[0]:<5} ({counts[0]/total*100:.1f}%)")
        print(f"    - Ramp   (1) : {counts[1]:<5} ({counts[1]/total*100:.1f}%)")
        print(f"    - Step   (2) : {counts[2]:<5} ({counts[2]/total*100:.1f}%)")
        print("=" * 55)

    except Exception as e:
        print(f"[✗] 无法读取文件 [{filename}], 可能文件正在写入中: {e}")


def main():
    print("[*] 超轻量实时健康监控引擎启动...")
    print(f"[*] 正在监听目录: [{WATCH_DIR}]")
    print("[*] 等待新的 raw_flight_chunk_*.npz 写入...")

    processed_files = set()

    while True:
        try:
            files = glob.glob(os.path.join(WATCH_DIR, "raw_flight_chunk_*.npz"))
            new_files = [f for f in files if f not in processed_files]

            if new_files:
                new_files.sort(key=os.path.getmtime)
                for f in new_files:
                    # 延时 1 秒确保文件落盘完毕
                    time.sleep(1.0)
                    analyze_chunk(f)
                    processed_files.add(f)

            time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[!] 监控引擎已退出")
            break
        except Exception:
            time.sleep(1.0)


if __name__ == '__main__':
    main()
