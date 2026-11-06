# WenHai 第三步：官方样例 10 天推理与首日一致性

执行时间：2026-11-05 13:12–13:21（UTC+8）。使用官方 10 天大气驱动和同一初始场，未修改 `inference.py`、模型或命令行接口。

## 运行命令

```bash
cd /root/autodl-tmp/WenHai

CUDA_VISIBLE_DEVICES=0 envs/wenhai/bin/python -I inference.py \
  --forcing_path sample_ERA5_d0.083.nc \
  --init_path sample_GLORYS_23lev.nc \
  --output_path ./init_20190101_10day/
```

实际运行外层调用了统计启动器 `/root/autodl-tmp/wenhai_work/run_inference.py`，仅记录耗时、显存和内存，不改变推理命令。

## 输出

`init_20190101_10day/` 下共 10 个文件，对应 2019-01-02 至 2019-01-11：

| 文件 | 大小（字节） |
|---|---|
| `fcst20190102/fcst20190102_lead1_byWenHai.nc` | 3,567,409,064 |
| `fcst20190103/fcst20190103_lead2_byWenHai.nc` | 3,567,409,064 |
| `fcst20190104/fcst20190104_lead3_byWenHai.nc` | 3,567,409,064 |
| `fcst20190105/fcst20190105_lead4_byWenHai.nc` | 3,567,409,064 |
| `fcst20190106/fcst20190106_lead5_byWenHai.nc` | 3,567,409,064 |
| `fcst20190107/fcst20190107_lead6_byWenHai.nc` | 3,567,409,064 |
| `fcst20190108/fcst20190108_lead7_byWenHai.nc` | 3,567,409,064 |
| `fcst20190109/fcst20190109_lead8_byWenHai.nc` | 3,567,409,064 |
| `fcst20190110/fcst20190110_lead9_byWenHai.nc` | 3,567,409,064 |
| `fcst20190111/fcst20190111_lead10_byWenHai.nc` | 3,567,409,064 |

合计 35,674,090,640 字节（约 33.2 GiB）。全部文件校验值见 `SHA256SUMS`。

每个文件包含 `thetao`、`so`、`uo`、`vo`（`(1, 23, 2041, 4320)`）和 `zos`（`(1, 2041, 4320)`），float32，维度坐标与初始场、掩码逐值一致。

## 资源消耗

| 指标 | 数值 |
|---|---|
| 退出码 | 0 |
| 墙钟耗时 | 527.0 s（约 8 分 47 秒） |
| GPU 峰值显存（RTX 4090 24 GB） | 23,496 MiB / 24,564 MiB（约 95.7%） |
| 主进程峰值 RSS（VmHWM） | 20.11 GiB |
| 进程树 RSS 采样和峰值 | 183.66 GiB（含 fork 共享页重复计数，非实际物理内存） |

GPU 峰值比单日运行的 20,706 MiB 高约 2.8 GiB，推测为逐日循环中 CUDA 分配器保留显存所致。本次运行成功，但距上限仅约 1.0 GiB；重跑时需确保 GPU 0 无其他进程占用。10 天任务按日循环，模型和输入形状不变。

运行环境与第二步相同：Python 3.10.14、NumPy 1.26.4、xarray 2024.7.0、pandas 2.2.2、MetPy 1.6.2、AeroBulk 0.4.0、ONNX Runtime 1.18.1（CUDAExecutionProvider）；GPU 为 RTX 4090 24 GB，驱动 550.163.01。

## 首日一致性

对比 `init_20190101_1day/fcst20190102/...lead1...nc` 与 `init_20190101_10day/fcst20190102/...lead1...nc`：

- 五个变量全部逐元素相等（`pairwise_equal = true`），最大绝对差 0.0，NaN 位置完全一致。
- 时间均为 2019-01-02，`depth`、`latitude`、`longitude` 坐标逐值相等。
- 说明同一初始场和同一首日驱动下，两次运行的数值结果完全可复现，差异为零（强于浮点容差要求）。

详细结果见 `compare_first_day.json`。

## 逐日校验

10 个文件均满足：

- 陆地格点全部为 NaN（`land_nonnan = 0`），海洋格点全部有限（`ocean_nonfinite = 0`）。
- 无异常全零区域；精确零值比例与单日运行一致：`uo` 1.58–1.67%、`vo` 1.62–1.65%、`thetao` 约 0.009%、`so` 0、`zos` 约 0.12%，来自 float16 归一化量化。
- 归一化边界饱和未扩散：`thetao` 触及下限的比例从约 0 增至 1.2×10⁻⁶（约 160 个格点）；`so` 下限比例 3.3×10⁻⁵–8.4×10⁻⁵，上限约 5×10⁻⁶；`uo`、`vo`、`zos` 无饱和。
- 量值范围稳定：`thetao` 均值 11.387→11.424 °C，范围 [-3.0, 35.0→35.531] °C；`so` 均值 34.527→34.530；`zos` 均值约 -0.138→-0.137 m，极值 -1.976–1.686 m；流速范围约 ±2 m s⁻¹。
- 逐日变化平滑：SST 相邻日 MAE 0.074–0.081 °C、最大绝对差 2.8–4.5 °C；SSH 相邻日 MAE 0.0066–0.0080 m、最大绝对差 0.27–0.52 m。

首日与第十日的 SST/SSH 图见 `day1_day10_sst_ssh.png`，两日使用同一色标。大尺度分布连续一致，未出现漂移型伪影或成片异常。

详细逐日指标见 `validation.json`。

## 范围说明

本步骤只验证官方样例的推理流程和 10 天递推稳定性，未使用 GLORYS 真值计算 RMSE、ACC 等论文指标，也未从头训练或替换输入数据。

检查脚本位于 `/root/autodl-tmp/wenhai_work/`：`run_inference.py`、`compare_first_day.py`、`validate_10day.py`、`plot_day1_day10.py`。
