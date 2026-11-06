# WenHai 第二步：官方样例单日推理

执行时间：2026-11-05 11:37–11:39（UTC+8）。使用官方样例和官方 `inference.py`，未修改推理逻辑、模型或命令行接口。单日运行成功，10 天运行尚未执行。

## 运行命令

```bash
cd /root/autodl-tmp/WenHai

# 从 10 天驱动中提取第一个时次
envs/wenhai/bin/python -I /root/autodl-tmp/wenhai_work/make_1day_forcing.py

CUDA_VISIBLE_DEVICES=0 envs/wenhai/bin/python -I inference.py \
  --forcing_path sample_ERA5_1day.nc \
  --init_path sample_GLORYS_23lev.nc \
  --output_path ./init_20190101_1day/
```

实际运行外层还调用了统计启动器 `/root/autodl-tmp/wenhai_work/run_inference.py`，用于记录耗时、峰值显存和进程内存；它不改变推理命令。

## 输入检查

- 海洋初始场 `sample_GLORYS_23lev.nc`：`uo`、`vo`、`thetao`、`so` 为 `(1, 23, 2041, 4320)`，`zos` 为 `(1, 2041, 4320)`；纬度 -80→90、经度 -180→179.9167，均递增；时间 2019-01-01 12:00。
- 大气驱动 `sample_ERA5_d0.083.nc`：8 个必需变量均为 `(10, 2041, 4320)`，纬度/经度与海洋场一致；时间 2019-01-01 11:00 至 2019-01-10 11:00。
- 单位与脚本约定一致：`ssr`/`strd` 为 J m⁻²，`mtpr` 为 kg m⁻² s⁻¹；脚本内除以 3600 和 1000，生成单日文件时未做任何预转换。
- 单日文件 `sample_ERA5_1day.nc`（211,928,225 字节，sha256 `34696db49ce3d7394ca57480b236d222c29771ea0646eaa93a9512a7c61adf07`）保存第一个时次；8 个变量与原始文件第一时次逐元素完全相等。
- 通量、海洋通道顺序（uo 0–22、vo 23–45、thetao 46–68、so 69–91、zos 92）与 `mask_GLORYS.nc` 的 93 个通道一致。

## 结果

输出：`init_20190101_1day/fcst20190102/fcst20190102_lead1_byWenHai.nc`

- 时间 2019-01-02，共 1 个文件。
- 变量 `thetao`、`so`、`uo`、`vo` 为 `(1, 23, 2041, 4320)`，`zos` 为 `(1, 2041, 4320)`，均为 float32。
- 文件大小 3,567,409,064 字节；sha256 `d0c65ea0a7bbf5fbec2792d00c89242ea9779712c7a4dcb77df74063d84daacd`。
- 维度坐标与初始场、掩码逐值一致。

## 资源消耗

| 指标 | 数值 |
|---|---|
| 退出码 | 0 |
| 墙钟耗时 | 105.1 s |
| GPU 峰值显存（RTX 4090 24 GB） | 20,706 MiB / 24,564 MiB |
| 主进程峰值 RSS（VmHWM） | 17.49 GiB |
| 进程树 RSS 采样和峰值 | 103.87 GiB（含 fork 共享页的重复计数，非实际物理内存） |

运行环境：Python 3.10.14、NumPy 1.26.4、xarray 2024.7.0、pandas 2.2.2、MetPy 1.6.2、AeroBulk 0.4.0、ONNX Runtime 1.18.1（CUDAExecutionProvider）、Matplotlib 3.9.2。GPU 为 RTX 4090 24 GB，驱动 550.163.01。

单卡显存余量约 3.8 GiB，本次可运行。10 天任务按日循环，模型与输入形状不变，预期峰值相同；尚未实测。

## 数值检查

- 所有变量在陆地格点均为 NaN（`land_nonnan = 0`），海洋格点全部有限（`ocean_nonfinite = 0`）。
- 归一化边界饱和极少：`thetao` 1 个格点、`so` 约 0.008% 格点触及范围下限（初始场存在低于归一化下限的河口淡水值，官方脚本的 `clip(0,1)` 行为，非推理异常）；`uo`、`vo`、`zos` 无饱和。
- 精确零值：`uo` 1.66%、`vo` 1.64%、`thetao` 0.009%、`so` 0%、`zos` 0.12%。逐层零值比例稳定（速度 0.8–2.8%），来自 float16 归一化量化的近零值，未发现成片全零区域。
- 输出分布与初始场接近：`thetao` 均值 11.387 / 11.384 °C，`so` 均值 34.527 / 34.526，`zos` 与初始场差 RMSE 0.022 m、MAE 0.009 m；速度差 RMSE 约 0.036–0.038 m s⁻¹。
- 极值位置合理：`uo` 极小值 -1.94 m s⁻¹ 在东海表层，极大值 2.06 m s⁻¹ 在厄加勒斯流 15.8 m；`thetao` 极大值 35.0 °C 在卡奔塔利亚湾浅水；`zos` 极值主要继承 GLORYS 初始场的大尺度分布。
- 最大 `zos` 变化 0.547 m 位于北海东南部（54.3°N, 8.5°E，德国湾附近），超过 0.3 m 的格点仅 4,363 个（0.07%）。
- 图中 SST 纬向梯度、陆地掩码与 SSH 大尺度分布连续；南大洋 SSH 负值带来自 GLORYS 初始场。

详细数据见同目录 `validation.json`、`diagnostics.json`、`resource.json` 和 `day1_sst_ssh.png`。检查脚本位于 `/root/autodl-tmp/wenhai_work/`（`inspect_inputs.py`、`verify_1day_forcing.py`、`validate_output.py`、`diagnose_day1.py`、`plot_day1.py`）。

## 下一步

执行 10 天样例推理，并对比两次运行第一天输出的一致性。已于 2026-11-05 完成，记录见 `../step3_10day/README.md`。
