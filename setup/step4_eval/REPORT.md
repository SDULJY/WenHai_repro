# WenHai 官方样例 10 天预报检验报告

生成时间：2026-11-05 21:16（UTC+8）

## 1. 实验设置

单个起报日期 2019-01-01，预报 2019-01-02 至 2019-01-11（lead 1–10）。
模型使用官方初始场和官方 10 天样例，未修改推理代码、权重或命令行接口。

| 项目 | 设置 |
|---|---|
| 初始场 | `sample_GLORYS_23lev.nc`（2019-01-01，GLORYS12V1） |
| 模型预测 | `init_20190101_10day/` |
| 参考场 | CMEMS `GLOBAL_MULTIYEAR_PHY_001_030` / `cmems_mod_glo_phy_my_0.083deg_P1D-m` / 版本 `202311` |
| 变量/层次 | `thetao`, `so`, `uo`, `vo`, `zos`；23 层，最深 643.567 m |
| 基线 | 官方初始场保持到未来各天（persistence） |
| 权重 | cos(latitude)，公共海洋掩码；另报简单平均作为对照 |

**大气强迫**：官方样例使用 ERA5 再分析日平均场（CDS），双线性重网格到 GLORYS 1/12° 网格。
因此本实验是**给定再分析大气强迫的回报检验**，不是业务大气预报条件下的预报。

**参考场边界**：GLORYS 与初始场同源，且可能是模型训练目标；本报告只声称“相对 GLORYS 再分析的预报技巧”，不声称独立观测精度。

## 2. 数据来源与版本

- 产品：`GLOBAL_MULTIYEAR_PHY_001_030`，DOI `10.48670/moi-00021`
- 数据集：`cmems_mod_glo_phy_my_0.083deg_P1D-m`，版本 `202311`
- 下载日期：2019-01-01 至 2019-01-11（2019-01-01 仅用于初始场 QC）
- 原始文件：11 个；规范化文件：11 个
- 下载清单：`manifest.json`；原始/规范化文件 SHA256 见 `manifest.json`

## 3. 坐标、单位与初始场 QC

```json
{
  "sample_label": "2019-01-01T12:00:00",
  "truth_label": "2019-01-01T00:00:00.000000000",
  "alignment": "calendar date; no timestamp shift"
}
```
| 变量 | 层数 | 有效点 | 平均 bias (truth−IC) | 层平均 RMSE | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| Temperature | 23 | 132,809,550 | 3.651e-09 | 4.941e-07 | 2.377e-06 |
| Salinity | 23 | 132,809,550 | -4.8e-08 | 1.087e-06 | 1.954e-06 |
| U velocity | 23 | 132,787,218 | -7.323e-13 | 3.865e-09 | 1.192e-07 |
| V velocity | 23 | 132,787,219 | -9.519e-13 | 3.237e-09 | 5.96e-08 |
| SSH | 1 | 6,146,048 | 4.175e-12 | 1.716e-08 | 5.96e-08 |

这些差异是 **lead-0 参考场不一致**（2019-01-01 下载真值与官方初始场），不是未来预报误差，也不从未来误差中扣除。

## 4. 主要结果

### 4.1 三维面积加权汇总 RMSE 与 PSS

“23 层面积加权汇总 RMSE”按各层有效海洋面积加权，未按层厚加权，不能解释为体积平均误差。

| 变量 | 单位 | Lead | WenHai RMSE | Persistence RMSE | PSS | WenHai bias |
|---|---|---:|---:|---:|---:|---:|
| Temperature | °C | 1 | 0.08533 | 0.1624 | 0.4746 | 0.003702 |
| Temperature | °C | 5 | 0.2452 | 0.4548 | 0.4609 | 0.01394 |
| Temperature | °C | 10 | 0.4027 | 0.6626 | 0.3923 | 0.02131 |
| Salinity | 1e-3 | 1 | 0.0357 | 0.04538 | 0.2133 | 0.0005085 |
| Salinity | 1e-3 | 5 | 0.07704 | 0.1223 | 0.3702 | 0.002171 |
| Salinity | 1e-3 | 10 | 0.1126 | 0.167 | 0.3255 | 0.003239 |
| U velocity | m s⁻¹ | 1 | 0.02074 | 0.04533 | 0.5424 | -0.0009845 |
| U velocity | m s⁻¹ | 5 | 0.04556 | 0.09186 | 0.504 | -0.003511 |
| U velocity | m s⁻¹ | 10 | 0.07492 | 0.1225 | 0.3884 | -0.004179 |
| V velocity | m s⁻¹ | 1 | 0.02047 | 0.0467 | 0.5616 | 0.0002454 |
| V velocity | m s⁻¹ | 5 | 0.04496 | 0.09837 | 0.5429 | 0.001941 |
| V velocity | m s⁻¹ | 10 | 0.07307 | 0.1267 | 0.4234 | 0.004013 |
| SSH | m | 1 | 0.01564 | 0.02673 | 0.415 | 0.0009961 |
| SSH | m | 5 | 0.02748 | 0.04392 | 0.3743 | 0.002755 |
| SSH | m | 10 | 0.04391 | 0.06425 | 0.3165 | 0.004043 |

PSS > 0 表示 WenHai 优于持续性，PSS < 0 表示不如持续性。

### 4.2 结论摘要

- Lead 1–10 所有变量、所有时效的 PSS 均为正，范围 +0.21–+0.58；lead 10 的 PSS 为：Temperature +0.39，Salinity +0.33，U velocity +0.39，V velocity +0.42，SSH +0.32。
- Lead 10 模型三维 RMSE 与持续性之比：Temperature 0.4027 vs 0.6626，Salinity 0.1126 vs 0.167，U velocity 0.07492 vs 0.1225，V velocity 0.07307 vs 0.1267，SSH 0.04391 vs 0.06425。
- 黑潮延伸体中尺度强度比接近 1，lead 10 异常相关仍较高，未发现明显的中尺度变化衰减。
- 这是单个 2019 年个例、以 GLORYS 再分析为参考的回报检验，不能外推为论文的总体性能。

作为量级背景：论文 S5 的 WenHai/GLORYS SLA RMSE 为 0.01237→0.04695 m，持续性为 0.01966→0.06549 m（2020–2021）；本个例原始 SSH RMSE 为 0.01564→0.04391 m，持续性为 0.02673→0.06425 m。量级相近，但 SLA 与原始 SSH 口径不同。

### 4.3 表层与层次结构

![RMSE vs lead](figures/rmse_vs_lead.png)

![PSS vs lead](figures/pss_vs_lead.png)

![Vertical profiles](figures/profiles_lead1_5_10.png)

### 4.4 第 10 天误差空间分布

![Lead-10 error maps](figures/maps_lead10_error.png)

## 5. 归一化范围与裁剪诊断

以下统计第 10 天参考值超出模型归一化范围的格点比例，以及全样本/剔除后的 RMSE。模型输出被裁剪到归一化范围，参考场不修改。

| 变量 | 层 | 超范围比例 | RMSE 全部 | RMSE 范围内 | RMSE 范围外 |
|---|---:|---:|---:|---:|---:|
| Temperature | 0.494 | 0 | 0.3887 | 0.3887 | — |
| Temperature | 643.567 | 0 | 0.2499 | 0.2499 | — |
| Salinity | 0.494 | 0.00035 | 0.2086 | 0.2048 | 2.44 |
| Salinity | 643.567 | 0 | 0.04104 | 0.04104 | — |
| U velocity | 0.494 | 0 | 0.09258 | 0.09258 | — |
| U velocity | 643.567 | 0 | 0.04229 | 0.04229 | — |
| V velocity | 0.494 | 0 | 0.0909 | 0.0909 | — |
| V velocity | 643.567 | 0 | 0.04247 | 0.04247 | — |
| SSH | — | 0 | 0.04391 | 0.04391 | — |


## 6. 中尺度变化诊断

区域固定为黑潮延伸体 30–50°N、130–160°E；用 4°×4° 盒式滑动平均提取异常。SST/SSH/SSS 报告异常 RMS，EKE 报告平均涡动能；比值为模型或持续性/参考场。

| 变量 | Lead | 参考强度 | WenHai | Persistence | WenHai/参考 | Persist/参考 | 模型-参考异常相关 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sst_anomaly | 1 | 1.337 | 1.32 | 1.325 | 0.9872 | 0.9914 | 0.9955 |
| sst_anomaly | 5 | 1.329 | 1.313 | 1.325 | 0.9879 | 0.9975 | 0.9556 |
| sst_anomaly | 10 | 1.334 | 1.312 | 1.325 | 0.9833 | 0.9933 | 0.8624 |
| ssh_anomaly | 1 | 0.1422 | 0.1419 | 0.1432 | 0.9975 | 1.007 | 0.999 |
| ssh_anomaly | 5 | 0.137 | 0.1391 | 0.1432 | 1.015 | 1.045 | 0.9779 |
| ssh_anomaly | 10 | 0.1371 | 0.1381 | 0.1432 | 1.007 | 1.044 | 0.9101 |
| sss_anomaly | 1 | 0.3448 | 0.3435 | 0.3472 | 0.9963 | 1.007 | 0.9947 |
| sss_anomaly | 5 | 0.3307 | 0.3358 | 0.3472 | 1.015 | 1.05 | 0.959 |
| sss_anomaly | 10 | 0.3127 | 0.3252 | 0.3472 | 1.04 | 1.11 | 0.9048 |
| eke | 1 | 0.05128 | 0.05042 | 0.05225 | 0.9833 | 1.019 | 0.9904 |
| eke | 5 | 0.04774 | 0.04813 | 0.05225 | 1.008 | 1.095 | 0.9296 |
| eke | 10 | 0.04696 | 0.04611 | 0.05225 | 0.9819 | 1.113 | 0.7781 |

![Mesoscale lead 1](figures/mesoscale_lead1.png)

![Mesoscale lead 5](figures/mesoscale_lead5.png)

![Mesoscale lead 10](figures/mesoscale_lead10.png)

强度比只能检查变化幅度是否保持，不能单独证明涡旋位置、轨迹或寿命准确。

## 7. 验收与独立复核

- 逐层指标行数：1023；汇总行数：55
- 模型在预期海洋区域的非有限值：0
- 单日完整流程实测（lead 1）：123.5 s，峰值 RSS 7.3 GiB；全量 0–10 使用相同的逐日流式路径。
- 所有汇总 RMSE 有限：True
- 独立重算 lead 10 表层温度 RMSE：0.388728，CSV：0.388728，相对差 0.00e+00，通过：True
- 指标公式单元测试：见 `results/metrics_unit_tests.txt`（与主程序分离的合成数组测试）。
- 文件校验：`manifest.json` 记录原始真值、规范化真值、官方模型文件和预测文件的 SHA256。
- 官方文件、10 个预测文件、11 个原始真值和 11 个规范化文件的 `sha256sum -c` 均通过（退出码 0）。

## 8. 局限

1. 单个起报日期、10 天个例，统计噪声大；不能替代论文多年/多起报日期的评估。
2. GLORYS 与初始场同源，且可能是训练目标；结果衡量相对再分析的技巧，不是独立观测精度。
3. 仅评估 643.567 m 以上 23 层，未覆盖深层海洋。
4. 参考场为 CMEMS 当前版本；QC 显示 2019-01-01 与官方初始场的差异在 float/packing 精度量级（温度 RMSE 约 5×10⁻⁷ °C），未发现版本性偏差。
5. 大气强迫是 ERA5 再分析，不是业务预报；不能据此评价真实业务预报技巧。
6. 模型输出对盐度 [5, 41]、SSH 等归一化范围有裁剪；范围诊断报告了影响，未修改参考场。
7. `zos` 主指标是原始 SSH RMSE，不等同于论文的 SLA 距平指标；论文数值仅作量级背景。

## 9. 复现命令

```bash
cd /root/autodl-tmp/WenHai
# 1) 登录 Copernicus Marine（交互，凭证不写入脚本）
/root/autodl-tmp/wenhai_work/eval/venv/bin/copernicusmarine login

# 2) 单日真值下载与 QC
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/02_download_truth.py --dates 2019-01-01
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/03_qc_truth.py --date 2019-01-01

# 3) 其余日期下载、规范化
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/02_download_truth.py --dates 2019-01-02,2019-01-03,2019-01-04,2019-01-05,2019-01-06,2019-01-07,2019-01-08,2019-01-09,2019-01-10,2019-01-11
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/04_make_canonical.py

# 4) 指标、中尺度诊断、图、清单
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/05_evaluate.py --leads 0-10 --self-check
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/06_mesoscale.py --leads 1,5,10
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/07_plots.py
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/01_manifest.py
/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/08_report.py
```
