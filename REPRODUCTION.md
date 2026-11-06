# WenHai 复现记录

本仓库在官方 [Cuiyingzhe/WenHai](https://github.com/Cuiyingzhe/WenHai) 推理代码的基础上，复现官方 2019-01-01 样例的 **1 天和 10 天预报**，并以 **GLORYS12V1 再分析**为参考，检验模型相对持续性预报的技巧。官方 `inference.py`、模型权重和命令行接口均未修改。

## 仓库内容

| 路径 | 内容 |
|---|---|
| `inference.py`、`README.md` | 官方代码与说明（上游） |
| `setup/step2_1day/` | 单日推理记录、校验与 SST/SSH 图 |
| `setup/step3_10day/` | 10 天推理记录、首日一致性、校验与图 |
| `setup/step4_eval/` | GLORYS 真值检验：报告、manifest、QC、CSV、图 |
| `eval/` | 真值下载、QC、指标、中尺度诊断和绘图脚本 |

不包含：模型权重、官方样例数据、环境包、预报 NetCDF、21 GB 真值数据以及大型派生场（`maps_lead10_diff.nc`、`mesoscale_fields.npz`）。这些文件均被 `.gitignore` 排除，可按下方步骤重新生成。

## 数据与模型

- 官方九个文件（模型、样例、归一化参数、掩码、环境包）：[官方下载目录](https://drive.google.com/drive/folders/1YqxIg23Glmb80A4FVG2Ee6_8T2cLXBTH)，放到仓库根目录。
- 真值：CMEMS `GLOBAL_MULTIYEAR_PHY_001_030`（GLORYS12V1，DOI [10.48670/moi-00021](https://doi.org/10.48670/moi-00021)），日平均数据集 `cmems_mod_glo_phy_my_0.083deg_P1D-m`，版本 `202311`，日期 2019-01-01 至 2019-01-11。
- 大气强迫：官方样例中的 ERA5 再分析日平均场（CDS），已重网格到 1/12° 海洋网格；因此这是**给定再分析大气强迫的回报实验**。

## 环境

- 模型环境：Python 3.10.14、NumPy 1.26.4、xarray 2024.7.0、MetPy 1.6.2、AeroBulk 0.4.0、ONNX Runtime 1.18.1（CUDAExecutionProvider）。
- 评估下载环境：独立 venv 中的 `copernicusmarine 2.5.1`。
- 单卡 RTX 4090 24 GB 可运行官方模型；10 天推理 GPU 峰值约 23.5 GB。

## 复现步骤

```bash
cd /root/autodl-tmp/WenHai

# 1) 单日与 10 天推理（官方样例）
source envs/wenhai/bin/activate
python inference.py --forcing_path sample_ERA5_1day.nc \
  --init_path sample_GLORYS_23lev.nc --output_path ./init_20190101_1day/
python inference.py --forcing_path sample_ERA5_d0.083.nc \
  --init_path sample_GLORYS_23lev.nc --output_path ./init_20190101_10day/

# 2) 真值下载与检验（需 Copernicus Marine 免费账号）
/root/autodl-tmp/wenhai_work/eval/venv/bin/copernicusmarine login
python eval/02_download_truth.py --dates 2019-01-01
python eval/03_qc_truth.py --date 2019-01-01
python eval/02_download_truth.py --dates 2019-01-02,2019-01-03,2019-01-04,2019-01-05,2019-01-06,2019-01-07,2019-01-08,2019-01-09,2019-01-10,2019-01-11
python eval/04_make_canonical.py
python eval/05_evaluate.py --leads 0-10 --self-check
python eval/06_mesoscale.py --leads 1,5,10
python eval/07_plots.py
python eval/01_manifest.py
python eval/08_report.py
```

`eval/config.py` 中保留了原始机器的绝对路径；在其他机器上运行时需调整 `PROJECT`、`TRUTH_ROOT` 和 `CMEMS_CLI`。详细步骤见 [`eval/README.md`](eval/README.md)。

## 关键结果

- 2019-01-01 下载真值与官方初始场几乎完全一致：温度 RMSE `4.9×10⁻⁷ °C`，SSH RMSE `1.7×10⁻⁸ m`，掩码 Jaccard = 1.0。
- Lead 1–10 所有变量、所有时效的持续性技巧评分 PSS 均为正，范围 **+0.21 至 +0.58**。
- Lead 10 三维面积加权 RMSE（模型 vs 持续性）：温度 `0.403 vs 0.663 °C`；盐度 `0.113 vs 0.167`；U 流速 `0.075 vs 0.123 m s⁻¹`；V 流速 `0.073 vs 0.127 m s⁻¹`；SSH `0.0439 vs 0.0643 m`。
- 黑潮延伸体 4°×4° 异常诊断：lead 10 模型/参考强度比 SST `0.98`、SSH `1.01`、SSS `1.04`、EKE `0.98`，未发现明显的中尺度变化衰减。

完整方法、QC、图表和局限见 [`setup/step4_eval/REPORT.md`](setup/step4_eval/REPORT.md)，来源与校验值见 [`setup/step4_eval/manifest.json`](setup/step4_eval/manifest.json)。

## 说明与边界

1. 这是**单个 2019 年 10 天个例**，不能替代论文多年/多起报日期的统计评估。
2. GLORYS 与初始场同源，且可能是模型训练目标；结果衡量的是相对再分析的预报技巧，不是独立观测精度。
3. 评估仅覆盖 643.567 m 以上 23 层；`zos` 指标是原始 SSH，不等同于论文的 SLA 距平指标。
4. 官方代码和模型来自 [Cuiyingzhe/WenHai](https://github.com/Cuiyingzhe/WenHai)；本仓库的 `setup/`、`eval/` 和 `REPRODUCTION.md` 为复现补充。
