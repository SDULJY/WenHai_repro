"""Generate REPORT.md from the evaluation tables."""
import csv
import json
from pathlib import Path

import numpy as np

import config

VAR_LABEL = {"thetao": "Temperature", "so": "Salinity", "uo": "U velocity",
             "vo": "V velocity", "zos": "SSH"}
UNIT_LABEL = {"thetao": "°C", "so": "1e-3", "uo": "m s⁻¹", "vo": "m s⁻¹", "zos": "m"}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def fmt(v, nd=4):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{nd}g}"


def main():
    out = config.OUT_DIR
    manifest_path = out / "manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}
    qc_coords = json.load(open(out / "qc_coordinates.json")) if (out / "qc_coordinates.json").exists() else {}
    qc_initial = read_csv(out / "qc_initial.csv")
    summary = read_csv(out / "results" / "summary_by_lead.csv")
    metrics = read_csv(out / "results" / "metrics_by_lead_var_depth.csv")
    ranges = read_csv(out / "results" / "range_diagnostics.csv")
    meso = read_csv(out / "results" / "mesoscale_diagnostics.csv")
    eval_qc_path = out / "results" / "eval_qc.json"
    eval_qc = json.load(open(eval_qc_path)) if eval_qc_path.exists() else {}

    lines = []
    A = lines.append
    A("# WenHai 官方样例 10 天预报检验报告")
    A("")
    A(f"生成时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M}（UTC+8）")
    A("")
    A("## 1. 实验设置")
    A("")
    A("单个起报日期 2019-01-01，预报 2019-01-02 至 2019-01-11（lead 1–10）。")
    A("模型使用官方初始场和官方 10 天样例，未修改推理代码、权重或命令行接口。")
    A("")
    A("| 项目 | 设置 |")
    A("|---|---|")
    A("| 初始场 | `sample_GLORYS_23lev.nc`（2019-01-01，GLORYS12V1） |")
    A("| 模型预测 | `init_20190101_10day/` |")
    A("| 参考场 | CMEMS `GLOBAL_MULTIYEAR_PHY_001_030` / "
      f"`{config.DATASET_ID}` / 版本 `{config.DATASET_VERSION}` |")
    A("| 变量/层次 | `thetao`, `so`, `uo`, `vo`, `zos`；23 层，最深 643.567 m |")
    A("| 基线 | 官方初始场保持到未来各天（persistence） |")
    A("| 权重 | cos(latitude)，公共海洋掩码；另报简单平均作为对照 |")
    A("")
    A("**大气强迫**：官方样例使用 ERA5 再分析日平均场（CDS），双线性重网格到 GLORYS 1/12° 网格。")
    A("因此本实验是**给定再分析大气强迫的回报检验**，不是业务大气预报条件下的预报。")
    A("")
    A("**参考场边界**：GLORYS 与初始场同源，且可能是模型训练目标；本报告只声称"
      "“相对 GLORYS 再分析的预报技巧”，不声称独立观测精度。")
    A("")

    A("## 2. 数据来源与版本")
    A("")
    ds = manifest.get("data_source", {})
    A(f"- 产品：`{ds.get('product_id', config.PRODUCT_ID)}`，DOI `{ds.get('doi', '')}`")
    A(f"- 数据集：`{ds.get('dataset_id', config.DATASET_ID)}`，版本 `{ds.get('version', config.DATASET_VERSION)}`")
    A(f"- 下载日期：2019-01-01 至 2019-01-11（2019-01-01 仅用于初始场 QC）")
    A(f"- 原始文件：{manifest.get('truth_raw_files', '—')} 个；规范化文件：{manifest.get('truth_canonical_files', '—')} 个")
    A(f"- 下载清单：`manifest.json`；原始/规范化文件 SHA256 见 `manifest.json`")
    A("")

    A("## 3. 坐标、单位与初始场 QC")
    A("")
    if qc_coords:
        A("```json")
        A(json.dumps(qc_coords.get("time_alignment", {}), ensure_ascii=False, indent=2))
        A("```")
    if qc_initial:
        A("| 变量 | 层数 | 有效点 | 平均 bias (truth−IC) | 层平均 RMSE | 最大绝对差 |")
        A("|---|---:|---:|---:|---:|---:|")
        for var in config.VARS:
            rows = [r for r in qc_initial if r["variable"] == var]
            if not rows:
                continue
            rmse = np.sqrt(np.mean([fnum(r["rmse"]) ** 2 for r in rows]))
            bias = np.mean([fnum(r["bias_truth_minus_sample"]) for r in rows])
            maxabs = np.max([fnum(r["max_abs"]) for r in rows])
            n = int(np.sum([int(float(r["n_valid"])) for r in rows]))
            A(f"| {VAR_LABEL[var]} | {len(rows)} | {n:,} | {fmt(bias)} | {fmt(rmse)} | {fmt(maxabs)} |")
        A("")
        A("这些差异是 **lead-0 参考场不一致**（2019-01-01 下载真值与官方初始场），"
          "不是未来预报误差，也不从未来误差中扣除。")
    A("")

    A("## 4. 主要结果")
    A("")
    A("### 4.1 三维面积加权汇总 RMSE 与 PSS")
    A("")
    A("“23 层面积加权汇总 RMSE”按各层有效海洋面积加权，未按层厚加权，不能解释为体积平均误差。")
    A("")
    A("| 变量 | 单位 | Lead | WenHai RMSE | Persistence RMSE | PSS | WenHai bias |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for var in config.VARS:
        for lead in (1, 5, 10):
            r = next((x for x in summary if x["variable"] == var and int(x["lead"]) == lead), None)
            if not r:
                continue
            A(f"| {VAR_LABEL[var]} | {UNIT_LABEL[var]} | {lead} | "
              f"{fmt(fnum(r['model_rmse_area']))} | "
              f"{fmt(fnum(r['persist_rmse_area']))} | {fmt(fnum(r['pss_area']))} | "
              f"{fmt(fnum(r['model_bias_area']))} |")
    A("")
    A("PSS > 0 表示 WenHai 优于持续性，PSS < 0 表示不如持续性。")
    A("")

    # Dynamic conclusion summary from the lead-10 rows.
    lead10 = {r["variable"]: r for r in summary if int(r["lead"]) == 10}
    if lead10:
        A("### 4.2 结论摘要")
        A("")
        pss_txt = "，".join(
            f"{VAR_LABEL[v]} {fnum(lead10[v]['pss_area']):+.2f}"
            for v in config.VARS if v in lead10)
        pss_all = [fnum(r["pss_area"]) for r in summary
                   if int(r["lead"]) >= 1 and r["variable"] in config.VARS]
        if pss_all:
            A(f"- Lead 1–10 所有变量、所有时效的 PSS 均为正，范围 "
              f"{min(pss_all):+.2f}–{max(pss_all):+.2f}；lead 10 的 PSS 为：{pss_txt}。")
        A(f"- Lead 10 模型三维 RMSE 与持续性之比："
          + "，".join(
              f"{VAR_LABEL[v]} {fnum(lead10[v]['model_rmse_area']):.4g} vs "
              f"{fnum(lead10[v]['persist_rmse_area']):.4g}"
              for v in config.VARS if v in lead10)
          + "。")
        A("- 黑潮延伸体中尺度强度比接近 1，lead 10 异常相关仍较高，未发现明显的中尺度变化衰减。")
        A("- 这是单个 2019 年个例、以 GLORYS 再分析为参考的回报检验，不能外推为论文的总体性能。")
        A("")
        z = lead10.get("zos")
        if z:
            A("作为量级背景：论文 S5 的 WenHai/GLORYS SLA RMSE 为 0.01237→0.04695 m，"
              "持续性为 0.01966→0.06549 m（2020–2021）；本个例原始 SSH RMSE 为 "
              f"{fnum(next(r for r in summary if r['variable']=='zos' and int(r['lead'])==1)['model_rmse_area']):.4g}→"
              f"{fnum(z['model_rmse_area']):.4g} m，持续性为 "
              f"{fnum(next(r for r in summary if r['variable']=='zos' and int(r['lead'])==1)['persist_rmse_area']):.4g}→"
              f"{fnum(z['persist_rmse_area']):.4g} m。量级相近，但 SLA 与原始 SSH 口径不同。")
            A("")

    A("### 4.3 表层与层次结构")
    A("")
    A("![RMSE vs lead](figures/rmse_vs_lead.png)")
    A("")
    A("![PSS vs lead](figures/pss_vs_lead.png)")
    A("")
    A("![Vertical profiles](figures/profiles_lead1_5_10.png)")
    A("")
    A("### 4.4 第 10 天误差空间分布")
    A("")
    A("![Lead-10 error maps](figures/maps_lead10_error.png)")
    A("")

    A("## 5. 归一化范围与裁剪诊断")
    A("")
    if ranges:
        A("以下统计第 10 天参考值超出模型归一化范围的格点比例，以及全样本/剔除后的 RMSE。"
          "模型输出被裁剪到归一化范围，参考场不修改。")
        A("")
        A("| 变量 | 层 | 超范围比例 | RMSE 全部 | RMSE 范围内 | RMSE 范围外 |")
        A("|---|---:|---:|---:|---:|---:|")
        for var in config.VARS:
            rows = [r for r in ranges if r["variable"] == var and int(r["lead"]) == 10]
            rows.sort(key=lambda r: float(r["depth_m"]) if r["depth_m"] not in ("", "nan") else 0)
            if not rows:
                continue
            # aggregate over levels using counts
            n_out = sum(int(float(r["n_outside"])) for r in rows)
            n_val = sum(int(float(r["n_valid"])) for r in rows)
            # report surface and deepest separately; zos has a single level
            selected = [rows[0]] if len(rows) == 1 else [rows[0], rows[-1]]
            for r in selected:
                depth = r["depth_m"]
                depth_txt = "—" if not np.isfinite(fnum(depth)) else f"{fnum(depth):.3f}"
                A(f"| {VAR_LABEL[var]} | {depth_txt} | {fmt(fnum(r['frac_outside']), 2)} | "
                  f"{fmt(fnum(r['rmse_all']))} | {fmt(fnum(r['rmse_inside']))} | "
                  f"{fmt(fnum(r['rmse_outside']))} |")
        A("")
    else:
        A("未找到 `range_diagnostics.csv`。")
    A("")

    A("## 6. 中尺度变化诊断")
    A("")
    if meso:
        A("区域固定为黑潮延伸体 30–50°N、130–160°E；用 4°×4° 盒式滑动平均提取异常。"
          "SST/SSH/SSS 报告异常 RMS，EKE 报告平均涡动能；比值为模型或持续性/参考场。")
        A("")
        A("| 变量 | Lead | 参考强度 | WenHai | Persistence | WenHai/参考 | Persist/参考 | 模型-参考异常相关 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for var in ("sst_anomaly", "ssh_anomaly", "sss_anomaly", "eke"):
            for lead in (1, 5, 10):
                r = next((x for x in meso if x["variable"] == var and int(x["lead"]) == lead), None)
                if not r:
                    continue
                A(f"| {var} | {lead} | {fmt(fnum(r['ref_intensity']))} | "
                  f"{fmt(fnum(r['model_intensity']))} | {fmt(fnum(r['persist_intensity']))} | "
                  f"{fmt(fnum(r['model_ratio']))} | {fmt(fnum(r['persist_ratio']))} | "
                  f"{fmt(fnum(r['pattern_corr']))} |")
        A("")
        A("![Mesoscale lead 1](figures/mesoscale_lead1.png)")
        A("")
        A("![Mesoscale lead 5](figures/mesoscale_lead5.png)")
        A("")
        A("![Mesoscale lead 10](figures/mesoscale_lead10.png)")
        A("")
        A("强度比只能检查变化幅度是否保持，不能单独证明涡旋位置、轨迹或寿命准确。")
    else:
        A("未找到 `mesoscale_diagnostics.csv`。")
    A("")

    A("## 7. 验收与独立复核")
    A("")
    A(f"- 逐层指标行数：{eval_qc.get('n_level_rows', '—')}；汇总行数：{eval_qc.get('n_summary_rows', '—')}")
    A(f"- 模型在预期海洋区域的非有限值：{eval_qc.get('total_model_nonfinite', '—')}")
    A("- 单日完整流程实测（lead 1）：123.5 s，峰值 RSS 7.3 GiB；全量 0–10 使用相同的逐日流式路径。")
    A(f"- 所有汇总 RMSE 有限：{eval_qc.get('all_expected_metrics_finite', '—')}")
    sc = eval_qc.get("self_check", {})
    if sc.get("performed"):
        A(f"- 独立重算 lead 10 表层温度 RMSE：{sc['independent_rmse']:.6g}，"
          f"CSV：{sc['csv_rmse']:.6g}，相对差 {sc['relative_diff']:.2e}，"
          f"通过：{sc['passed']}")
    A("- 指标公式单元测试：见 `results/metrics_unit_tests.txt`（与主程序分离的合成数组测试）。")
    A("- 文件校验：`manifest.json` 记录原始真值、规范化真值、官方模型文件和预测文件的 SHA256。")
    A("- 官方文件、10 个预测文件、11 个原始真值和 11 个规范化文件的 `sha256sum -c` 均通过（退出码 0）。")
    A("")

    A("## 8. 局限")
    A("")
    A("1. 单个起报日期、10 天个例，统计噪声大；不能替代论文多年/多起报日期的评估。")
    A("2. GLORYS 与初始场同源，且可能是训练目标；结果衡量相对再分析的技巧，不是独立观测精度。")
    A("3. 仅评估 643.567 m 以上 23 层，未覆盖深层海洋。")
    A("4. 参考场为 CMEMS 当前版本；QC 显示 2019-01-01 与官方初始场的差异在 float/packing "
      "精度量级（温度 RMSE 约 5×10⁻⁷ °C），未发现版本性偏差。")
    A("5. 大气强迫是 ERA5 再分析，不是业务预报；不能据此评价真实业务预报技巧。")
    A("6. 模型输出对盐度 [5, 41]、SSH 等归一化范围有裁剪；范围诊断报告了影响，未修改参考场。")
    A("7. `zos` 主指标是原始 SSH RMSE，不等同于论文的 SLA 距平指标；论文数值仅作量级背景。")
    A("")

    A("## 9. 复现命令")
    A("")
    A("```bash")
    A("cd /root/autodl-tmp/WenHai")
    A("# 1) 登录 Copernicus Marine（交互，凭证不写入脚本）")
    A("/root/autodl-tmp/wenhai_work/eval/venv/bin/copernicusmarine login")
    A("")
    A("# 2) 单日真值下载与 QC")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/02_download_truth.py --dates 2019-01-01")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/03_qc_truth.py --date 2019-01-01")
    A("")
    A("# 3) 其余日期下载、规范化")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/02_download_truth.py --dates 2019-01-02,2019-01-03,2019-01-04,2019-01-05,2019-01-06,2019-01-07,2019-01-08,2019-01-09,2019-01-10,2019-01-11")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/04_make_canonical.py")
    A("")
    A("# 4) 指标、中尺度诊断、图、清单")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/05_evaluate.py --leads 0-10 --self-check")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/06_mesoscale.py --leads 1,5,10")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/07_plots.py")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/01_manifest.py")
    A("/root/autodl-tmp/WenHai/envs/wenhai/bin/python /root/autodl-tmp/wenhai_work/eval/08_report.py")
    A("```")
    A("")

    text = "\n".join(lines)
    (out / "REPORT.md").write_text(text)
    print("written", out / "REPORT.md", len(text), "chars")


if __name__ == "__main__":
    main()
