"""Figures for the WenHai vs GLORYS evaluation."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import config

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
LAND = "#e1e0d9"
MODEL_COLOR = "#2a78d6"
PERSIST_COLOR = "#eb6834"
LEAD_COLORS = {1: "#2a78d6", 5: "#eb6834", 10: "#1baf7a"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")


def plot_rmse(summary, out):
    vars_ = ["thetao", "so", "uo", "vo", "zos"]
    labels = {"thetao": "Temperature", "so": "Salinity", "uo": "U velocity",
              "vo": "V velocity", "zos": "SSH"}
    units = config.UNITS
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURFACE,
                             constrained_layout=True)
    for ax, var in zip(axes.ravel(), vars_):
        rows = sorted([r for r in summary if r["variable"] == var],
                      key=lambda r: int(r["lead"]))
        lead = np.array([int(r["lead"]) for r in rows])
        m = np.array([fnum(r["model_rmse_area"]) for r in rows])
        p = np.array([fnum(r["persist_rmse_area"]) for r in rows])
        ax.plot(lead, m, "o-", color=MODEL_COLOR, label="WenHai", lw=2, ms=4)
        ax.plot(lead, p, "s--", color=PERSIST_COLOR, label="Persistence", lw=2, ms=4)
        ax.axvline(0.5, color="#c3c2b7", lw=1)
        ax.set_title(f"{labels[var]} ({units[var]})", loc="left", color=INK)
        ax.set_xlabel("Lead (days)", color=MUTED)
        ax.set_ylabel("Area-weighted RMSE", color=MUTED)
        ax.grid(color="#e1e0d9", lw=0.6)
        style_axes(ax)
        if var == vars_[0]:
            ax.legend(frameon=False)
        # annotate lead-0 as initial/reference
        if lead.size and lead[0] == 0:
            ax.annotate("lead 0:\ninitial/reference", xy=(0, m[0]),
                        xytext=(0.8, m[0]), fontsize=8, color=MUTED,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axes.ravel()[-1].axis("off")
    fig.suptitle("WenHai vs persistence: RMSE by lead (lead 0 = IC/reference difference)",
                 color=INK, x=0.02, ha="left", fontsize=13)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_pss(summary, out):
    vars_ = ["thetao", "so", "uo", "vo", "zos"]
    labels = {"thetao": "Temperature", "so": "Salinity", "uo": "U velocity",
              "vo": "V velocity", "zos": "SSH"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURFACE,
                             constrained_layout=True)
    for ax, var in zip(axes.ravel(), vars_):
        rows = sorted([r for r in summary if r["variable"] == var
                       and int(r["lead"]) >= 1], key=lambda r: int(r["lead"]))
        lead = np.array([int(r["lead"]) for r in rows])
        pss = np.array([fnum(r["pss_area"]) for r in rows])
        ax.axhline(0, color="#898781", lw=1)
        ax.plot(lead, pss, "o-", color=MODEL_COLOR, lw=2, ms=5)
        ax.set_title(f"{labels[var]}", loc="left", color=INK)
        ax.set_xlabel("Lead (days)", color=MUTED)
        ax.set_ylabel("PSS = 1 - RMSE$_{WenHai}$/RMSE$_{persistence}$", color=MUTED)
        ax.grid(color="#e1e0d9", lw=0.6)
        style_axes(ax)
        if lead.size:
            ax.text(0.98, 0.06, f"lead 10: {pss[-1]:+.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color=MUTED,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85))
    axes.ravel()[-1].axis("off")
    fig.suptitle("Persistence skill score (positive = WenHai better)",
                 color=INK, x=0.02, ha="left", fontsize=13)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_profiles(metrics, out):
    vars_ = ["thetao", "so", "uo", "vo"]
    labels = {"thetao": "Temperature (°C)", "so": "Salinity (1e-3)",
              "uo": "U velocity (m s$^{-1}$)", "vo": "V velocity (m s$^{-1}$)"}
    leads = [1, 5, 10]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor=SURFACE,
                             constrained_layout=True)
    for ax, var in zip(axes.ravel(), vars_):
        for lead in leads:
            rows = [r for r in metrics if r["variable"] == var
                    and int(r["lead"]) == lead]
            rows.sort(key=lambda r: float(r["depth_m"]))
            z = np.array([fnum(r["depth_m"]) for r in rows])
            m = np.array([fnum(r["model_rmse_area"]) for r in rows])
            p = np.array([fnum(r["persist_rmse_area"]) for r in rows])
            c = LEAD_COLORS[lead]
            ax.plot(m, z, "-", color=c, lw=2, label=f"WenHai L{lead}")
            ax.plot(p, z, "--", color=c, lw=1.5, label=f"Persist L{lead}")
        ax.invert_yaxis()
        ax.set_xlabel("Area-weighted RMSE", color=MUTED)
        ax.set_ylabel("Depth (m)", color=MUTED)
        ax.set_title(labels[var], loc="left", color=INK)
        ax.grid(color="#e1e0d9", lw=0.6)
        style_axes(ax)
    handles, labels_leg = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=6,
               frameon=False, fontsize=9)
    fig.suptitle("Vertical error profiles at leads 1, 5, 10",
                 color=INK, x=0.02, ha="left", fontsize=13)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_maps(path, out):
    with xr.open_dataset(path) as ds:
        lat = ds.latitude.values
        lon = ds.longitude.values
        names = list(ds.data_vars)
        ncol = 2
        nrow = int(np.ceil(len(names) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4.0 * nrow),
                                 facecolor=SURFACE, constrained_layout=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, name in zip(axes, names):
            field = ds[name].values
            finite = np.isfinite(field)
            lim = np.nanpercentile(np.abs(field[finite]), 99.5) if finite.any() else 1.0
            lim = max(lim, 1e-6)
            im = ax.pcolormesh(lon[::3], lat[::3], field[::3, ::3], cmap="RdBu_r",
                               vmin=-lim, vmax=lim, shading="auto", rasterized=True)
            ax.set_facecolor(LAND)
            ax.set_title(name, loc="left", color=INK, fontsize=10)
            ax.set_xlim(-180, 180)
            ax.set_ylim(-80, 90)
            ax.set_xlabel("Longitude", color=MUTED)
            ax.set_ylabel("Latitude", color=MUTED)
            style_axes(ax)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.03, fraction=0.05)
            cb.ax.tick_params(colors=MUTED)
        for ax in axes[len(names):]:
            ax.axis("off")
    fig.suptitle("WenHai - GLORYS at lead 10", color=INK, x=0.02, ha="left", fontsize=13)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_mesoscale(npz_path, out_dir, leads):
    data = np.load(npz_path)
    lon = data["longitude"]
    lat = data["latitude"]
    for lead in leads:
        key = f"lead{lead}_"
        if key + "sst_anom_ref" not in data:
            continue
        sst_ref = data[key + "sst_anom_ref"]
        sst_mod = data[key + "sst_anom_model"]
        sst_per = data[key + "sst_anom_persist"]
        ssh_ref = data[key + "ssh_anom_ref"]
        ssh_mod = data[key + "ssh_anom_model"]
        ssh_per = data[key + "ssh_anom_persist"]
        sss_ref = data[key + "sss_anom_ref"]
        sss_mod = data[key + "sss_anom_model"]
        sss_per = data[key + "sss_anom_persist"]
        eke_ref = data[key + "eke_ref"]
        eke_mod = data[key + "eke_model"]
        eke_per = data[key + "eke_persist"]
        sst_err = data[key + "sst_error"]
        ssh_err = data[key + "ssh_error"]
        sss_err = data[key + "sss_error"]
        eke_err = eke_mod - eke_ref

        rows = [
            ("SST anomaly (°C)", sst_ref, sst_mod, sst_per, sst_err, "div"),
            ("SSH anomaly (m)", ssh_ref, ssh_mod, ssh_per, ssh_err, "div"),
            ("SSS anomaly (1e-3)", sss_ref, sss_mod, sss_per, sss_err, "div"),
            ("EKE (m$^2$ s$^{-2}$)", eke_ref, eke_mod, eke_per, eke_err, "seq"),
        ]
        fig, axes = plt.subplots(4, 4, figsize=(17, 14), facecolor=SURFACE,
                                 constrained_layout=True)
        for i, (title, ref, mod, per, err, kind) in enumerate(rows):
            if kind == "div":
                lim = np.nanpercentile(np.abs(np.concatenate(
                    [ref.ravel(), mod.ravel(), per.ravel()])), 99.0)
                lim = max(lim, 1e-6)
                kw = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
                elim = max(np.nanpercentile(np.abs(err), 99.0), 1e-6)
                ekw = dict(cmap="RdBu_r", vmin=-elim, vmax=elim)
            else:
                vmax = np.nanpercentile(np.concatenate([ref.ravel(), mod.ravel(), per.ravel()]), 99.5)
                kw = dict(cmap="Oranges", vmin=0, vmax=max(vmax, 1e-12))
                emax = max(np.nanpercentile(np.abs(err), 99.5), 1e-12)
                ekw = dict(cmap="RdBu_r", vmin=-emax, vmax=emax)
            panels = [(ref, f"{title} ref", kw), (mod, f"{title} WenHai", kw),
                      (per, f"{title} persistence", kw), (err, "WenHai - ref", ekw)]
            for j, (field, subtitle, ckw) in enumerate(panels):
                ax = axes[i, j]
                im = ax.pcolormesh(lon, lat, field, shading="auto", rasterized=True, **ckw)
                ax.set_facecolor(LAND)
                ax.set_title(subtitle, loc="left", fontsize=9, color=INK)
                ax.set_xlim(lon[0], lon[-1])
                ax.set_ylim(lat[0], lat[-1])
                ax.tick_params(colors=MUTED, labelsize=7)
                for spine in ax.spines.values():
                    spine.set_color("#c3c2b7")
                cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.03, fraction=0.05)
                cb.ax.tick_params(colors=MUTED, labelsize=7)
        fig.suptitle(f"Kuroshio Extension mesoscale diagnostics, lead {lead}",
                     color=INK, x=0.02, ha="left", fontsize=13)
        fig.savefig(out_dir / f"mesoscale_lead{lead}.png", dpi=180, facecolor=SURFACE)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    ap.add_argument("--meso-leads", default="1,5,10")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    result_dir = out_dir / "results"
    summary = read_csv(result_dir / "summary_by_lead.csv")
    metrics = read_csv(result_dir / "metrics_by_lead_var_depth.csv")

    plot_rmse(summary, fig_dir / "rmse_vs_lead.png")
    plot_pss(summary, fig_dir / "pss_vs_lead.png")
    plot_profiles(metrics, fig_dir / "profiles_lead1_5_10.png")
    map_path = result_dir / "maps_lead10_diff.nc"
    if map_path.exists():
        plot_maps(map_path, fig_dir / "maps_lead10_error.png")
    npz_path = result_dir / "mesoscale_fields.npz"
    if npz_path.exists():
        plot_mesoscale(npz_path, fig_dir,
                       [int(s) for s in args.meso_leads.split(",")])
    print(json.dumps({p.name: p.stat().st_size for p in sorted(fig_dir.glob("*.png"))}, indent=2))


if __name__ == "__main__":
    main()
