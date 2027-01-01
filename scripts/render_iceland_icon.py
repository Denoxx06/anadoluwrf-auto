#!/usr/bin/env python3
import os
import glob
import json
import shutil
from datetime import datetime
import numpy as np
import netCDF4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

WRF_RUN_DIR = os.environ.get("WRF_RUN_DIR", os.path.expanduser("~/wrf_bin/WRF/run"))
SITE_DIR = os.path.join(os.getcwd(), "site")
DATA_ROOT = os.path.join(SITE_DIR, "iceland_data")
MAX_RUNS = 6

CITIES = [
    ("Reykjavík", 64.1466, -21.9426, True),
    ("Akureyri", 65.6885, -18.1262, False),
    ("Keflavík", 64.0049, -22.5624, False),
    ("Selfoss", 63.9331, -20.9971, False),
    ("Ísafjörður", 66.0749, -23.1350, False),
    ("Egilsstaðir", 65.2669, -14.3948, False),
    ("Höfn", 64.2539, -15.2121, False),
    ("Vík", 63.4186, -19.0060, False),
    ("Borgarnes", 64.5383, -21.9206, False),
    ("Húsavík", 66.0449, -17.3389, False),
]

RADAR_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
RADAR_COLORS = [
    "#38bdf8", "#0ea5e9", "#0284c7", "#10b981", "#3ec146", "#a3cf28",
    "#facc15", "#f97316", "#ea580c", "#dc2626", "#be123c", "#9333ea",
]
RADAR_CMAP = ListedColormap(RADAR_COLORS)
RADAR_CMAP.set_over("#7e22ce")
RADAR_NORM = BoundaryNorm(RADAR_LEVELS, len(RADAR_COLORS))

SGWX_LEVELS = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
SGWX_COLORS = [
    "#86efac", "#22c55e", "#15803d",
    "#fdba74", "#f97316", "#c2410c",
    "#93c5fd", "#3b82f6", "#1d4ed8",
]
SGWX_CMAP = ListedColormap(SGWX_COLORS)
SGWX_NORM = BoundaryNorm(SGWX_LEVELS, len(SGWX_COLORS))


def parse_wrf_time(path):
    ts = os.path.basename(path).replace("wrfout_d01_", "")
    return datetime.strptime(ts, "%Y-%m-%d_%H:%M:%S")


def setup_clean_map(lon, lat, landmask, main_title, sub_title):
    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=130, facecolor="#ffffff")
    ax.set_facecolor("#eef4fa")

    ax.contourf(lon, lat, landmask, levels=[0.5, 1.5], colors=["#f8fafc"], zorder=1)
    ax.contour(lon, lat, landmask, levels=[0.5], colors=["#475569"], linewidths=0.85, zorder=5)

    ax.grid(True, linestyle="--", linewidth=0.55, color="#cbd5e1", alpha=0.8, zorder=4)
    ax.set_xlim(float(np.min(lon)), float(np.max(lon)))
    ax.set_ylim(float(np.min(lat)), float(np.max(lat)))
    ax.set_xlabel("Boylam (°B)", fontsize=10, color="#1e293b", labelpad=6)
    ax.set_ylabel("Enlem (°K)", fontsize=10, color="#1e293b", labelpad=6)
    ax.tick_params(colors="#334155", labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.9)

    for name, clat, clon, is_main in CITIES:
        if is_main:
            ax.plot(clon, clat, "o", color="#e11d48", markeredgecolor="#ffffff",
                    markeredgewidth=1.4, markersize=6.5, zorder=8)
            ax.text(clon + 0.16, clat + 0.06, name, fontsize=9.5, fontweight="bold",
                    color="#0f172a", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff",
                              edgecolor="#881337", linewidth=1.2, alpha=0.95))
        else:
            ax.plot(clon, clat, "o", color="#0f172a", markeredgecolor="#ffffff",
                    markeredgewidth=0.9, markersize=3.8, zorder=7)
            ax.text(clon + 0.12, clat + 0.04, name, fontsize=8.0, color="#1e293b", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff",
                              edgecolor="#cbd5e1", linewidth=0.6, alpha=0.85))

    fig.suptitle(main_title, color="#0f172a", fontsize=14.5, fontweight="bold", y=0.965)
    ax.set_title(sub_title, color="#334155", fontsize=10.5, pad=10)
    return fig, ax


def classify_sgwx(precip_hr, snow_hr, t2_c):
    code = np.zeros_like(precip_hr, dtype=np.float32)
    wet = precip_hr >= 0.1
    if not np.any(wet):
        return code

    intensity = np.zeros_like(precip_hr, dtype=np.int8)
    intensity[precip_hr >= 1.0] = 1
    intensity[precip_hr >= 4.0] = 2

    snow_ratio = np.where(precip_hr > 0.05, snow_hr / np.maximum(precip_hr, 1e-5), 0.0)
    is_snow = wet & ((snow_ratio >= 0.6) | (t2_c <= 0.3))
    is_mix = wet & (~is_snow) & ((snow_ratio >= 0.15) | ((t2_c > 0.3) & (t2_c <= 2.2)))
    is_rain = wet & (~is_snow) & (~is_mix)

    code[is_rain] = 1 + intensity[is_rain]
    code[is_mix] = 4 + intensity[is_mix]
    code[is_snow] = 7 + intensity[is_snow]
    return code


def main():
    files = sorted(glob.glob(os.path.join(WRF_RUN_DIR, "wrfout_d01_*")))
    if not files:
        raise SystemExit(f"HATA: {WRF_RUN_DIR} icinde wrfout_d01_* bulunamadi!")

    init_dt = parse_wrf_time(files[0])
    run_id = init_dt.strftime("%Y%m%d_%Hz")
    out_dir = os.path.join(DATA_ROOT, run_id)
    os.makedirs(out_dir, exist_ok=True)

    prev_rain = None
    prev_snow = None
    frames = []

    for fpath in files:
        valid_dt = parse_wrf_time(fpath)
        fhour = int(round((valid_dt - init_dt).total_seconds() / 3600.0))
        sub_title = f"+{fhour:02d}h  |  {valid_dt.strftime('%d.%m.%Y %H:%M UTC')}"
        footer = f"Başlangıç: {init_dt.strftime('%Y-%m-%d %H:%M UTC')}  |  Kaynak: ICON-EU -> WRF 4 km"

        with netCDF4.Dataset(fpath) as ds:
            lat = ds.variables["XLAT"][0]
            lon = ds.variables["XLONG"][0]
            landmask = ds.variables["LANDMASK"][0]

            if "REFL_10CM" in ds.variables:
                refl = np.nanmax(ds.variables["REFL_10CM"][0], axis=0)
            else:
                refl = np.full_like(lat, -30.0)

            rain_tot = ds.variables["RAINNC"][0] + ds.variables["RAINC"][0]
            snow_tot = ds.variables["SNOWNC"][0] if "SNOWNC" in ds.variables else np.zeros_like(rain_tot)
            t2_c = ds.variables["T2"][0] - 273.15

        if prev_rain is None:
            precip_hr = np.zeros_like(rain_tot)
            snow_hr = np.zeros_like(snow_tot)
        else:
            precip_hr = np.maximum(rain_tot - prev_rain, 0.0)
            snow_hr = np.maximum(snow_tot - prev_snow, 0.0)
        prev_rain = rain_tot.copy()
        prev_snow = snow_tot.copy()

        frame_info = {
            "hour": fhour,
            "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        # --- RADAR (hata verirse atla) ---
        try:
            radar_name = f"radar_{fhour:02d}h.webp"
            fig, ax = setup_clean_map(
                lon, lat, landmask,
                "WRF 4 km (ICON-EU) — İzlanda Simüle Radar",
                sub_title,
            )
            masked_refl = np.ma.masked_less(refl, 5.0)
            cf = ax.contourf(
                lon, lat, masked_refl,
                levels=RADAR_LEVELS, cmap=RADAR_CMAP, norm=RADAR_NORM,
                extend="max", zorder=3,
            )
            cbar = fig.colorbar(
                cf, ax=ax, orientation="horizontal", pad=0.085, fraction=0.042, aspect=38,
                ticks=[5, 15, 25, 35, 45, 55, 65],
            )
            cbar.ax.tick_params(labelsize=9, colors="#0f172a")
            cbar.set_label("Kompozit Radar Yansıtabilirliği — REFC (dBZ | 4 km WRF)",
                           fontsize=9.5, fontweight="bold", color="#0f172a", labelpad=5)
            fig.text(0.5, 0.015, footer, ha="center", fontsize=8.5, color="#64748b")
            fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.14)
            fig.savefig(os.path.join(out_dir, radar_name), dpi=130, pil_kwargs={"quality": 88})
            plt.close(fig)
            frame_info["radar"] = f"{run_id}/{radar_name}"
        except Exception as e:
            plt.close("all")
            print(f"UYARI: +{fhour:02d}h radar atlandi -> {e}")

        # --- SGWX (hata verirse atla) ---
        try:
            sgwx_name = f"sgwx_{fhour:02d}h.webp"
            sgwx_code = classify_sgwx(precip_hr, snow_hr, t2_c)
            fig, ax = setup_clean_map(
                lon, lat, landmask,
                "WRF 4 km (ICON-EU) — İzlanda Yağış Türü (SGWX)",
                sub_title,
            )
            masked_sgwx = np.ma.masked_less(sgwx_code, 0.5)
            ax.contourf(
                lon, lat, masked_sgwx,
                levels=SGWX_LEVELS, cmap=SGWX_CMAP, norm=SGWX_NORM, zorder=3,
            )
            legend_items = [
                Patch(facecolor="#86efac", label="Hafif Yağmur"),
                Patch(facecolor="#22c55e", label="Orta Yağmur"),
                Patch(facecolor="#15803d", label="Kuvvetli Yağmur"),
                Patch(facecolor="#fdba74", label="Hafif KKY"),
                Patch(facecolor="#f97316", label="Orta KKY"),
                Patch(facecolor="#c2410c", label="Kuvvetli KKY"),
                Patch(facecolor="#93c5fd", label="Hafif Kar"),
                Patch(facecolor="#3b82f6", label="Orta Kar"),
                Patch(facecolor="#1d4ed8", label="Kuvvetli Kar"),
            ]
            ax.legend(
                handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.09),
                ncol=3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1",
                fontsize=8.5, handlelength=1.4, columnspacing=1.2,
            )
            fig.text(0.5, 0.012, footer, ha="center", fontsize=8.5, color="#64748b")
            fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.20)
            fig.savefig(os.path.join(out_dir, sgwx_name), dpi=130, pil_kwargs={"quality": 88})
            plt.close(fig)
            frame_info["sgwx"] = f"{run_id}/{sgwx_name}"
        except Exception as e:
            plt.close("all")
            print(f"UYARI: +{fhour:02d}h sgwx atlandi -> {e}")

        frames.append(frame_info)

    manifest_path = os.path.join(DATA_ROOT, "manifest.json")
    manifest = {"runs": {}}
    if os.path.exists(manifest_path):
        try:
            manifest = json.load(open(manifest_path, encoding="utf-8"))
        except Exception:
            manifest = {"runs": {}}

    manifest.setdefault("runs", {})[run_id] = {
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frames": frames,
    }

    sorted_ids = sorted(manifest["runs"].keys(), reverse=True)
    for old_id in sorted_ids[MAX_RUNS:]:
        manifest["runs"].pop(old_id, None)
        old_dir = os.path.join(DATA_ROOT, old_id)
        if os.path.isdir(old_dir):
            shutil.rmtree(old_dir, ignore_errors=True)

    manifest["latest"] = sorted_ids[0]
    manifest["products"] = ["radar", "sgwx"]
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"TAMAM: {run_id} icin {len(frames)} saat islendi.")


if __name__ == "__main__":
    main()
