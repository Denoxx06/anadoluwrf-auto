#!/usr/bin/env python3
import glob
import io
import json
import os
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scipy.ndimage import gaussian_filter

WRF_DIR = os.environ.get("WRF_DIR", "/home/runner/wrf_bin/WRF/run")
SITE_DIR = os.environ.get("SITE_DIR", "site")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CITIES = [
    ("Donner Pass", 39.318, -120.329, True),
    ("Sacramento", 38.581, -121.494, True),
    ("Reno", 39.529, -119.814, True),
    ("San Francisco", 37.775, -122.419, True),
    ("Lake Tahoe", 39.097, -120.032, False),
    ("Chico", 39.728, -121.837, False),
    ("Stockton", 37.957, -121.291, False),
    ("Carson City", 39.164, -119.767, False),
]

DBZ_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
DBZ_NORM = BoundaryNorm(DBZ_LEVELS, 256, clip=True)

CMAP_RAIN = LinearSegmentedColormap.from_list(
    "rain", ["#a7f3d0", "#4ade80", "#16a34a", "#15803d", "#facc15", "#f97316", "#dc2626", "#a21caf"]
)
CMAP_SNOW = LinearSegmentedColormap.from_list(
    "snow", ["#dbeafe", "#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a", "#6d28d9"]
)
CMAP_SLEET = LinearSegmentedColormap.from_list(
    "sleet", ["#fef08a", "#facc15", "#f59e0b", "#ea580c", "#b45309"]
)
CMAP_FZRA = LinearSegmentedColormap.from_list(
    "fzra", ["#fbcfe8", "#f472b6", "#ec4899", "#be185d", "#831843"]
)


def parse_time(ds):
    raw = b"".join(ds.variables["Times"][0]).decode("utf-8").strip()
    return datetime.strptime(raw, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)


def save_webp(fig, out_path):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).save(out_path, "WEBP", quality=84, method=4)


def compute_mslp_hpa(psfc_pa, hgt_m, t2_k):
    # Standart hipsometrik deniz seviyesi basinci (hPa)
    t_mean = t2_k + 0.0065 * hgt_m / 2.0
    mslp = (psfc_pa / 100.0) * np.exp((9.80665 * hgt_m) / (287.05 * np.maximum(t_mean, 220.0)))
    return gaussian_filter(mslp, sigma=2.5)


def compute_thickness_1000_500_dam(ds, mslp_hpa):
    p_hpa = (np.array(ds.variables["P"][0], dtype=float) + np.array(ds.variables["PB"][0], dtype=float)) / 100.0
    ph = (np.array(ds.variables["PH"][0], dtype=float) + np.array(ds.variables["PHB"][0], dtype=float)) / 9.80665
    z_m = 0.5 * (ph[:-1] + ph[1:])  # (nz, ny, nx)

    # 500 hPa jeopotansiyel yuksekligi (m)
    idx500 = np.argmin(np.abs(p_hpa - 500.0), axis=0)
    yy, xx = np.indices(idx500.shape)
    z500 = z_m[idx500, yy, xx]
    # 1000 hPa yaklasik yuksekligi: (MSLP - 1000) * 8.4 m
    z1000 = (mslp_hpa - 1000.0) * 8.4
    thick_dam = (z500 - z1000) / 10.0
    return gaussian_filter(thick_dam, sigma=3.0)


def main():
    files = sorted(glob.glob(os.path.join(WRF_DIR, "wrfout_d01_*")))
    if not files:
        print("SGWX: wrfout_d01_* bulunamadi.")
        return

    data_root = os.path.join(SITE_DIR, "usa_data")
    man_path = os.path.join(data_root, "manifest.json")
    if not os.path.exists(man_path):
        print("SGWX: manifest.json bulunamadi.")
        return

    manifest = json.load(open(man_path, encoding="utf-8"))
    run_id = manifest["runs"][0]["id"]
    out_dir = os.path.join(data_root, run_id, "sgwx")
    os.makedirs(out_dir, exist_ok=True)

    geo_p = os.path.join(BASE_DIR, "config", "us_states.geojson")
    states = json.load(open(geo_p, encoding="utf-8")) if os.path.exists(geo_p) else None

    prev_snow = None
    prev_graup = None
    sgwx_frames = []

    for idx, fp in enumerate(files):
        with Dataset(fp) as ds:
            t_utc = parse_time(ds)
            lon = np.array(ds.variables["XLONG"][0], dtype=float)
            lat = np.array(ds.variables["XLAT"][0], dtype=float)
            land = np.array(ds.variables["LANDMASK"][0], dtype=float)
            t2k = np.array(ds.variables["T2"][0], dtype=float)
            t2c = t2k - 273.15
            psfc = np.array(ds.variables["PSFC"][0], dtype=float)
            hgt = np.array(ds.variables["HGT"][0], dtype=float)

            if "REFL_10CM" in ds.variables:
                refl = np.max(np.array(ds.variables["REFL_10CM"][0], dtype=float), axis=0)
            else:
                refl = np.zeros_like(t2c)

            snow = np.array(ds.variables["SNOWNC"][0], dtype=float) if "SNOWNC" in ds.variables else np.zeros_like(t2c)
            graup = np.array(ds.variables["GRAUPELNC"][0], dtype=float) if "GRAUPELNC" in ds.variables else np.zeros_like(t2c)

            mslp = compute_mslp_hpa(psfc, hgt, t2k)
            thick = compute_thickness_1000_500_dam(ds, mslp)

        d_snow = np.zeros_like(snow) if prev_snow is None else np.maximum(snow - prev_snow, 0.0)
        d_graup = np.zeros_like(graup) if prev_graup is None else np.maximum(graup - prev_graup, 0.0)
        prev_snow, prev_graup = snow, graup

        # Yagis turu maskeleri (dBZ >= 5)
        active = refl >= 5.0
        is_snow = active & ((d_snow >= 0.05) | (t2c <= 0.5))
        is_sleet = active & (~is_snow) & ((d_graup >= 0.1) | ((t2c > 0.5) & (t2c <= 2.2)))
        is_fzra = active & (~is_snow) & (~is_sleet) & (t2c <= 0.0)
        is_rain = active & (~is_snow) & (~is_sleet) & (~is_fzra)

        fig = plt.figure(figsize=(9.6, 7.6), facecolor="#ffffff")
        ax = fig.add_axes([0.05, 0.06, 0.80, 0.84], facecolor="#f8fafc")

        # Kiyi ve eyalet sinirlari
        ax.contour(lon, lat, land, levels=[0.5], colors="#334155", linewidths=0.9, zorder=6)
        if states:
            for feat in states.get("features", []):
                g = feat.get("geometry", {})
                lines = [g["coordinates"]] if g.get("type") == "LineString" else g.get("coordinates", [])
                for ln in lines:
                    ax.plot([p[0] for p in ln], [p[1] for p in ln], color="#64748b", lw=0.9, zorder=6)

        # 4 ayri yagis turu dBZ katmani
        m_rain = ax.pcolormesh(lon, lat, np.where(is_rain, refl, np.nan), cmap=CMAP_RAIN, norm=DBZ_NORM, shading="auto", zorder=3)
        m_snow = ax.pcolormesh(lon, lat, np.where(is_snow, refl, np.nan), cmap=CMAP_SNOW, norm=DBZ_NORM, shading="auto", zorder=4)
        m_sleet = ax.pcolormesh(lon, lat, np.where(is_sleet, refl, np.nan), cmap=CMAP_SLEET, norm=DBZ_NORM, shading="auto", zorder=4)
        m_fzra = ax.pcolormesh(lon, lat, np.where(is_fzra, refl, np.nan), cmap=CMAP_FZRA, norm=DBZ_NORM, shading="auto", zorder=5)

        # 1000-500 hPa kalinlik (dam) kesikli cizgiler (540 dam mavi, 546+ kirmizi)
        cs_cold = ax.contour(lon, lat, thick, levels=np.arange(492, 546, 6), colors="#2563eb", linewidths=0.9, linestyles="dashed", zorder=7)
        cs_warm = ax.contour(lon, lat, thick, levels=np.arange(546, 594, 6), colors="#dc2626", linewidths=0.9, linestyles="dashed", zorder=7)
        ax.clabel(cs_cold, fmt="%d", fontsize=7, inline=True)
        ax.clabel(cs_warm, fmt="%d", fontsize=7, inline=True)

        # MSLP (hPa) siyah izobarlar
        cs_mslp = ax.contour(lon, lat, mslp, levels=np.arange(960, 1052, 4), colors="#111827", linewidths=1.0, zorder=8)
        ax.clabel(cs_mslp, fmt="%d", fontsize=7.5, inline=True)

        # Sehirler
        for name, clat, clon, is_main in CITIES:
            ax.plot(clon, clat, "o", color="#111827", ms=3.5 if is_main else 2.5, zorder=9)
            ax.text(clon + 0.04, clat + 0.03, name, color="#0f172a",
                    fontsize=8 if is_main else 7, fontweight="bold" if is_main else "normal",
                    bbox=dict(facecolor="#ffffff", alpha=0.65, edgecolor="none", pad=0.8), zorder=10)

        ax.set_xlim(float(np.nanmin(lon)), float(np.nanmax(lon)))
        ax.set_ylim(float(np.nanmin(lat)), float(np.nanmax(lat)))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(
            f"ABD Batısı 3km (GFS 0.25°) • Yansıtırlık (dBZ) & Yağış Türü, MSLP (hPa), 1000–500 hPa Kalınlık (dam)\n"
            f"Geçerlilik: {t_utc.strftime('%d.%m.%Y %H:%M UTC')} (Saat +{idx:02d})",
            color="#0f172a", fontsize=10, fontweight="bold", loc="left", pad=8,
        )

        # Sagda 4'lu dikey PolarWx dBZ skalalari
        bars = [
            (m_rain,  "Yağmur",      0.70),
            (m_snow,  "Kar",         0.49),
            (m_sleet, "KKY / Dolu",  0.28),
            (m_fzra,  "Donan Yağm.", 0.07),
        ]
        for mappable, lbl, bottom in bars:
            cax = fig.add_axes([0.875, bottom, 0.018, 0.18])
            cb = fig.colorbar(mappable, cax=cax, ticks=[5, 15, 25, 35, 45, 55, 65])
            cb.ax.tick_params(labelsize=6.5, length=2)
            cb.ax.set_ylabel(lbl, fontsize=7.5, fontweight="bold", labelpad=4)
            cb.ax.yaxis.set_label_position("left")

        fname = f"f{idx:03d}.webp"
        save_webp(fig, os.path.join(out_dir, fname))
        sgwx_frames.append(f"usa_data/{run_id}/sgwx/{fname}")

    if isinstance(manifest["runs"][0].get("layers"), dict):
        manifest["runs"][0]["layers"]["sgwx"] = sgwx_frames
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"OK: PolarWx stili SGWX {len(sgwx_frames)} kare uretildi -> {out_dir}")


if __name__ == "__main__":
    main()
