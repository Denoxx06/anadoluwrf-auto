#!/usr/bin/env python3
import glob
import io
import json
import os
import shutil
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
import numpy as np
from netCDF4 import Dataset
from PIL import Image

WRF_DIR = os.environ.get("WRF_DIR", "/home/runner/wrf_bin/WRF/run")
SITE_DIR = os.environ.get("SITE_DIR", "site")
MAX_RUNS = 4

AYLAR = {1:"Oca",2:"Şub",3:"Mar",4:"Nis",5:"May",6:"Haz",7:"Tem",8:"Ağu",9:"Eyl",10:"Eki",11:"Kas",12:"Ara"}
AYLAR_UZUN = {1:"Ocak",2:"Şubat",3:"Mart",4:"Nisan",5:"Mayıs",6:"Haziran",7:"Temmuz",8:"Ağustos",9:"Eylül",10:"Ekim",11:"Kasım",12:"Aralık"}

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


def save_webp(fig, out_path, facecolor="#0b1120"):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, bbox_inches="tight", facecolor=facecolor)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(out_path, format="WEBP", quality=84, method=4)


def compute_dewpoint_2m(q2, psfc_pa, t2_c):
    q = np.maximum(q2, 1e-6)
    e_hpa = np.maximum((q * (psfc_pa / 100.0)) / (0.622 + 0.378 * q), 1e-4)
    ln_e = np.log(e_hpa / 6.112)
    return np.minimum((243.5 * ln_e) / (17.67 - ln_e), t2_c)


def setup_base_map(lon, lat, landmask, main_title, sub_title):
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    fig, ax = plt.subplots(figsize=(9.2, 7.6), facecolor="#0b1120")
    ax.set_facecolor("#0f172a")
    ax.contour(lon, lat, landmask, levels=[0.5], colors="#cbd5e1", linewidths=0.9, zorder=5)

    
    try:
        import json as _json
        _geo_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "us_states.geojson")
        if os.path.exists(_geo_p):
            _gj = _json.load(open(_geo_p, encoding="utf-8"))
            for _feat in _gj.get("features", []):
                _g = _feat.get("geometry", {})
                _t = _g.get("type")
                _lines = [_g["coordinates"]] if _t == "LineString" else (_g["coordinates"] if _t == "MultiLineString" else [])
                for _ln in _lines:
                    _xs = [_pt[0] for _pt in _ln]
                    _ys = [_pt[1] for _pt in _ln]
                    ax.plot(_xs, _ys, color="#cbd5e1", linewidth=0.9, alpha=0.85, zorder=6)
            ax.set_xlim(float(np.nanmin(lon)), float(np.nanmax(lon)))
            ax.set_ylim(float(np.nanmin(lat)), float(np.nanmax(lat)))
    except Exception:
        pass

    for name, clat, clon, is_main in CITIES:
        if lon_min + 0.08 <= clon <= lon_max - 0.08 and lat_min + 0.06 <= clat <= lat_max - 0.06:
            if is_main:
                ax.plot(clon, clat, "o", color="#facc15", markeredgecolor="#0f172a", markersize=5.5, zorder=8)
                ax.text(clon + 0.05, clat + 0.04, name, color="#fef08a", fontsize=9.5, fontweight="bold", zorder=9,
                        bbox=dict(boxstyle="round,pad=0.16", fc="#0f172a", ec="none", alpha=0.72))
            else:
                ax.plot(clon, clat, "o", color="#f8fafc", markeredgecolor="#0f172a", markersize=3.5, zorder=7)
                ax.text(clon + 0.04, clat + 0.03, name, color="#e2e8f0", fontsize=7.8, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.62))

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (lat_min + lat_max))))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    fig.suptitle(main_title, color="#f8fafc", fontsize=13, fontweight="bold", y=0.965)
    ax.set_title(sub_title, color="#94a3b8", fontsize=9.5, pad=6)
    fig.text(0.08, 0.04, "AnadoluWRF | ABD Batısı 3 km (GFS 0.25°)", color="#64748b", fontsize=8.5)
    return fig, ax


def add_cbar(fig, ax, mappable, ticks, label):
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.032, pad=0.02, shrink=0.84)
    cbar.set_ticks(ticks)
    cbar.set_label(label, color="#e2e8f0", fontsize=9.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#e2e8f0", labelsize=8.5)
    cbar.outline.set_edgecolor("#334155")


def parse_wrf_time(ds):
    raw = "".join(c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in ds.variables["Times"][0])
    return datetime.strptime(raw.strip(), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)


def main():
    files = sorted(glob.glob(os.path.join(WRF_DIR, "wrfout_d01_*")))
    if not files:
        raise FileNotFoundError(f"wrfout_d01_* bulunamadi: {WRF_DIR}")

    with Dataset(files[0]) as ds0:
        init_dt = parse_wrf_time(ds0)

    run_id = init_dt.strftime("%Y%m%d_%Hz")
    run_hour = init_dt.strftime("%H")
    run_label_short = init_dt.strftime("%d.%m.%Y %HZ")

    data_root = os.path.join(SITE_DIR, "usa_data")
    base_out = os.path.join(data_root, run_id)
    for sub in ("t2m", "radar", "rain", "snow", "cloud", "dp2m"):
        os.makedirs(os.path.join(base_out, sub), exist_ok=True)

    frames_meta = []
    prev_rain = None
    end_dt = init_dt

    t_levels = np.arange(-12, 24, 1)
    t_ticks = np.arange(-12, 24, 2)

    dbz_levels = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    dbz_colors = [
        "#38bdf8", "#0ea5e9", "#2563eb", "#22c55e", "#16a34a",
        "#eab308", "#f97316", "#ef4444", "#b91c1c", "#d946ef",
        "#9333ea", "#fdf4ff",
    ]
    cmap_dbz = ListedColormap(dbz_colors[:-1])
    cmap_dbz.set_over(dbz_colors[-1])
    norm_dbz = BoundaryNorm(dbz_levels, cmap_dbz.N)

    r_levels = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30, 50]
    r_colors = ["#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#16a34a", "#84cc16",
                "#facc15", "#f97316", "#ef4444", "#b91c1c", "#7e22ce"]
    cmap_r = ListedColormap(r_colors[:-1])
    cmap_r.set_over(r_colors[-1])
    norm_r = BoundaryNorm(r_levels, cmap_r.N)

    s_levels = [0.5, 1, 2, 5, 10, 15, 25, 40, 60]
    s_colors = ["#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#818cf8",
                "#a78bfa", "#c084fc", "#e879f9", "#be185d"]
    cmap_s = ListedColormap(s_colors[:-1])
    cmap_s.set_over(s_colors[-1])
    norm_s = BoundaryNorm(s_levels, cmap_s.N)

    c_levels = np.arange(0, 105, 10)
    cmap_cloud = LinearSegmentedColormap.from_list(
        "cloud_dark", ["#0f172a", "#1e293b", "#475569", "#94a3b8", "#cbd5e1", "#f8fafc"]
    )

    for fpath in files:
        with Dataset(fpath) as ds:
            vdt = parse_wrf_time(ds)
            end_dt = vdt
            fh = int(round((vdt - init_dt).total_seconds() / 3600.0))
            lon = np.array(ds.variables["XLONG"][0], dtype=float)
            lat = np.array(ds.variables["XLAT"][0], dtype=float)
            landmask = np.array(ds.variables["LANDMASK"][0], dtype=float)
            t2_c = np.array(ds.variables["T2"][0], dtype=float) - 273.15
            dp2_c = compute_dewpoint_2m(np.array(ds.variables["Q2"][0], dtype=float),
                                        np.array(ds.variables["PSFC"][0], dtype=float), t2_c)
            rainnc = np.array(ds.variables["RAINNC"][0], dtype=float)
            rainc = np.array(ds.variables["RAINC"][0], dtype=float) if "RAINC" in ds.variables else 0.0
            tot_rain = rainnc + rainc
            hr_rain = np.zeros_like(tot_rain) if prev_rain is None else np.maximum(tot_rain - prev_rain, 0.0)
            prev_rain = tot_rain.copy()
            snownc = np.maximum(np.array(ds.variables["SNOWNC"][0], dtype=float), 0.0) if "SNOWNC" in ds.variables else np.zeros_like(tot_rain)

            if "REFL_10CM" in ds.variables:
                refl_raw = np.array(ds.variables["REFL_10CM"][0], dtype=float)
                dbz = np.nanmax(refl_raw, axis=0) if refl_raw.ndim == 3 else refl_raw
            else:
                dbz = np.full_like(t2_c, -35.0)

            if "CLDFRA" in ds.variables:
                cldfra = np.array(ds.variables["CLDFRA"][0], dtype=float)
                cloud_pct = np.clip(np.nanmax(cldfra, axis=0) * 100.0, 0.0, 100.0) if cldfra.ndim == 3 else np.clip(cldfra * 100.0, 0.0, 100.0)
            else:
                cloud_pct = np.zeros_like(t2_c)

        tsi_dt = vdt + timedelta(hours=3)
        ttag = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi_dt.strftime('%H:%M TSİ')}) | +{fh:02d}h"
        stag = f"Koşu: {run_label_short} GFS 0.25° → WRF 3 km"
        fname = f"f{fh:02d}.webp"

        # 2m Sicaklik
        fig, ax = setup_base_map(lon, lat, landmask, f"2m Sıcaklık | {ttag}", stag)
        cf = ax.contourf(lon, lat, t2_c, levels=t_levels, cmap="turbo", extend="both", zorder=2)
        try:
            cs0 = ax.contour(lon, lat, t2_c, levels=[0.0], colors=["#ffffff"], linewidths=1.1, linestyles="--", zorder=4)
            ax.clabel(cs0, fmt="0°C", fontsize=7.5, colors="#ffffff")
        except Exception:
            pass
        add_cbar(fig, ax, cf, t_ticks, "2m Sıcaklık (°C)")
        save_webp(fig, os.path.join(base_out, "t2m", fname))

        # Simule Radar (Maks Kompozit dBZ) - hata olursa diger katmanlari bozmadan atla
        try:
            fig, ax = setup_base_map(lon, lat, landmask, f"Simüle Radar (Maks) | {ttag}", stag)
            cf = ax.contourf(lon, lat, np.ma.masked_less(dbz, dbz_levels[0]), levels=dbz_levels,
                             cmap=cmap_dbz, norm=norm_dbz, extend="max", zorder=2)
            add_cbar(fig, ax, cf, dbz_levels, "Yansıma (dBZ)")
            save_webp(fig, os.path.join(base_out, "radar", fname))
        except Exception as e:
            plt.close("all")
            print(f"UYARI: Radar cizimi atlandi ({fname}): {e}")

        # Saatlik Yagis
        fig, ax = setup_base_map(lon, lat, landmask, f"Saatlik Yağış | {ttag}", stag)
        cf = ax.contourf(lon, lat, np.ma.masked_less(hr_rain, r_levels[0]), levels=r_levels,
                         cmap=cmap_r, norm=norm_r, extend="max", zorder=2)
        add_cbar(fig, ax, cf, r_levels, "Saatlik Yağış (mm)")
        save_webp(fig, os.path.join(base_out, "rain", fname))

        # Toplam Kar
        fig, ax = setup_base_map(lon, lat, landmask, f"Toplam Kar | {ttag}", stag)
        cf = ax.contourf(lon, lat, np.ma.masked_less(snownc, s_levels[0]), levels=s_levels,
                         cmap=cmap_s, norm=norm_s, extend="max", zorder=2)
        add_cbar(fig, ax, cf, s_levels, "Toplam Kar (mm su eşdeğeri)")
        save_webp(fig, os.path.join(base_out, "snow", fname))

        # Toplam Bulutluluk
        fig, ax = setup_base_map(lon, lat, landmask, f"Toplam Bulutluluk | {ttag}", stag)
        cf = ax.contourf(lon, lat, cloud_pct, levels=c_levels, cmap=cmap_cloud, vmin=0, vmax=100, zorder=2)
        add_cbar(fig, ax, cf, np.arange(0, 105, 20), "Bulutluluk (%)")
        save_webp(fig, os.path.join(base_out, "cloud", fname))

        # 2m DP
        fig, ax = setup_base_map(lon, lat, landmask, f"2m Çiy Noktası (DP) | {ttag}", stag)
        cf = ax.contourf(lon, lat, dp2_c, levels=t_levels, cmap="turbo", extend="both", zorder=2)
        add_cbar(fig, ax, cf, t_ticks, "2m Çiy Noktası (°C)")
        save_webp(fig, os.path.join(base_out, "dp2m", fname))

        frames_meta.append({
            "file": fname,
            "lead": f"+{fh:02d}h",
            "utc": vdt.strftime("%d.%m.%Y %H:%M UTC"),
            "tsi": tsi_dt.strftime("%H:%M TSİ"),
            "short": tsi_dt.strftime("%H:%M"),
        })

    now_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    range_str = f"{init_dt.day} {AYLAR[init_dt.month]} {run_hour}Z – {end_dt.day} {AYLAR[end_dt.month]} {end_dt.strftime('%H')}Z"

    new_run = {
        "id": run_id,
        "label": f"{init_dt.day} {AYLAR_UZUN[init_dt.month]} {init_dt.year} {run_hour}Z ({range_str})",
        "resolution": "3 km",
        "boundary": f"{init_dt.day} {AYLAR[init_dt.month]} {run_hour}Z GFS 0.25°",
        "range": range_str,
        "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
        "params": [p for p in [
            {"id": "t2m",   "name": "2m Sıcaklık",          "unit": "°C"},
            {"id": "radar", "name": "Simüle Radar (Maks)",  "unit": "dBZ"} if glob.glob(os.path.join(base_out, "radar", "*.webp")) else None,
            {"id": "rain",  "name": "Saatlik Yağış",        "unit": "mm"},
            {"id": "snow",  "name": "Toplam Kar",           "unit": "mm"},
            {"id": "cloud", "name": "Toplam Bulutluluk",    "unit": "%"},
            {"id": "dp2m",  "name": "2m Çiy Noktası (DP)",  "unit": "°C"},
        ] if p is not None],
        "frames": frames_meta,
    }

    man_path = os.path.join(data_root, "manifest.json")
    os.makedirs(data_root, exist_ok=True)
    old_runs = []
    if os.path.exists(man_path):
        try:
            with open(man_path, "r", encoding="utf-8") as f:
                old_runs = json.load(f).get("runs", [])
        except Exception:
            old_runs = []

    runs = [new_run] + [r for r in old_runs if r.get("id") != run_id]
    runs = runs[:MAX_RUNS]

    keep_ids = {r["id"] for r in runs}
    for entry in os.listdir(data_root):
        full_p = os.path.join(data_root, entry)
        if os.path.isdir(full_p) and entry not in keep_ids:
            shutil.rmtree(full_p, ignore_errors=True)

    with open(man_path, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, ensure_ascii=False, indent=2)
    print(f"ABD Batisi 3km (6 katman) haritalari ve manifest.json hazir ({len(runs)} kosu):", man_path)


if __name__ == "__main__":
    main()
