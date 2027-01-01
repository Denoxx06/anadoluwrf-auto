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
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from netCDF4 import Dataset
from PIL import Image

WRF_DIR = os.environ.get("WRF_DIR", "/home/runner/wrf_bin/WRF/run")
SITE_DIR = os.environ.get("SITE_DIR", "site")
GEOJSON_PATH = os.environ.get("GEOJSON_PATH", "config/tr_iller.geojson")
MAX_RUNS = 4

# Erzurum 3 km domaini icindeki merkez ve cevre ilce/il etiketleri
CITIES = [
    ("Erzurum",   39.904, 41.268, True),
    ("Pasinler",  39.979, 41.678, False),
    ("Horasan",   40.043, 42.172, False),
    ("Aşkale",    39.921, 40.695, False),
    ("Tortum",    40.296, 41.547, False),
    ("Oltu",      40.549, 41.996, False),
    ("Narman",    40.344, 41.860, False),
    ("İspir",     40.483, 40.997, False),
    ("Çat",       39.611, 40.978, False),
    ("Tekman",    39.644, 41.509, False),
    ("Hınıs",     39.360, 41.699, False),
    ("Karayazı",  39.699, 42.147, False),
    ("Bayburt",   40.255, 40.225, False),
    ("Tercan",    39.776, 40.382, False),
]


def load_geojson_segments(path):
    segs = []
    if not os.path.exists(path):
        return segs
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for feat in data.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            for ring in coords:
                segs.append(np.asarray(ring))
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    segs.append(np.asarray(ring))
    return segs


def save_webp(fig, out_path, facecolor="#0b1120"):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, bbox_inches="tight", facecolor=facecolor)
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.save(out_path, format="WEBP", quality=84, method=4)


def compute_dewpoint_2m(q2, psfc_pa, t2_c):
    q = np.maximum(q2, 1e-6)
    e_hpa = (q * (psfc_pa / 100.0)) / (0.622 + 0.378 * q)
    e_hpa = np.maximum(e_hpa, 1e-4)
    ln_e = np.log(e_hpa / 6.112)
    td = (243.5 * ln_e) / (17.67 - ln_e)
    return np.minimum(td, t2_c)


def setup_base_map(lon, lat, segs, main_title, sub_title):
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    fig, ax = plt.subplots(figsize=(9.2, 7.6), facecolor="#0b1120")
    ax.set_facecolor("#0f172a")

    if segs:
        ax.add_collection(LineCollection(segs, colors="#94a3b8", linewidths=0.75, zorder=5))

    for name, clat, clon, is_main in CITIES:
        if lon_min + 0.08 <= clon <= lon_max - 0.08 and lat_min + 0.06 <= clat <= lat_max - 0.06:
            if is_main:
                ax.plot(clon, clat, "o", color="#facc15", markeredgecolor="#0f172a", markersize=6, zorder=8)
                ax.text(
                    clon + 0.04, clat + 0.04, name,
                    color="#fef08a", fontsize=10, fontweight="bold", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="none", alpha=0.72),
                )
            else:
                ax.plot(clon, clat, "o", color="#f8fafc", markeredgecolor="#0f172a", markersize=3.5, zorder=7)
                ax.text(
                    clon + 0.03, clat + 0.03, name,
                    color="#e2e8f0", fontsize=7.8, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", ec="none", alpha=0.62),
                )

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (lat_min + lat_max))))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")

    fig.suptitle(main_title, color="#f8fafc", fontsize=13, fontweight="bold", y=0.965)
    ax.set_title(sub_title, color="#94a3b8", fontsize=9.5, pad=6)
    fig.text(0.08, 0.04, "AnadoluWRF | Erzurum 3 km (ICON-EU)", color="#64748b", fontsize=8.5)
    return fig, ax


def add_cbar(fig, ax, mappable, ticks, label, tick_labels=None):
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.032, pad=0.02, shrink=0.84)
    cbar.set_ticks(ticks)
    if tick_labels is not None:
        cbar.set_ticklabels(tick_labels)
    cbar.set_label(label, color="#e2e8f0", fontsize=9.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#e2e8f0", labelsize=8.5)
    cbar.outline.set_edgecolor("#334155")
    return cbar


def plot_temp_field(lon, lat, field_c, levels, ticks, cbar_label, segs, main_title, sub_title, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    cf = ax.contourf(lon, lat, field_c, levels=levels, cmap="turbo", extend="both", zorder=2)
    try:
        cs0 = ax.contour(lon, lat, field_c, levels=[0.0], colors=["#ffffff"], linewidths=1.1, linestyles="--", zorder=4)
        ax.clabel(cs0, fmt="0°C", fontsize=7.5, colors="#ffffff")
    except Exception:
        pass
    add_cbar(fig, ax, cf, ticks, cbar_label)
    save_webp(fig, out_path)


def plot_rain(lon, lat, rain_mm, segs, main_title, sub_title, out_path):
    levels = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30, 50]
    colors = ["#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#16a34a", "#84cc16",
              "#facc15", "#f97316", "#ef4444", "#b91c1c", "#7e22ce"]
    cmap = ListedColormap(colors[:-1])
    cmap.set_over(colors[-1])
    norm = BoundaryNorm(levels, cmap.N)
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(rain_mm, levels[0])
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)
    add_cbar(fig, ax, cf, levels, "Saatlik Yağış (mm)")
    save_webp(fig, out_path)


def plot_snow(lon, lat, snow_mm, segs, main_title, sub_title, out_path):
    levels = [0.5, 1, 2, 5, 10, 15, 25, 40, 60, 100]
    colors = ["#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#818cf8",
              "#a78bfa", "#c084fc", "#e879f9", "#f472b6", "#be185d"]
    cmap = ListedColormap(colors[:-1])
    cmap.set_over(colors[-1])
    norm = BoundaryNorm(levels, cmap.N)
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(snow_mm, levels[0])
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)
    add_cbar(fig, ax, cf, levels, "Toplam Kar (mm su eşdeğeri)")
    save_webp(fig, out_path)


def plot_frost(lon, lat, t2_c, segs, main_title, sub_title, out_path):
    # 1: Hafif Don (0..-3), 2: Orta Don (-3..-6), 3: Kuvvetli Don (-6..-10), 4: Siddetli Don (<-10)
    frost = np.zeros_like(t2_c, dtype=float)
    frost[(t2_c <= 0.0) & (t2_c > -3.0)] = 1.0
    frost[(t2_c <= -3.0) & (t2_c > -6.0)] = 2.0
    frost[(t2_c <= -6.0) & (t2_c > -10.0)] = 3.0
    frost[t2_c <= -10.0] = 4.0

    levels = [0.5, 1.5, 2.5, 3.5, 4.5]
    colors = ["#38bdf8", "#3b82f6", "#8b5cf6", "#ec4899"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(frost, 0.5)
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=2)
    add_cbar(
        fig, ax, cf, [1, 2, 3, 4], "Don Riski",
        tick_labels=["Hafif\n(0/-3°C)", "Orta\n(-3/-6°C)", "Kuvvetli\n(-6/-10°C)", "Şiddetli\n(<-10°C)"]
    )
    save_webp(fig, out_path)


def plot_fog(lon, lat, t2_c, dp2_c, wspd10, qcloud_sfc, segs, main_title, sub_title, out_path):
    # T2 - Td2 (spread), 10m ruzgar ve alt seviye bulut suyu ile sis/pus indeksi
    spread = np.maximum(t2_c - dp2_c, 0.0)
    fog = np.zeros_like(t2_c, dtype=float)
    # 1: Pus Riski
    fog[(spread <= 3.0) & (wspd10 <= 6.0)] = 1.0
    # 2: Sis Riski
    fog[((spread <= 1.5) & (wspd10 <= 4.0)) | (qcloud_sfc >= 1e-5)] = 2.0
    # 3: Yogun Sis Riski
    fog[((spread <= 0.7) & (wspd10 <= 2.5)) | (qcloud_sfc >= 5e-5)] = 3.0

    levels = [0.5, 1.5, 2.5, 3.5]
    colors = ["#fde047", "#f97316", "#ef4444"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(fog, 0.5)
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=2)
    add_cbar(
        fig, ax, cf, [1, 2, 3], "Sis / Pus Riski",
        tick_labels=["Pus", "Sis", "Yoğun Sis"]
    )
    save_webp(fig, out_path)


def parse_wrf_time(ds):
    raw = "".join(c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in ds.variables["Times"][0])
    return datetime.strptime(raw.strip(), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)


def main():
    files = sorted(glob.glob(os.path.join(WRF_DIR, "wrfout_d01_*")))
    if not files:
        raise FileNotFoundError(f"wrfout_d01_* bulunamadi: {WRF_DIR}")

    segs = load_geojson_segments(GEOJSON_PATH)
    with Dataset(files[0]) as ds0:
        init_dt = parse_wrf_time(ds0)

    run_id = init_dt.strftime("%Y%m%d_%Hz")
    run_label = init_dt.strftime("%d.%m.%Y %HZ")

    data_root = os.path.join(SITE_DIR, "erzurum_data")
    base_out = os.path.join(data_root, run_id)
    for sub in ("t2m", "dp2m", "snow", "rain", "frost", "fog"):
        os.makedirs(os.path.join(base_out, sub), exist_ok=True)

    frames = []
    prev_rain = None
    temp_levels = np.arange(-28, 34, 2)
    temp_ticks = np.arange(-28, 34, 4)

    for idx, fpath in enumerate(files):
        with Dataset(fpath) as ds:
            vdt = parse_wrf_time(ds)
            fh = int(round((vdt - init_dt).total_seconds() / 3600.0))
            lon = np.array(ds.variables["XLONG"][0], dtype=float)
            lat = np.array(ds.variables["XLAT"][0], dtype=float)
            t2_c = np.array(ds.variables["T2"][0], dtype=float) - 273.15
            q2 = np.array(ds.variables["Q2"][0], dtype=float)
            psfc = np.array(ds.variables["PSFC"][0], dtype=float)
            dp2_c = compute_dewpoint_2m(q2, psfc, t2_c)

            u10 = np.array(ds.variables["U10"][0], dtype=float)
            v10 = np.array(ds.variables["V10"][0], dtype=float)
            wspd10 = np.hypot(u10, v10)

            if "QCLOUD" in ds.variables:
                qcloud_sfc = np.array(ds.variables["QCLOUD"][0, 0], dtype=float)
            else:
                qcloud_sfc = np.zeros_like(t2_c)

            rainnc = np.array(ds.variables["RAINNC"][0], dtype=float)
            rainc = np.array(ds.variables["RAINC"][0], dtype=float) if "RAINC" in ds.variables else 0.0
            tot_rain = rainnc + rainc
            hr_rain = np.zeros_like(tot_rain) if prev_rain is None else np.maximum(tot_rain - prev_rain, 0.0)
            prev_rain = tot_rain.copy()

            snownc = np.array(ds.variables["SNOWNC"][0], dtype=float) if "SNOWNC" in ds.variables else np.zeros_like(tot_rain)
            snownc = np.maximum(snownc, 0.0)

        tsi_dt = vdt + timedelta(hours=3)
        time_tag = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi_dt.strftime('%H:%M TSİ')}) | +{fh:02d}h"
        sub_tag = f"Koşu: {run_label} ICON-EU → WRF 3 km"
        fname = f"f{fh:02d}.webp"

        plot_temp_field(lon, lat, t2_c, temp_levels, temp_ticks, "2m Sıcaklık (°C)",
                        segs, f"2m Sıcaklık | {time_tag}", sub_tag, os.path.join(base_out, "t2m", fname))
        plot_temp_field(lon, lat, dp2_c, temp_levels, temp_ticks, "2m Çiy Noktası (°C)",
                        segs, f"2m Çiy Noktası (DP) | {time_tag}", sub_tag, os.path.join(base_out, "dp2m", fname))
        plot_snow(lon, lat, snownc, segs, f"Toplam Kar | {time_tag}", sub_tag, os.path.join(base_out, "snow", fname))
        plot_rain(lon, lat, hr_rain, segs, f"Saatlik Yağış | {time_tag}", sub_tag, os.path.join(base_out, "rain", fname))
        plot_frost(lon, lat, t2_c, segs, f"Don Riski | {time_tag}", sub_tag, os.path.join(base_out, "frost", fname))
        plot_fog(lon, lat, t2_c, dp2_c, wspd10, qcloud_sfc, segs,
                 f"Sis / Pus Riski | {time_tag}", sub_tag, os.path.join(base_out, "fog", fname))

        end_dt = vdt
        frames.append({
            "file": fname,
            "lead": f"+{fh:02d}h",
            "utc": vdt.strftime("%d.%m.%Y %H:%M UTC"),
            "tsi": tsi_dt.strftime("%H:%M TSİ"),
            "short": tsi_dt.strftime("%H:%M"),
        })

    AYLAR = {1:"Oca",2:"Şub",3:"Mar",4:"Nis",5:"May",6:"Haz",7:"Tem",8:"Ağu",9:"Eyl",10:"Eki",11:"Kas",12:"Ara"}
    AYLAR_UZUN = {1:"Ocak",2:"Şubat",3:"Mart",4:"Nisan",5:"Mayıs",6:"Haziran",7:"Temmuz",8:"Ağustos",9:"Eylül",10:"Ekim",11:"Kasım",12:"Aralık"}
    now_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    run_hour = init_dt.strftime("%H")
    range_str = f"{init_dt.day} {AYLAR[init_dt.month]} {run_hour}Z – {end_dt.day} {AYLAR[end_dt.month]} {end_dt.strftime('%H')}Z"

    new_run = {
        "id": run_id,
        "label": f"{init_dt.day} {AYLAR_UZUN[init_dt.month]} {init_dt.year} {run_hour}Z ({range_str})",
        "resolution": "3 km",
        "boundary": f"{init_dt.day} {AYLAR[init_dt.month]} {run_hour}Z ICON-EU",
        "range": range_str,
        "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
        "params": [
            {"id": "t2m",   "name": "2m Sıcaklık",       "unit": "°C"},
            {"id": "dp2m",  "name": "Çiy Noktası (DP)",  "unit": "°C"},
            {"id": "snow",  "name": "Toplam Kar",        "unit": "mm"},
            {"id": "rain",  "name": "Saatlik Yağış",     "unit": "mm"},
            {"id": "frost", "name": "Don Riski",         "unit": "seviye"},
            {"id": "fog",   "name": "Sis / Pus Riski",   "unit": "seviye"},
        ],
        "frames": frames,
    }

    man_path = os.path.join(data_root, "manifest.json")
    runs = []
    if os.path.exists(man_path):
        try:
            old = json.load(open(man_path, encoding="utf-8"))
            runs = [r for r in old.get("runs", []) if r.get("id") != run_id]
        except Exception:
            runs = []

    runs.insert(0, new_run)
    runs = runs[:MAX_RUNS]

    keep_ids = {r["id"] for r in runs}
    for entry in os.listdir(data_root):
        ep = os.path.join(data_root, entry)
        if os.path.isdir(ep) and entry not in keep_ids:
            shutil.rmtree(ep, ignore_errors=True)

    manifest = {
        "model": "AnadoluWRF Erzurum 3 km (ICON-EU)",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "runs": runs,
    }
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Erzurum 3km (6 katman) haritalari ve manifest.json hazir ({len(runs)} kosu):", man_path)


if __name__ == "__main__":
    main()
