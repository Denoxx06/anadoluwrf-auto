import glob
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

AYLAR = ["", "Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
AYLAR_UZUN = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]

EGE_PLACES = [
    ("Ege", 28.97, 41.01, True),
    ("Silivri", 28.25, 41.07, False),
    ("Çatalca", 28.46, 41.14, False),
    ("Başakşehir", 28.80, 41.09, False),
    ("Sarıyer", 29.05, 41.17, False),
    ("Şile", 29.61, 41.18, False),
    ("Beykoz", 29.10, 41.13, False),
    ("Pendik", 29.23, 40.88, False),
    ("Gebze", 29.43, 40.80, False),
    ("İzmit", 29.92, 40.77, False),
    ("Yalova", 29.27, 40.65, False),
    ("Tekirdağ", 27.51, 40.98, False),
    ("Çorlu", 27.80, 41.16, False),
    ("Bursa", 29.06, 40.19, False),
]


def load_geojson_segments(path):
    segs = []
    if not os.path.exists(path):
        return segs
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    for feat in gj.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            for ring in coords:
                segs.append(np.asarray(ring, dtype=float))
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    segs.append(np.asarray(ring, dtype=float))
    return segs


def save_webp(fig, out_path, facecolor="#0b1120"):
    tmp_png = out_path + ".tmp.png"
    fig.savefig(tmp_png, dpi=140, bbox_inches="tight", pad_inches=0.12, facecolor=facecolor)
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    im.save(out_path, "WEBP", quality=88, method=4)
    os.remove(tmp_png)


def interp_level_3d(p_3d, field_3d, target_pa):
    log_p = np.log(np.maximum(p_3d, 100.0))
    log_t = np.log(target_pa)
    nz, ny, nx = p_3d.shape
    out = np.full((ny, nx), np.nan, dtype=float)
    for k in range(nz - 1):
        p_bot = log_p[k]
        p_top = log_p[k + 1]
        in_layer = (p_bot >= log_t) & (p_top <= log_t) & np.isnan(out)
        if np.any(in_layer):
            w = (log_t - p_bot[in_layer]) / np.where(p_top[in_layer] != p_bot[in_layer], p_top[in_layer] - p_bot[in_layer], 1.0)
            out[in_layer] = field_3d[k][in_layer] + w * (field_3d[k + 1][in_layer] - field_3d[k][in_layer])
    still_nan = np.isnan(out)
    if np.any(still_nan):
        out[still_nan] = field_3d[0][still_nan]
    return out


def compute_dewpoint_2m(q2, psfc_pa, t2_c):
    q = np.maximum(q2, 1e-7)
    e_hpa = (q * (psfc_pa / 100.0)) / (0.622 + 0.378 * q)
    ln_ratio = np.log(np.maximum(e_hpa, 1e-4) / 6.112)
    td = (243.5 * ln_ratio) / (17.67 - ln_ratio)
    return np.minimum(td, t2_c)


def setup_base_map(lon, lat, segs, main_title, sub_title):
    fig, ax = plt.subplots(figsize=(9.2, 7.6), facecolor="#0b1120")
    ax.set_facecolor("#0f172a")
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (lat_min + lat_max))))

    if segs:
        lc = LineCollection(segs, colors="#94a3b8", linewidths=0.75, alpha=0.85, zorder=5)
        ax.add_collection(lc)

    for name, cx, cy, is_main in EGE_PLACES:
        if lon_min + 0.08 <= cx <= lon_max - 0.08 and lat_min + 0.08 <= cy <= lat_max - 0.08:
            ax.plot(cx, cy, "o", markersize=4.5 if is_main else 2.8,
                    color="#facc15" if is_main else "#e2e8f0",
                    markeredgecolor="#0f172a", markeredgewidth=0.6, zorder=7)
            ax.text(
                cx + 0.03, cy + 0.025, name,
                fontsize=8.8 if is_main else 7.2,
                fontweight="bold" if is_main else "normal",
                color="#fef08a" if is_main else "#e2e8f0",
                zorder=8,
                bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", ec="none", alpha=0.55),
            )

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.9)

    ax.set_title(main_title, color="#f8fafc", fontsize=12.5, fontweight="bold", pad=16)
    ax.text(0.5, 1.006, sub_title, transform=ax.transAxes, ha="center", va="bottom",
            color="#94a3b8", fontsize=9.0)
    ax.text(0.01, -0.028, "AnadoluWRF | Ege 3 km (ICON-EU)", transform=ax.transAxes,
            ha="left", va="top", color="#64748b", fontsize=8.0)
    return fig, ax


def plot_rain(lon, lat, rain_mm, segs, main_title, sub_title, out_path):
    levels = [0.2, 1, 2, 5, 10, 15, 20, 30, 45, 60, 80, 100]
    colors = [
        "#bae6fd", "#7dd3fc", "#38bdf8", "#0284c7", "#22c55e", "#16a34a",
        "#eab308", "#f97316", "#ef4444", "#dc2626", "#a855f7",
    ]
    cmap = ListedColormap(colors)
    cmap.set_over("#f472b6")
    norm = BoundaryNorm(levels, len(colors))

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(rain_mm, levels[0])
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=3)
    cb = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.02, ticks=levels)
    cb.set_label("Toplam Yağış (mm)", color="#e2e8f0", fontsize=9.5)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8.5)
    save_webp(fig, out_path)


def plot_snow(lon, lat, snow_mm, segs, main_title, sub_title, out_path):
    levels = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30, 45]
    colors = [
        "#e0f2fe", "#bae6fd", "#93c5fd", "#60a5fa", "#818cf8",
        "#a78bfa", "#c084fc", "#e879f9", "#f472b6", "#fb7185",
    ]
    cmap = ListedColormap(colors)
    cmap.set_over("#fda4af")
    norm = BoundaryNorm(levels, len(colors))

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(snow_mm, levels[0])
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=3)
    cb = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.02, ticks=levels)
    cb.set_label("Toplam Kar (mm su eşd. ≈ cm)", color="#e2e8f0", fontsize=9.5)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8.5)
    save_webp(fig, out_path)


def plot_cloud(lon, lat, cloud_pct, segs, main_title, sub_title, out_path):
    levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    colors = [
        "#1e293b", "#334155", "#475569", "#64748b", "#94a3b8",
        "#cbd5e1", "#e2e8f0", "#f1f5f9", "#ffffff",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, len(colors))

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(cloud_pct, levels[0])
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=3)
    cb = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.02, ticks=levels)
    cb.set_label("Toplam Bulutluluk (%)", color="#e2e8f0", fontsize=9.5)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8.5)
    save_webp(fig, out_path)


def plot_temp_field(lon, lat, field_c, levels, ticks, cbar_label, segs, main_title, sub_title, out_path, extra_iso=None):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    cf = ax.contourf(lon, lat, field_c, levels=levels, cmap="turbo", extend="both", zorder=3)
    cs0 = ax.contour(lon, lat, field_c, levels=[0.0], colors="#ffffff", linewidths=1.35, linestyles="--", zorder=4)
    ax.clabel(cs0, fmt="0°C", fontsize=8, colors="#ffffff")
    if extra_iso is not None:
        cs_ex = ax.contour(lon, lat, field_c, levels=[extra_iso], colors="#38bdf8", linewidths=1.2, linestyles="-.", zorder=4)
        ax.clabel(cs_ex, fmt=f"{int(extra_iso)}°C", fontsize=8, colors="#38bdf8")
    cb = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.02, ticks=ticks)
    cb.set_label(cbar_label, color="#e2e8f0", fontsize=9.5)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8.5)
    save_webp(fig, out_path)



def plot_oraj(lon, lat, oraj_pct, segs, main_title, sub_title, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    colors = ["#fef08a", "#fde047", "#facc15", "#fb923c", "#f97316", "#ef4444", "#dc2626", "#b91c1c", "#9333ea"]
    cf = ax.contourf(lon, lat, oraj_pct, levels=levels, colors=colors, extend="neither", alpha=0.88)
    cb = fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.85, ticks=levels)
    cb.set_label("Oraj İhtimali (%)", color="#e2e8f0", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=8)
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="#cbd5e1")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_webp(fig, out_path)

def parse_wrf_time(ds):
    tbytes = ds.variables["Times"][0]
    tstr = b"".join(tbytes).decode("utf-8").strip()
    return datetime.strptime(tstr, "%Y-%m-%d_%H:%M:%S")


def main():
    wrf_dir = os.environ.get("WRF_DIR", ".")
    site_dir = os.environ.get("SITE_DIR", "site")
    geojson_path = os.environ.get("GEOJSON_PATH", "config/tr_iller.geojson")
    run_date = os.environ["RUN_DATE"]
    run_hour = os.environ["RUN_HOUR"]

    files = sorted(glob.glob(os.path.join(wrf_dir, "wrfout_d01_*")))
    if not files:
        raise RuntimeError(f"wrfout_d01_* bulunamadi: {wrf_dir}")

    run_id = f"{run_date}_{run_hour}Z"
    data_root = os.path.join(site_dir, "ege_data")
    base_out = os.path.join(data_root, run_id)
    for sub in ("t2m", "rain", "snow", "cloud", "oraj", "t850", "dp2m"):
        os.makedirs(os.path.join(base_out, sub), exist_ok=True)

    segs = load_geojson_segments(geojson_path)
    start_dt = datetime.strptime(f"{run_date}{run_hour}", "%Y%m%d%H")
    end_dt = start_dt + timedelta(hours=24)

    frames_meta = []

    for fpath in files:
        with Dataset(fpath) as ds:
            vdt = parse_wrf_time(ds)
            lead_h = int(round((vdt - start_dt).total_seconds() / 3600.0))
            if lead_h < 0 or lead_h > 24:
                continue

            lon = np.array(ds.variables["XLONG"][0], dtype=float)
            lat = np.array(ds.variables["XLAT"][0], dtype=float)
            t2_c = np.array(ds.variables["T2"][0], dtype=float) - 273.15
            q2 = np.array(ds.variables["Q2"][0], dtype=float)
            psfc = np.array(ds.variables["PSFC"][0], dtype=float)
            dp2_c = compute_dewpoint_2m(q2, psfc, t2_c)

            p_3d = np.array(ds.variables["P"][0], dtype=float) + np.array(ds.variables["PB"][0], dtype=float)
            theta_3d = np.array(ds.variables["T"][0], dtype=float) + 300.0
            t_3d_c = theta_3d * ((p_3d / 100000.0) ** 0.2854) - 273.15
            t850_c = interp_level_3d(p_3d, t_3d_c, 85000.0)

            rainnc = np.array(ds.variables["RAINNC"][0], dtype=float)
            rainc = np.array(ds.variables["RAINC"][0], dtype=float) if "RAINC" in ds.variables else 0.0
            tot_rain = np.maximum(rainnc + rainc, 0.0)
            snownc = np.array(ds.variables["SNOWNC"][0], dtype=float) if "SNOWNC" in ds.variables else np.zeros_like(tot_rain)
            snownc = np.maximum(snownc, 0.0)

            if "CLDFRA" in ds.variables:
                cldfra = np.array(ds.variables["CLDFRA"][0], dtype=float)
                cloud_pct = np.clip(np.max(cldfra, axis=0) * 100.0, 0.0, 100.0)
            else:
                cloud_pct = np.zeros_like(tot_rain)
            if "REFL_10CM" in ds.variables:
                refl_max = np.max(np.array(ds.variables["REFL_10CM"][0], dtype=float), axis=0)
            else:
                refl_max = np.zeros_like(tot_rain)
            if "QGRAUP" in ds.variables:
                qg_max = np.max(np.array(ds.variables["QGRAUP"][0], dtype=float), axis=0) * 1000.0
            else:
                qg_max = np.zeros_like(tot_rain)
            if "W" in ds.variables:
                w_max = np.max(np.array(ds.variables["W"][0], dtype=float), axis=0)
            else:
                w_max = np.zeros_like(tot_rain)
            oraj_pct = np.clip(
                np.maximum(refl_max - 25.0, 0.0) * 2.2
                + np.minimum(qg_max * 25.0, 35.0)
                + np.minimum(np.maximum(w_max - 1.0, 0.0) * 10.0, 25.0),
                0.0, 100.0
            )

        tsi = vdt + timedelta(hours=3)
        fname = f"f{lead_h:02d}.webp"
        time_tag = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi.strftime('%H:%M TSİ')}) | +{lead_h:02d}h"
        sub_tag = f"Koşu: {start_dt.strftime('%d.%m.%Y %H')}Z ICON-EU → WRF 4 km"

        plot_temp_field(lon, lat, t2_c, np.arange(-12, 38, 2), np.arange(-12, 37, 4), "2m Sıcaklık (°C)",
                        segs, f"2m Sıcaklık | {time_tag}", sub_tag, os.path.join(base_out, "t2m", fname))
        plot_rain(lon, lat, tot_rain, segs, f"Toplam Yağış | {time_tag}", sub_tag, os.path.join(base_out, "rain", fname))
        plot_snow(lon, lat, snownc, segs, f"Toplam Kar | {time_tag}", sub_tag, os.path.join(base_out, "snow", fname))
        plot_cloud(lon, lat, cloud_pct, segs, f"Toplam Bulutluluk | {time_tag}", sub_tag, os.path.join(base_out, "cloud", fname))
        plot_oraj(lon, lat, oraj_pct, segs, f"Oraj İhtimali | {time_tag}", sub_tag, os.path.join(base_out, "oraj", fname))
        plot_temp_field(lon, lat, t850_c, np.arange(-20, 28, 2), np.arange(-20, 27, 4), "850 hPa Sıcaklık (°C)",
                        segs, f"850 hPa Sıcaklık | {time_tag}", sub_tag, os.path.join(base_out, "t850", fname), extra_iso=-8.0)
        plot_temp_field(lon, lat, dp2_c, np.arange(-16, 26, 2), np.arange(-16, 25, 4), "2m Çiğ Noktası (°C)",
                        segs, f"2m Çiğ Noktası (DP) | {time_tag}", sub_tag, os.path.join(base_out, "dp2m", fname))

        frames_meta.append({
            "file": fname,
            "lead": f"+{lead_h:02d}h",
            "utc": vdt.strftime("%d.%m.%Y %H:%M UTC"),
            "tsi": tsi.strftime("%H:%M TSİ"),
            "short": tsi.strftime("%H:%M"),
        })

    now_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    range_str = f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z – {end_dt.day} {AYLAR[end_dt.month]} {end_dt.strftime('%H')}Z"
    new_run = {
        "id": run_id,
        "label": f"{start_dt.day} {AYLAR_UZUN[start_dt.month]} {start_dt.year} {run_hour}Z ({range_str})",
        "resolution": "4 km",
        "boundary": f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z ICON-EU v1",
        "range": range_str,
        "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
        "params": [
            {"id": "t2m",   "name": "2m Sıcaklık",          "unit": "°C"},
            {"id": "rain",  "name": "Toplam Yağış",         "unit": "mm"},
            {"id": "snow",  "name": "Toplam Kar",           "unit": "mm"},
            {"id": "cloud", "name": "Toplam Bulutluluk",    "unit": "%"},
            {"id": "oraj",  "name": "Oraj İhtimali",        "unit": "%"},
            {"id": "t850",  "name": "850 hPa Sıcaklık",     "unit": "°C"},
            {"id": "dp2m",  "name": "2m Çiğ Noktası (DP)",  "unit": "°C"},
        ],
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
    runs = runs[:4]

    keep_ids = {r["id"] for r in runs}
    for entry in os.listdir(data_root):
        full_p = os.path.join(data_root, entry)
        if os.path.isdir(full_p) and entry not in keep_ids:
            shutil.rmtree(full_p, ignore_errors=True)

    with open(man_path, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, ensure_ascii=False, indent=2)
    print(f"Ege 4km (7 katman) haritalari ve manifest.json hazir ({len(runs)} kosu):", man_path)


if __name__ == "__main__":
    main()
