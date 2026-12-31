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

ANKARA_PLACES = [
    ("Ankara", 32.86, 39.93, True),
    ("Polatlı", 32.15, 39.58, False),
    ("Beypazarı", 31.92, 40.17, False),
    ("Kızılcahamam", 32.65, 40.47, False),
    ("Çubuk", 33.03, 40.24, False),
    ("Elmadağ", 33.23, 39.92, False),
    ("Gölbaşı", 32.80, 39.79, False),
    ("Haymana", 32.50, 39.43, False),
    ("Ş.Koçhisar", 33.54, 38.94, False),
    ("Bolu", 31.61, 40.73, False),
    ("Eskişehir", 30.52, 39.78, False),
    ("Çankırı", 33.62, 40.60, False),
    ("Kırıkkale", 33.51, 39.85, False),
    ("Kırşehir", 34.17, 39.15, False),
    ("Aksaray", 34.03, 38.37, False),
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

    for name, cx, cy, is_main in ANKARA_PLACES:
        if lon_min + 0.08 <= cx <= lon_max - 0.08 and lat_min + 0.08 <= cy <= lat_max - 0.08:
            ax.plot(cx, cy, "o", markersize=4.5 if is_main else 2.8,
                    color="#facc15" if is_main else "#e2e8f0",
                    markeredgecolor="#0f172a", markeredgewidth=0.6, zorder=7)
            ax.text(
                cx + 0.04, cy + 0.03, name,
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
    ax.text(0.01, -0.028, "AnadoluWRF | Ankara 3 km (ICON-EU)", transform=ax.transAxes,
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


def compute_sgwx(d_tot, d_sn, t2_c):
    out = np.zeros_like(d_tot, dtype=np.int16)
    wet = d_tot >= 0.1
    if not np.any(wet):
        return out
    snow_ratio = np.where(d_tot > 0.01, d_sn / np.maximum(d_tot, 1e-6), 0.0)
    is_snow = wet & ((snow_ratio >= 0.65) | ((d_sn >= 0.05) & (t2_c <= 0.8)))
    is_mix = wet & (~is_snow) & ((snow_ratio >= 0.2) | ((t2_c <= 2.2) & (d_sn >= 0.02)))
    is_rain = wet & (~is_snow) & (~is_mix)

    out[is_rain & (d_tot < 2.0)] = 1
    out[is_rain & (d_tot >= 2.0)] = 2
    out[is_mix] = 3
    out[is_snow & (d_tot < 1.2)] = 4
    out[is_snow & (d_tot >= 1.2)] = 5
    return out


def plot_sgwx(lon, lat, sgwx, segs, main_title, sub_title, out_path):
    levels = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    colors = ["#38bdf8", "#2563eb", "#f59e0b", "#c4b5fd", "#e879f9"]
    labels = ["Hafif Yağmur", "Orta/Kuvv. Yağmur", "KKY / Sulu Kar", "Hafif Kar", "Orta/Yoğun Kar"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, len(colors))

    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title)
    masked = np.ma.masked_less(sgwx, 1)
    cf = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=3)
    cb = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.02, ticks=[1, 2, 3, 4, 5])
    cb.ax.set_yticklabels(labels, color="#e2e8f0", fontsize=8.5)
    cb.set_label("Yağış Tipi & Şiddet (1s)", color="#e2e8f0", fontsize=9.5)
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
    data_root = os.path.join(site_dir, "ankara_data")
    base_out = os.path.join(data_root, run_id)
    for sub in ("sgwx", "t2m", "dp2m", "t850", "snow", "rain"):
        os.makedirs(os.path.join(base_out, sub), exist_ok=True)

    segs = load_geojson_segments(geojson_path)
    start_dt = datetime.strptime(f"{run_date}{run_hour}", "%Y%m%d%H")
    end_dt = start_dt + timedelta(hours=24)

    prev_tot = None
    prev_sn = None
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

        if prev_tot is None:
            d_tot = np.zeros_like(tot_rain)
            d_sn = np.zeros_like(snownc)
        else:
            d_tot = np.maximum(tot_rain - prev_tot, 0.0)
            d_sn = np.maximum(snownc - prev_sn, 0.0)
        prev_tot = tot_rain.copy()
        prev_sn = snownc.copy()

        tsi = vdt + timedelta(hours=3)
        fname = f"f{lead_h:02d}.webp"
        time_tag = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi.strftime('%H:%M TSİ')}) | +{lead_h:02d}h"
        sub_tag = f"Koşu: {start_dt.strftime('%d.%m.%Y %H')}Z ICON-EU → WRF 3 km"

        sgwx_map = compute_sgwx(d_tot, d_sn, t2_c)
        plot_sgwx(lon, lat, sgwx_map, segs, f"SGWX (Yağış Tipi) | {time_tag}", sub_tag, os.path.join(base_out, "sgwx", fname))
        plot_temp_field(lon, lat, t2_c, np.arange(-18, 34, 2), np.arange(-16, 33, 4), "2m Sıcaklık (°C)",
                        segs, f"2m Sıcaklık | {time_tag}", sub_tag, os.path.join(base_out, "t2m", fname))
        plot_temp_field(lon, lat, dp2_c, np.arange(-20, 26, 2), np.arange(-20, 25, 4), "2m Çiğ Noktası (°C)",
                        segs, f"2m Çiğ Noktası (DP) | {time_tag}", sub_tag, os.path.join(base_out, "dp2m", fname))
        plot_temp_field(lon, lat, t850_c, np.arange(-24, 28, 2), np.arange(-24, 27, 4), "850 hPa Sıcaklık (°C)",
                        segs, f"850 hPa Sıcaklık | {time_tag}", sub_tag, os.path.join(base_out, "t850", fname), extra_iso=-8.0)
        plot_snow(lon, lat, snownc, segs, f"Toplam Kar | {time_tag}", sub_tag, os.path.join(base_out, "snow", fname))
        plot_rain(lon, lat, tot_rain, segs, f"Toplam Yağış | {time_tag}", sub_tag, os.path.join(base_out, "rain", fname))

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
        "resolution": "3 km",
        "boundary": f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z ICON-EU v1",
        "range": range_str,
        "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
        "params": [
            {"id": "sgwx", "name": "SGWX (Yağış Tipi & Şiddet)", "unit": "tip"},
            {"id": "t2m",  "name": "2m Sıcaklık",                "unit": "°C"},
            {"id": "dp2m", "name": "2m Çiğ Noktası (DP)",        "unit": "°C"},
            {"id": "t850", "name": "850 hPa Sıcaklık",           "unit": "°C"},
            {"id": "snow", "name": "Toplam Kar",                 "unit": "mm"},
            {"id": "rain", "name": "Toplam Yağış",               "unit": "mm"},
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
    print(f"Ankara 3km (6 katman) haritalari ve manifest.json hazir ({len(runs)} kosu):", man_path)


if __name__ == "__main__":
    main()
