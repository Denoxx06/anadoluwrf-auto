import os, glob, json, shutil, urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Patch
from PIL import Image

AYLAR = ["", "Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
AYLAR_UZUN = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
              "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

MAJOR_CITIES = [
    ("İstanbul", 28.98, 41.01, (0, 12)),
    ("Ankara",   32.86, 39.93, (28, 6)),
    ("İzmir",    27.14, 38.42, (-22, -16)),
]

MINOR_CITIES = [
    ("Edirne", 26.56, 41.68), ("Tekirdağ", 27.51, 40.98), ("Çanakkale", 26.41, 40.15),
    ("Balıkesir", 27.88, 39.65), ("Bursa", 29.06, 40.18), ("Kocaeli", 29.92, 40.77),
    ("Bolu", 31.61, 40.73), ("Zonguldak", 31.79, 41.45), ("Kastamonu", 33.78, 41.38),
    ("Çankırı", 33.62, 40.60), ("Çorum", 34.95, 40.55), ("Yozgat", 34.81, 39.82),
    ("Eskişehir", 30.52, 39.78), ("Kütahya", 29.98, 39.42), ("Manisa", 27.43, 38.61),
    ("Uşak", 29.41, 38.68), ("Afyon", 30.54, 38.75), ("Aydın", 27.84, 37.85),
    ("Denizli", 29.09, 37.77), ("Isparta", 30.55, 37.76), ("Muğla", 28.36, 37.21),
    ("Antalya", 30.71, 36.89), ("Konya", 32.48, 37.87), ("Karaman", 33.22, 37.18),
    ("Aksaray", 34.03, 38.37), ("Mersin", 34.64, 36.81),
]

FORECAST_CITIES = [
    ("İstanbul",  28.98, 41.01),
    ("Ankara",    32.86, 39.93),
    ("İzmir",     27.14, 38.42),
    ("Bursa",     29.06, 40.18),
    ("Antalya",   30.71, 36.89),
    ("Konya",     32.48, 37.87),
    ("Eskişehir", 30.52, 39.78),
    ("Kocaeli",   29.92, 40.77),
    ("Bolu",      31.61, 40.73),
    ("Muğla",     28.36, 37.21),
    ("Kütahya",   29.98, 39.42),
    ("Afyon",     30.54, 38.75),
    ("Denizli",   29.09, 37.77),
    ("Balıkesir", 27.88, 39.65),
    ("Edirne",    26.56, 41.68),
    ("Zonguldak", 31.79, 41.45),
    ("Mersin",    34.64, 36.81),
    # Yeni eklenen 12 il
    ("Sakarya",   30.39, 40.77),
    ("Tekirdağ",  27.51, 40.98),
    ("Çanakkale", 26.41, 40.15),
    ("Manisa",    27.43, 38.61),
    ("Aydın",     27.84, 37.85),
    ("Uşak",      29.41, 38.68),
    ("Düzce",     31.16, 40.84),
    ("Kastamonu", 33.78, 41.38),
    ("Aksaray",   34.03, 38.37),
    ("Karaman",   33.22, 37.18),
    ("Kırıkkale", 33.51, 39.85),
    ("Isparta",   30.55, 37.76),
]

def fetch_icon_eu_data(city_grid, start_dt, end_dt):
    """Open-Meteo uzerinden ICON-EU 2m sicaklik ve bulutluluk (%) verilerini (UTC) toplu ceker."""
    result = {}
    if not city_grid:
        return result
    try:
        lats = ",".join(f"{cy:.4f}" for _, _, cy, _, _ in city_grid)
        lons = ",".join(f"{cx:.4f}" for _, cx, _, _, _ in city_grid)
        s_date = start_dt.strftime("%Y-%m-%d")
        e_date = end_dt.strftime("%Y-%m-%d")
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lats}&longitude={lons}"
            f"&hourly=temperature_2m,cloud_cover&models=icon_eu&timezone=UTC"
            f"&start_date={s_date}&end_date={e_date}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "AnadoluWRF/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        for (cname, _, _, _, _), item in zip(city_grid, items):
            hourly = item.get("hourly", {})
            times = hourly.get("time", [])
            temps = hourly.get("temperature_2m", [])
            clouds = hourly.get("cloud_cover", [])
            result[cname] = {
                "temp":  {t: v for t, v in zip(times, temps) if v is not None},
                "cloud": {t: v for t, v in zip(times, clouds) if v is not None},
            }
        print(f"ICON-EU 2m sicaklik ve bulutluluk alindi ({len(result)} sehir).")
    except Exception as e:
        print(f"UYARI: ICON-EU verisi cekilemedi ({e}), WRF T2/CLDFRA kullanilacak.")
    return result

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
                segs.append(np.array(ring))
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    segs.append(np.array(ring))
    return segs

def save_webp(fig, out_path, facecolor="#ffffff"):
    tmp_png = out_path + ".png"
    fig.savefig(tmp_png, dpi=135, bbox_inches="tight", pad_inches=0.12, facecolor=facecolor)
    plt.close(fig)
    Image.open(tmp_png).save(out_path, "WEBP", quality=85, method=4)
    os.remove(tmp_png)

def nearest_val(lon, lat, field, cx, cy):
    dist2 = (lat - cy) ** 2 + (lon - cx) ** 2
    iy, ix = np.unravel_index(np.argmin(dist2), dist2.shape)
    return float(field[iy, ix])

def smooth_2d(arr, passes=2):
    """Saf NumPy 3x3 Gauss benzeri yumusatma (ek kutuphane gerektirmez)."""
    out = arr.astype(np.float64, copy=True)
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            4.0 * p[1:-1, 1:-1]
            + 2.0 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            + 1.0 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        ) / 16.0
    return out

def interp_level_3d(p_3d, field_3d, target_pa):
    """3B WRF alanini log-basinc interpolasyonuyla hedef basinc seviyesine (Pa) indirger."""
    nz = p_3d.shape[0]
    above = p_3d < target_pa
    k_hi = np.clip(np.argmax(above, axis=0), 1, nz - 1)
    k_lo = k_hi - 1

    p_hi = np.take_along_axis(p_3d, k_hi[None, :, :], axis=0)[0]
    p_lo = np.take_along_axis(p_3d, k_lo[None, :, :], axis=0)[0]
    v_hi = np.take_along_axis(field_3d, k_hi[None, :, :], axis=0)[0]
    v_lo = np.take_along_axis(field_3d, k_lo[None, :, :], axis=0)[0]

    ln_lo = np.log(np.maximum(p_lo, 100.0))
    ln_hi = np.log(np.maximum(p_hi, 100.0))
    w = np.clip((ln_lo - np.log(target_pa)) / np.maximum(ln_lo - ln_hi, 1e-6), 0.0, 1.0)
    return v_lo + w * (v_hi - v_lo)

# --- BEYAZ TEMA ALT HARITA ---
def setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=True):
    fig, ax = plt.subplots(figsize=(10.5, 7.6), facecolor="#ffffff")
    ax.set_facecolor("#eef4fa")

    for s in segs:
        ax.plot(s[:, 0], s[:, 1], color="#334155", linewidth=0.65, alpha=0.9, zorder=4)

    xmin, xmax = float(lon.min()), float(lon.max())
    ymin, ymax = float(lat.min()), float(lat.max())
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.grid(True, linestyle="--", linewidth=0.45, color="#cbd5e1", alpha=0.8, zorder=3)
    ax.set_xlabel("Boylam (°D)", fontsize=9.5, color="#1e293b", labelpad=5)
    ax.set_ylabel("Enlem (°K)", fontsize=9.5, color="#1e293b", labelpad=5)
    ax.tick_params(colors="#334155", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.8)

    if draw_cities:
        for name, cx, cy in MINOR_CITIES:
            if xmin + 0.1 < cx < xmax - 0.1 and ymin + 0.1 < cy < ymax - 0.1:
                ax.plot(cx, cy, "o", color="#1e293b", markersize=2.0, zorder=6)
                ax.text(cx, cy + 0.08, name, fontsize=6.8, color="#64748b",
                        ha="center", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="#ffffff", ec="none", alpha=0.55))

        for name, cx, cy, (dx, dy) in MAJOR_CITIES:
            if xmin < cx < xmax and ymin < cy < ymax:
                ax.plot(cx, cy, "o", color="#be123c", markersize=4.5, zorder=7)
                ax.annotate(name, (cx, cy), xytext=(dx, dy), textcoords="offset points",
                            fontsize=8.5, fontweight="bold", color="#0f172a", ha="center",
                            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#9f1239", lw=1.1),
                            zorder=8)

    fig.suptitle(main_title, fontsize=13, fontweight="bold", color="#0f172a", y=0.97)
    ax.set_title(sub_title, fontsize=10, color="#475569", pad=12)
    fig.text(0.5, 0.015, footer, ha="center", fontsize=8, color="#94a3b8")
    return fig, ax

# --- RADAR, TOPLAM YAGIS VE KAR ICIN KOYU TEMA ---
def plot_colorbar_field(lon, lat, data, levels, colors, over_color, ticks, segs,
                        title_text, cbar_label, out_path):
    bg_outer = "#0b0f19"
    bg_map   = "#111827"

    fig, ax = plt.subplots(figsize=(10.5, 7.2), facecolor=bg_outer)
    ax.set_facecolor(bg_map)

    cmap = ListedColormap(colors)
    cmap.set_over(over_color)
    norm = BoundaryNorm(levels, cmap.N, clip=False)
    masked = np.ma.masked_less(data, levels[0])
    cs = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)

    for s in segs:
        ax.plot(s[:, 0], s[:, 1], color="#94a3b8", linewidth=0.6, alpha=0.8, zorder=4)

    ax.set_xlim(float(lon.min()), float(lon.max()))
    ax.set_ylim(float(lat.min()), float(lat.max()))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e293b")
        sp.set_linewidth(0.8)

    ax.set_title(title_text, fontsize=12.5, fontweight="bold", color="#f8fafc", pad=10)

    cbar = fig.colorbar(cs, ax=ax, orientation="vertical", fraction=0.032, pad=0.02, aspect=24)
    cbar.set_ticks(ticks)
    cbar.ax.tick_params(labelsize=8.5, colors="#e2e8f0")
    cbar.set_label(cbar_label, fontsize=9.5, color="#e2e8f0", labelpad=6)
    cbar.outline.set_edgecolor("#334155")

    save_webp(fig, out_path, facecolor=bg_outer)

def plot_conv_field(lon, lat, conv_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer)
    levels = [0.5, 1.5, 2.5, 3.5, 4.5]
    colors = ["#9eb9cc", "#2c5282", "#d57aa0", "#b81d52"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)
    masked = np.ma.masked_less(conv_map, 0.5)
    ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=2)

    handles = [
        Patch(facecolor="#9eb9cc", edgecolor="#334155", lw=0.6, label="Stratiform (Hafif <2 mm/sa)"),
        Patch(facecolor="#2c5282", edgecolor="#334155", lw=0.6, label="Stratiform (Kuvvetli ≥2 mm/sa)"),
        Patch(facecolor="#d57aa0", edgecolor="#334155", lw=0.6, label="Konvektif (Hafif <2 mm/sa)"),
        Patch(facecolor="#b81d52", edgecolor="#334155", lw=0.6, label="Konvektif (Kuvvetli ≥2 mm/sa)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1",
              fontsize=7.8, handlelength=1.6, columnspacing=1.2)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- SGWX (YAGIS TIPI VE SIDDETI) ---
def compute_sgwx_map(d_tot, d_sn, t2_c=None):
    sgwx = np.zeros_like(d_tot)
    has_p = d_tot >= 0.1
    if not np.any(has_p):
        return sgwx

    snow_ratio = np.where(has_p, d_sn / np.maximum(d_tot, 1e-6), 0.0)
    is_snow = has_p & (snow_ratio >= 0.70)
    is_mix  = has_p & (~is_snow) & (snow_ratio >= 0.15)
    is_rain = has_p & (~is_snow) & (~is_mix)

    inten = np.zeros_like(d_tot)
    inten[(d_tot >= 1.0) & (d_tot < 4.0)] = 1.0
    inten[d_tot >= 4.0] = 2.0

    sgwx[is_rain] = 1.0 + inten[is_rain]
    sgwx[is_mix]  = 4.0 + inten[is_mix]
    sgwx[is_snow] = 7.0 + inten[is_snow]
    return sgwx

def plot_sgwx_field(lon, lat, sgwx_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer)
    levels = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    colors = [
        "#bbf7d0", "#22c55e", "#15803d",
        "#fed7aa", "#f97316", "#c2410c",
        "#bae6fd", "#38bdf8", "#1d4ed8",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)
    masked = np.ma.masked_less(sgwx_map, 0.5)
    ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=2)

    handles = [
        Patch(facecolor="#bbf7d0", edgecolor="#334155", lw=0.6, label="Yağmur (Hafif)"),
        Patch(facecolor="#22c55e", edgecolor="#334155", lw=0.6, label="Yağmur (Orta)"),
        Patch(facecolor="#15803d", edgecolor="#334155", lw=0.6, label="Yağmur (Kuvvetli)"),
        Patch(facecolor="#fed7aa", edgecolor="#334155", lw=0.6, label="KKY (Hafif)"),
        Patch(facecolor="#f97316", edgecolor="#334155", lw=0.6, label="KKY (Orta)"),
        Patch(facecolor="#c2410c", edgecolor="#334155", lw=0.6, label="KKY (Kuvvetli)"),
        Patch(facecolor="#bae6fd", edgecolor="#334155", lw=0.6, label="Kar (Hafif)"),
        Patch(facecolor="#38bdf8", edgecolor="#334155", lw=0.6, label="Kar (Orta)"),
        Patch(facecolor="#1d4ed8", edgecolor="#334155", lw=0.6, label="Kar (Kuvvetli)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1",
              fontsize=7.6, handlelength=1.6, columnspacing=1.4)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- 10m RUZGAR VE ANI RUZGAR / HAMLE HARITASI ---
def plot_wind_field(lon, lat, speed_kmh, u10, v10, vmax, cbar_label, segs,
                    main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=False)
    wind_colors = [
        "#ffffff", "#e0f2fe", "#7dd3fc", "#38bdf8", "#06b6d4",
        "#10b981", "#84cc16", "#facc15", "#f97316", "#ef4444", "#a855f7", "#4c1d95"
    ]
    cmap = LinearSegmentedColormap.from_list("wrf_wind", wind_colors, N=256)
    levels = np.linspace(0, vmax, 25)
    cs = ax.contourf(lon, lat, speed_kmh, levels=levels, cmap=cmap, extend="max", zorder=2)

    step = max(3, min(lon.shape) // 26)
    ax.quiver(lon[::step, ::step], lat[::step, ::step],
              u10[::step, ::step], v10[::step, ::step],
              color="#334155", alpha=0.55, scale=220, width=0.0022,
              headwidth=3.5, headlength=4.5, zorder=5)

    xmin, xmax = float(lon.min()), float(lon.max())
    ymin, ymax = float(lat.min()), float(lat.max())

    for name, cx, cy in MINOR_CITIES:
        if xmin + 0.1 < cx < xmax - 0.1 and ymin + 0.1 < cy < ymax - 0.1:
            val = int(round(nearest_val(lon, lat, speed_kmh, cx, cy)))
            ax.plot(cx, cy, "o", color="#1e293b", markersize=2.0, zorder=6)
            ax.text(cx, cy + 0.08, f"{name}\n{val} km/s", fontsize=6.4, color="#1e293b",
                    ha="center", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="#cbd5e1", lw=0.5, alpha=0.82))

    for name, cx, cy, (dx, dy) in MAJOR_CITIES:
        if xmin < cx < xmax and ymin < cy < ymax:
            val = int(round(nearest_val(lon, lat, speed_kmh, cx, cy)))
            ax.plot(cx, cy, "o", color="#be123c", markersize=4.5, zorder=7)
            ax.annotate(f"{name}\n{val} km/s", (cx, cy), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.0, fontweight="bold", color="#0f172a", ha="center",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#9f1239", lw=1.1),
                        zorder=8)

    cbar = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.038, pad=0.08, aspect=34)
    cbar.set_ticks(np.arange(0, vmax + 1, 10))
    cbar.ax.tick_params(labelsize=8.5, colors="#1e293b")
    cbar.set_label(cbar_label, fontsize=8.8, color="#1e293b", labelpad=5)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- DENIZ SEVIYESI BASINCI (MSLP - hPa) HARITASI ---
def compute_mslp(psfc, hgt, t2_k, q2=None, t_low_k=None):
    if psfc is None or hgt is None or t2_k is None:
        return None
    t_ref = np.maximum(t2_k, 250.0)
    if t_low_k is not None:
        t_ref = np.maximum(t_ref, t_low_k + 1.5)
    tv = t_ref * (1.0 + 0.608 * np.maximum(q2, 0.0)) if q2 is not None else t_ref
    mslp_hpa = (psfc / 100.0) * np.power(1.0 + (0.0065 * np.maximum(hgt, 0.0)) / tv, 5.25588)
    return smooth_2d(mslp_hpa, passes=3)

def plot_mslp_field(lon, lat, mslp_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=True)
    levels = np.arange(996, 1038, 2)
    colors = [
        "#3b0764", "#4c1d95", "#3730a3", "#1d4ed8",
        "#2563eb", "#3b82f6", "#38bdf8", "#7dd3fc",
        "#bae6fd", "#e0f2fe", "#e5e7eb", "#fef9c3",
        "#fde047", "#facc15", "#fbbf24", "#fb923c",
        "#f97316", "#ea580c", "#dc2626", "#991b1b"
    ]
    cmap = ListedColormap(colors)
    cmap.set_under("#2e054e")
    cmap.set_over("#7f1d1d")
    norm = BoundaryNorm(levels, cmap.N, clip=False)

    cs = ax.contourf(lon, lat, mslp_map, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    try:
        iso = ax.contour(lon, lat, mslp_map, levels=levels, colors="#1e293b",
                         linewidths=0.75, alpha=0.85, zorder=5)
        ax.clabel(iso, inline=True, fontsize=7.5, fmt="%d", colors="#1e293b")
    except Exception:
        pass

    # Alcak (A) ve Yuksek (Y) basinc merkezleri
    pad = 4 if (mslp_map.shape[0] > 12 and mslp_map.shape[1] > 12) else 0
    sub = mslp_map[pad:-pad, pad:-pad] if pad > 0 else mslp_map
    iy_min, ix_min = np.unravel_index(np.argmin(sub), sub.shape)
    iy_max, ix_max = np.unravel_index(np.argmax(sub), sub.shape)
    iy_min += pad; ix_min += pad
    iy_max += pad; ix_max += pad

    min_val = int(round(float(mslp_map[iy_min, ix_min])))
    max_val = int(round(float(mslp_map[iy_max, ix_max])))
    lon_min, lat_min = float(lon[iy_min, ix_min]), float(lat[iy_min, ix_min])
    lon_max, lat_max = float(lon[iy_max, ix_max]), float(lat[iy_max, ix_max])

    if np.hypot(lon_max - lon_min, lat_max - lat_min) > 0.6:
        ax.text(lon_min, lat_min, f"A\n{min_val}", fontsize=8.5, fontweight="bold",
                color="#1d4ed8", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.25", fc="#ffffff", ec="#2563eb", lw=1.6, alpha=0.95))
        ax.text(lon_max, lat_max, f"Y\n{max_val}", fontsize=8.5, fontweight="bold",
                color="#b91c1c", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.25", fc="#ffffff", ec="#b91c1c", lw=1.6, alpha=0.95))

    cbar = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.038, pad=0.08, aspect=34)
    cbar.set_ticks([996, 1004, 1012, 1016, 1020, 1028, 1036])
    cbar.ax.tick_params(labelsize=8.3, colors="#1e293b")
    cbar.set_label("Deniz Seviyesi Basıncı — MSLP (hPa | İzobar aralığı: 2 hPa)",
                   fontsize=8.5, color="#1e293b", labelpad=5)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- ORAJ / GOK GURULTULU SAGANAK IHTIMALI (%) HARITASI ---
def compute_oraj_prob(p_3d, t_pert_3d, qv_3d, d_c, d_tot, refl, qgraup_max_gkg=None, w_max=None):
    if p_3d is None or t_pert_3d is None or qv_3d is None:
        return np.zeros_like(d_tot)

    t_c_3d = (t_pert_3d + 300.0) * np.power(p_3d / 100000.0, 0.2854) - 273.15

    t850 = interp_level_3d(p_3d, t_c_3d, 85000.0)
    t700 = interp_level_3d(p_3d, t_c_3d, 70000.0)
    t500 = interp_level_3d(p_3d, t_c_3d, 50000.0)

    q850 = np.maximum(interp_level_3d(p_3d, qv_3d, 85000.0), 1e-6)
    q700 = np.maximum(interp_level_3d(p_3d, qv_3d, 70000.0), 1e-6)

    def _dewpoint_c(q, p_hpa, tc):
        e = np.maximum((q * p_hpa) / (0.622 + q), 1e-4)
        ln_e = np.log(e / 6.112)
        td = (243.5 * ln_e) / np.maximum(17.67 - ln_e, 1e-3)
        return np.minimum(td, tc)

    td850 = _dewpoint_c(q850, 850.0, t850)
    td700 = _dewpoint_c(q700, 700.0, t700)

    # Kararsizlik: K-Indeksi ve 850-500 hPa dikey sicaklik farki (kis orajlari dahil)
    ki = (t850 - t500) + td850 - (t700 - td700)
    lapse = t850 - t500
    s_ki = np.clip((ki - 18.0) / 20.0, 0.0, 1.0) * 35.0
    s_lp = np.clip((lapse - 22.0) / 10.0, 0.0, 1.0) * 28.0
    instab = np.maximum(s_ki, s_lp)

    # Konvektif tetikleyiciler: konvektif yagis, radar, graupel / dusey hiz
    s_dc  = np.clip(d_c / 3.5, 0.0, 1.0) * 35.0
    s_ref = np.clip((refl - 25.0) / 25.0, 0.0, 1.0) * 30.0

    if qgraup_max_gkg is not None:
        s_grp = np.clip(qgraup_max_gkg / 0.6, 0.0, 1.0) * 25.0
        act_grp = qgraup_max_gkg / 0.06
    elif w_max is not None:
        s_grp = np.clip((w_max - 0.35) / 1.5, 0.0, 1.0) * 20.0
        act_grp = (w_max - 0.25) / 0.6
    else:
        s_grp = np.zeros_like(d_tot)
        act_grp = np.zeros_like(d_tot)

    active = np.clip(np.maximum.reduce([
        d_c / 0.25,
        (refl - 18.0) / 15.0,
        act_grp,
        np.where((d_tot >= 0.15) & (lapse >= 24.0), 0.55, 0.0)
    ]), 0.0, 1.0)

    prob = instab * (0.20 + 0.80 * active) + s_dc + s_ref + s_grp
    prob = np.where((active < 0.08) & (ki < 25.0), prob * 0.25, prob)
    prob = np.clip(prob, 0.0, 100.0)

    if prob.shape[0] > 10 and prob.shape[1] > 10:
        prob[:3, :] = 0.0; prob[-3:, :] = 0.0
        prob[:, :3] = 0.0; prob[:, -3:] = 0.0

    return np.clip(smooth_2d(prob, passes=1), 0.0, 100.0)

def plot_oraj_field(lon, lat, oraj_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=False)
    levels = [10, 20, 30, 45, 60, 75, 90, 100]
    colors = ["#fef08a", "#fde047", "#facc15", "#fb923c", "#f97316", "#dc2626", "#7e22ce"]
    cmap = ListedColormap(colors)
    cmap.set_over("#581c87")
    norm = BoundaryNorm(levels, cmap.N, clip=False)

    if np.any(oraj_map >= 10.0):
        masked = np.ma.masked_less(oraj_map, 10.0)
        ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)

    xmin, xmax = float(lon.min()), float(lon.max())
    ymin, ymax = float(lat.min()), float(lat.max())

    for name, cx, cy in MINOR_CITIES:
        if xmin + 0.1 < cx < xmax - 0.1 and ymin + 0.1 < cy < ymax - 0.1:
            val = int(round(nearest_val(lon, lat, oraj_map, cx, cy)))
            txt = f"{name}\n%{val}" if val >= 10 else name
            fw = "bold" if val >= 10 else "normal"
            col = "#0f172a" if val >= 10 else "#475569"
            ax.plot(cx, cy, "o", color="#1e293b", markersize=2.0, zorder=6)
            ax.text(cx, cy + 0.08, txt, fontsize=6.5, fontweight=fw, color=col,
                    ha="center", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.72))

    for name, cx, cy, (dx, dy) in MAJOR_CITIES:
        if xmin < cx < xmax and ymin < cy < ymax:
            val = int(round(nearest_val(lon, lat, oraj_map, cx, cy)))
            txt = f"{name}\n%{val}" if val >= 10 else name
            ax.plot(cx, cy, "o", color="#be123c", markersize=4.5, zorder=7)
            ax.annotate(txt, (cx, cy), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.2, fontweight="bold", color="#0f172a", ha="center",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#9f1239", lw=1.1),
                        zorder=8)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.038, pad=0.08, aspect=34,
                        extend="max", ticks=levels, spacing="uniform")
    cbar.ax.tick_params(labelsize=8.3, colors="#1e293b")
    cbar.set_label("Oraj / Gök Gürültülü Sağanak İhtimali (% | 9 km WRF-ARW)",
                   fontsize=8.5, color="#1e293b", labelpad=5)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- BULUT TURU HARITASI (Ci/Cs, As/Ac, St/Sc/Cu, Ns, Cb) ---
def compute_cloud_type(cldfra_3d, p_3d, d_c, d_tot, refl):
    ct = np.zeros_like(d_tot)
    if cldfra_3d is None or p_3d is None:
        return ct
    p_hpa = p_3d / 100.0
    low_c  = np.max(np.where(p_hpa > 680.0, cldfra_3d, 0.0), axis=0)
    mid_c  = np.max(np.where((p_hpa <= 680.0) & (p_hpa >= 440.0), cldfra_3d, 0.0), axis=0)
    high_c = np.max(np.where(p_hpa < 440.0, cldfra_3d, 0.0), axis=0)

    ct[high_c >= 0.30] = 1.0
    ct[mid_c >= 0.35]  = 2.0
    ct[low_c >= 0.35]  = 3.0
    is_thick = ((low_c >= 0.45) & (mid_c >= 0.45)) | ((low_c + mid_c + high_c) >= 1.50) | (d_tot >= 0.25)
    ct[is_thick] = 4.0
    is_cb = (d_c >= 0.15) | ((refl >= 32.0) & (high_c >= 0.25) & (low_c >= 0.25))
    ct[is_cb] = 5.0
    return ct

def plot_cloudtype_field(lon, lat, ct_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=True)
    levels = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    colors = ["#7dd3fc", "#818cf8", "#fbbf24", "#475569", "#e11d48"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)
    masked = np.ma.masked_less(ct_map, 0.5)
    ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, zorder=2)

    handles = [
        Patch(facecolor="#7dd3fc", edgecolor="#334155", lw=0.6, label="Yüksek (Ci/Cs)"),
        Patch(facecolor="#818cf8", edgecolor="#334155", lw=0.6, label="Orta (As/Ac)"),
        Patch(facecolor="#fbbf24", edgecolor="#334155", lw=0.6, label="Alçak (St/Sc/Cu)"),
        Patch(facecolor="#475569", edgecolor="#334155", lw=0.6, label="Kalın / Çok Katmanlı (Ns)"),
        Patch(facecolor="#e11d48", edgecolor="#334155", lw=0.6, label="Konvektif (Cb)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=5, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1",
              fontsize=7.5, handlelength=1.4, columnspacing=1.0)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- 500 hPa (~5.5 km) BAGIL NEM HARITASI (%) ---
def compute_rh500(p_3d, t_pert_3d, qv_3d):
    if p_3d is None or t_pert_3d is None or qv_3d is None:
        return None
    t_k = (t_pert_3d + 300.0) * np.power(p_3d / 100000.0, 0.2854)
    es = 611.2 * np.exp(17.67 * (t_k - 273.15) / np.maximum(t_k - 29.65, 1.0))
    ws = 0.622 * es / np.maximum(p_3d - es, 100.0)
    rh_3d = np.clip((qv_3d / np.maximum(ws, 1e-6)) * 100.0, 0.0, 100.0)
    return np.clip(interp_level_3d(p_3d, rh_3d, 50000.0), 0.0, 100.0)

def plot_rh500_field(lon, lat, rh500_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=False)
    levels = [0, 20, 35, 50, 60, 70, 80, 90, 95, 100]
    colors = [
        "#6b3e00", "#b27222", "#d8b664", "#f5e6ba",
        "#c7ece8", "#77c9bc", "#32988d", "#006658", "#003c30"
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    cs = ax.contourf(lon, lat, rh500_map, levels=levels, cmap=cmap, norm=norm, zorder=2)

    try:
        ax.contour(lon, lat, rh500_map, levels=[80.0], colors="#064e3b",
                   linewidths=0.9, linestyles="--", zorder=5)
    except Exception:
        pass

    xmin, xmax = float(lon.min()), float(lon.max())
    ymin, ymax = float(lat.min()), float(lat.max())

    for name, cx, cy in MINOR_CITIES:
        if xmin + 0.1 < cx < xmax - 0.1 and ymin + 0.1 < cy < ymax - 0.1:
            val = int(round(nearest_val(lon, lat, rh500_map, cx, cy)))
            ax.plot(cx, cy, "o", color="#1e293b", markersize=2.0, zorder=6)
            ax.text(cx, cy + 0.08, f"{name}\n(%{val})", fontsize=6.4, color="#1e293b",
                    ha="center", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="#94a3b8", lw=0.5, alpha=0.86))

    for name, cx, cy, (dx, dy) in MAJOR_CITIES:
        if xmin < cx < xmax and ymin < cy < ymax:
            val = int(round(nearest_val(lon, lat, rh500_map, cx, cy)))
            ax.plot(cx, cy, "o", color="#be123c", markersize=4.5, zorder=7)
            ax.annotate(f"{name}\n(%{val})", (cx, cy), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.0, fontweight="bold", color="#0f172a", ha="center",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#9f1239", lw=1.1),
                        zorder=8)

    cbar = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.038, pad=0.08, aspect=34,
                        spacing="uniform")
    cbar.set_ticks(levels)
    cbar.ax.tick_params(labelsize=8.2, colors="#1e293b")
    cbar.set_label("500 hPa (~5.5 km) Bağıl Nem (% | <35%: Kuru | 60-80%: Nemli | ≥80% [Kesikli]: Bulut / Doygun)",
                   fontsize=8.2, color="#1e293b", labelpad=5)
    save_webp(fig, out_path, facecolor="#ffffff")

# --- HAVA KIRLILIGI BIRIKIM RISKI HARITASI (0-100 INDEKS) ---
def compute_aqi_risk(pblh, wind_kmh, inv_c, rh2, d_tot):
    s_pbl = np.clip((1200.0 - pblh) / 1000.0, 0.0, 1.0) * 35.0
    s_wnd = np.clip((25.0 - wind_kmh) / 22.0, 0.0, 1.0) * 30.0
    s_inv = np.clip((inv_c + 1.0) / 4.0, 0.0, 1.0) * 20.0
    s_rh  = np.clip((rh2 - 50.0) / 45.0, 0.0, 1.0) * 15.0
    wash  = np.clip(d_tot * 18.0, 0.0, 45.0)
    return np.clip(s_pbl + s_wnd + s_inv + s_rh - wash, 0.0, 100.0)

def aqi_short_label(val):
    if val < 20: return "Temiz"
    if val < 35: return "Az Risk"
    if val < 55: return "Orta"
    if val < 75: return "Yüksek"
    if val < 90: return "Ç.Yüksek"
    return "Kritik"

def plot_aqi_field(lon, lat, aqi_map, inv_c, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer, draw_cities=False)
    levels = [0, 20, 35, 55, 75, 90, 100]
    colors = ["#22c55e", "#a3e635", "#facc15", "#f97316", "#dc2626", "#7e22ce"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    cs = ax.contourf(lon, lat, aqi_map, levels=levels, cmap=cmap, norm=norm, zorder=2)

    if inv_c is not None:
        try:
            ax.contour(lon, lat, inv_c, levels=[1.0], colors="#0f172a",
                       linewidths=0.9, linestyles="--", zorder=5)
        except Exception:
            pass

    xmin, xmax = float(lon.min()), float(lon.max())
    ymin, ymax = float(lat.min()), float(lat.max())

    for name, cx, cy in MINOR_CITIES:
        if xmin + 0.1 < cx < xmax - 0.1 and ymin + 0.1 < cy < ymax - 0.1:
            val = int(round(nearest_val(lon, lat, aqi_map, cx, cy)))
            lbl = aqi_short_label(val)
            ax.plot(cx, cy, "o", color="#1e293b", markersize=2.0, zorder=6)
            ax.text(cx, cy + 0.08, f"{name}\n({lbl} | {val})", fontsize=6.2, color="#1e293b",
                    ha="center", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="#94a3b8", lw=0.5, alpha=0.85))

    for name, cx, cy, (dx, dy) in MAJOR_CITIES:
        if xmin < cx < xmax and ymin < cy < ymax:
            val = int(round(nearest_val(lon, lat, aqi_map, cx, cy)))
            lbl = aqi_short_label(val)
            ax.plot(cx, cy, "o", color="#be123c", markersize=4.5, zorder=7)
            ax.annotate(f"{name}\n({lbl} | {val})", (cx, cy), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.8, fontweight="bold", color="#0f172a", ha="center",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#9f1239", lw=1.1),
                        zorder=8)

    cbar = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.038, pad=0.08, aspect=34)
    cbar.set_ticks([10, 27.5, 45, 65, 82.5, 95])
    cbar.set_ticklabels([
        "Temiz\n(Düşük Risk)", "Az Riskli\n(İyi Dağılım)", "Orta\n(Sınırlı Dağılım)",
        "Yüksek\n(Hassas Gruplar)", "Çok Yüksek\n(Kirlilik Birikimi)", "Kritik\n(Yoğun Terselme)"
    ])
    cbar.ax.tick_params(labelsize=7.5, colors="#1e293b")
    cbar.set_label("Meteorolojik Kirlilik Birikim İndeksi (0–100  |  Siyah Kesikli: Güçlü İnversiyon ≥ +1.0°C)",
                   fontsize=8.2, color="#1e293b", labelpad=5)
    save_webp(fig, out_path, facecolor="#ffffff")

def plot_t2m_field(lon, lat, t2_c, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer)
    levels = [-20, -16, -12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 38]
    colors = [
        "#4c1d95", "#6d28d9", "#7c3aed", "#1e3a8a", "#1d4ed8", "#2563eb", "#38bdf8",
        "#7dd3fc", "#bae6fd", "#a7f3d0", "#6ee7b7", "#34d399", "#86efac", "#bef264",
        "#fef08a", "#fde047", "#facc15", "#fbbf24", "#fb923c", "#f97316", "#ea580c",
        "#ef4444", "#dc2626", "#991b1b",
    ]
    cmap = ListedColormap(colors)
    cmap.set_under("#2e1065")
    cmap.set_over("#450a0a")
    norm = BoundaryNorm(levels, cmap.N, clip=False)

    cs = ax.contourf(lon, lat, t2_c, levels=levels, cmap=cmap, norm=norm, extend="both", alpha=0.88, zorder=2)

    if float(np.nanmin(t2_c)) <= 0.0 <= float(np.nanmax(t2_c)):
        cs0 = ax.contour(lon, lat, t2_c, levels=[0.0], colors=["#0f172a"], linewidths=1.2, linestyles="--", zorder=3)
        ax.clabel(cs0, fmt="0°C", fontsize=8, inline=True)

    cbar = fig.colorbar(cs, ax=ax, orientation="vertical", fraction=0.032, pad=0.02, aspect=24)
    cbar.set_ticks([-20, -12, -8, -4, 0, 4, 8, 12, 16, 20, 24, 28, 34, 38])
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label("2m Sıcaklık (°C)", fontsize=9.5, labelpad=6)

    save_webp(fig, out_path, facecolor="#ffffff")


def plot_graupel_field(lon, lat, qgraup_gkg, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer)
    data = np.maximum(np.nan_to_num(qgraup_gkg, nan=0.0), 0.0)
    levels = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    colors = [
        "#bae6fd", "#38bdf8", "#0284c7", "#2dd4bf", "#a3e635",
        "#facc15", "#fb923c", "#ef4444", "#c026d3", "#7e22ce",
    ]
    cmap = ListedColormap(colors)
    cmap.set_over("#4c1d95")
    norm = BoundaryNorm(levels, cmap.N, clip=False)

    cs = ax.contourf(lon, lat, data, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=2)

    if float(np.max(data)) < levels[0]:
        ax.text(
            0.5, 0.5, "Bu saatte belirgin graupel yok (< 0.02 g/kg)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=10.5, color="#334155",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
            zorder=5,
        )

    cbar = fig.colorbar(cs, ax=ax, orientation="vertical", fraction=0.032, pad=0.02, aspect=24)
    cbar.set_ticks(levels)
    cbar.set_ticklabels([f"{v:g}" for v in levels])
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("Bulut İçi Maks. Graupel — QGRAUP (g/kg)", fontsize=9.0, labelpad=6)

    save_webp(fig, out_path, facecolor="#ffffff")


FOG_LABEL_CITIES = {
    "Edirne", "İstanbul", "Zonguldak", "Kastamonu",
    "Çanakkale", "Bursa", "Bolu", "Ankara",
    "Eskişehir", "İzmir", "Afyon", "Denizli",
    "Konya", "Muğla", "Antalya", "Mersin",
}


def _fog_cat_label(val):
    if val >= 85.0:
        return "Sis"
    if val >= 70.0:
        return "Y.Pus"
    if val >= 55.0:
        return "O.Pus"
    if val >= 40.0:
        return "H.Pus"
    if val >= 20.0:
        return "Z.Eğilim"
    return "Açık"


def _draw_geo_segs(ax, segs, color="#0f172a", lw=0.65, zorder=4):
    for seg in segs:
        if isinstance(seg, tuple) and len(seg) == 2 and hasattr(seg[0], "__len__"):
            ax.plot(seg[0], seg[1], color=color, linewidth=lw, zorder=zorder)
        else:
            arr = np.asarray(seg)
            if arr.ndim == 2 and arr.shape[1] == 2:
                ax.plot(arr[:, 0], arr[:, 1], color=color, linewidth=lw, zorder=zorder)
            elif arr.ndim == 2 and arr.shape[0] == 2:
                ax.plot(arr[0], arr[1], color=color, linewidth=lw, zorder=zorder)


def compute_fog_index(
    t2_c, rh2, wind_kmh, pblh,
    inv_500=None, qc_low_gkg=None, d_tot=None, landmask=None
):
    t_s = np.nan_to_num(np.asarray(t2_c, dtype=float), nan=5.0)
    rh_s = np.clip(np.nan_to_num(np.asarray(rh2, dtype=float), nan=65.0), 1.0, 100.0)
    w_s = (
        np.clip(np.nan_to_num(np.asarray(wind_kmh, dtype=float), nan=8.0), 0.0, 150.0)
        if wind_kmh is not None else np.full_like(t_s, 8.0)
    )
    pblh_s = (
        np.clip(np.nan_to_num(np.asarray(pblh, dtype=float), nan=500.0), 0.0, 5000.0)
        if pblh is not None else np.full_like(t_s, 500.0)
    )

    # Magnus ile 2m ciy noktasi ve T2-Td2 acigi
    gamma = np.log(rh_s / 100.0) + (17.625 * t_s) / (243.04 + t_s)
    td_c = (243.04 * gamma) / np.maximum(17.625 - gamma, 1e-6)
    spread = np.maximum(t_s - td_c, 0.0)

    s_rh = np.clip((rh_s - 60.0) / 38.0, 0.0, 1.0) * 30.0
    s_spread = np.clip((6.0 - spread) / 6.0, 0.0, 1.0) * 25.0
    s_wind = np.clip((28.0 - w_s) / 22.0, 0.0, 1.0) * 18.0
    s_pblh = np.clip((900.0 - pblh_s) / 780.0, 0.0, 1.0) * 12.0

    s_inv = (
        np.clip(np.nan_to_num(np.asarray(inv_500, dtype=float), nan=0.0) / 4.0, 0.0, 1.0) * 10.0
        if inv_500 is not None else np.zeros_like(t_s)
    )
    s_qc = (
        np.clip(np.nan_to_num(np.asarray(qc_low_gkg, dtype=float), nan=0.0) / 0.15, 0.0, 1.0) * 20.0
        if qc_low_gkg is not None else np.zeros_like(t_s)
    )
    rain_damp = (
        np.where(np.nan_to_num(np.asarray(d_tot, dtype=float), nan=0.0) >= 2.5, 10.0, 0.0)
        if d_tot is not None else np.zeros_like(t_s)
    )

    score = np.clip(s_rh + s_spread + s_wind + s_pblh + s_inv + s_qc - rain_damp, 0.0, 100.0)

    if landmask is not None:
        lm = np.asarray(landmask, dtype=float)
        score = np.where(lm >= 0.5, score, np.nan)
    return score


def plot_fog_field(lon, lat, fog_idx, t2_c, segs, city_grid, main_title, sub_title, footer, out_path, landmask=None):
    import matplotlib.patheffects as pe
    from matplotlib.colorbar import ColorbarBase

    levels = [0, 20, 40, 55, 70, 85, 100]
    colors = ["#fbfcfe", "#cfe5f2", "#fde97b", "#f5ae19", "#be75f0", "#6c1ea3"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N, clip=True)

    fig = plt.figure(figsize=(10.8, 8.2), facecolor="#f6f8fb")
    ax = fig.add_axes([0.10, 0.215, 0.80, 0.635], facecolor="#ffffff")

    fig.text(0.5, 0.942, main_title, ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.896, sub_title, ha="center", va="center", fontsize=10.6, color="#475569")

    fog_plot = np.where(np.isfinite(fog_idx), np.clip(fog_idx, 0.0, 100.0), np.nan)
    ax.contourf(lon, lat, fog_plot, levels=levels, cmap=cmap, norm=norm, extend="neither", zorder=2)

    # Mor duz cizgi: Yogun Pus / Sis esigi (70)
    finite_fog = fog_plot[np.isfinite(fog_plot)]
    if finite_fog.size and float(np.min(finite_fog)) < 70.0 < float(np.max(finite_fog)):
        ax.contour(lon, lat, fog_plot, levels=[70.0], colors=["#6c1ea3"], linewidths=0.95, linestyles="-", zorder=3.2)

    # Mavi kesikli cizgi: 0 C (Kiragi / Donan Pus siniri)
    if t2_c is not None:
        t_arr = np.asarray(t2_c, dtype=float)
        fin_t = t_arr[np.isfinite(t_arr)]
        if fin_t.size and float(np.min(fin_t)) <= 0.0 <= float(np.max(fin_t)):
            ax.contour(lon, lat, t_arr, levels=[0.0], colors=["#0284c7"], linewidths=1.15, linestyles="--", zorder=3.5)

    _draw_geo_segs(ax, segs, color="#0f172a", lw=0.65, zorder=4)

    # Sehir noktalari ve etiketler (Ankara vurgulu)
    stroke = [pe.withStroke(linewidth=2.3, foreground="#ffffff")]
    ank_txt = None
    best_city = None
    best_val = -1.0

    for cname, cx, cy, iy, ix in city_grid:
        val = float(fog_idx[iy, ix]) if np.isfinite(fog_idx[iy, ix]) else None
        if val is not None and val > best_val:
            best_val = val
            best_city = (cname, val)
        if cname == "Ankara" and val is not None:
            ank_txt = f"Ankara: {_fog_cat_label(val)} (%{int(round(val))})"

        if cname == "Ankara":
            ax.scatter([cx], [cy], s=40, facecolor="#0f172a", edgecolor="#ffffff", linewidth=1.2, zorder=6)
            ax.annotate(
                "Ankara", (cx, cy), xytext=(7, 5), textcoords="offset points",
                fontsize=8.3, fontweight="bold", color="#0f172a", zorder=7,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#0f172a", linewidth=0.9, alpha=0.95),
            )
        elif cname in FOG_LABEL_CITIES:
            ax.scatter([cx], [cy], s=11, facecolor="#0f172a", edgecolor="#ffffff", linewidth=0.6, zorder=5)
            ax.annotate(
                cname, (cx, cy), xytext=(4, 3), textcoords="offset points",
                fontsize=7.3, fontweight="bold", color="#0f172a", path_effects=stroke, zorder=6,
            )

    # Sol ust ozet rozeti
    if landmask is not None:
        land_vals = fog_idx[np.asarray(landmask, dtype=float) >= 0.5]
        land_vals = land_vals[np.isfinite(land_vals)]
    else:
        land_vals = finite_fog
    pct_dense = (100.0 * float(np.sum(land_vals >= 70.0)) / land_vals.size) if land_vals.size else 0.0

    summary_parts = [f"Kara Yoğun Pus/Sis Alanı: %{pct_dense:.1f}"]
    if ank_txt:
        summary_parts.append(ank_txt)
    if best_city:
        summary_parts.append(f"En Riskli: {best_city[0]} ({_fog_cat_label(best_city[1])})")

    ax.text(
        0.015, 0.978, "  |  ".join(summary_parts),
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.2, fontweight="bold", color="#0f172a", zorder=8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", edgecolor="#475569", linewidth=0.85, alpha=0.94),
    )

    ax.set_xlim(float(np.nanmin(lon)), float(np.nanmax(lon)))
    ax.set_ylim(float(np.nanmin(lat)), float(np.nanmax(lat)))
    ax.set_aspect(1.0 / max(np.cos(np.radians(float(np.nanmean(lat)))), 0.1))
    ax.grid(True, linestyle="--", linewidth=0.55, color="#94a3b8", alpha=0.45, zorder=1)
    ax.set_xlabel("Boylam (°D)", fontsize=9.8, color="#1e293b", labelpad=5)
    ax.set_ylabel("Enlem (°K)", fontsize=9.8, color="#1e293b", labelpad=5)
    ax.tick_params(labelsize=8.6, colors="#334155")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e293b")
        sp.set_linewidth(0.95)

    # Yatay 6 esit bolmeli renk cubugu (altta)
    cax = fig.add_axes([0.11, 0.118, 0.78, 0.025])
    eq_norm = BoundaryNorm([0, 1, 2, 3, 4, 5, 6], cmap.N)
    cb = ColorbarBase(cax, cmap=cmap, norm=eq_norm, orientation="horizontal", ticks=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    cb.set_ticklabels([
        "Açık\n(>10 km)",
        "Zayıf Eğilim\n(7–10 km)",
        "Hafif Pus\n(5–7 km)",
        "Orta Pus\n(2–5 km)",
        "Yoğun Pus\n(1–2 km)",
        "Sis\n(<1 km)",
    ])
    cb.ax.tick_params(length=0, labelsize=8.3, pad=4, colors="#0f172a")
    cb.outline.set_edgecolor("#334155")
    cb.outline.set_linewidth(0.85)

    # Aciklama satiri ve alt bilgi satiri (cakismadan ayrik)
    fig.text(
        0.5, 0.044,
        "Pus / Sis İndeksi  —  Mavi Kesikli: 0°C (Kırağı / Donan Pus Sınırı)  |  Mor Düz: Yoğun Pus/Sis Eşiği (70)  |  Görüş yaklaşık",
        ha="center", va="center", fontsize=8.0, color="#1e293b",
    )
    fig.text(0.5, 0.017, footer, ha="center", va="center", fontsize=7.6, color="#64748b")

    save_webp(fig, out_path, facecolor="#f6f8fb")


def main():
    run_date = os.environ["RUN_DATE"]
    run_hour = os.environ["RUN_HOUR"]
    wrf_dir  = os.environ.get("WRF_DIR", ".")
    site_dir = os.environ.get("SITE_DIR", "site")
    geo_path = os.environ.get("GEOJSON_PATH", "config/tr_iller.geojson")

    files = sorted(glob.glob(os.path.join(wrf_dir, "wrfout_d01_*")))
    if not files:
        raise RuntimeError("wrfout_d01_* bulunamadi!")

    start_dt = datetime.strptime(f"{run_date}{run_hour}", "%Y%m%d%H")
    end_dt   = start_dt + timedelta(hours=24)
    run_id   = f"{run_date}_{run_hour}z_00_24"

    base_out = os.path.join(site_dir, "data", run_id)
    for p in ["radar", "rain", "snow", "t2m", "fog", "sgwx", "conv", "wind", "gust",
              "mslp", "oraj", "graupel", "cloudtype", "rh500", "aqi"]:
        os.makedirs(os.path.join(base_out, p), exist_ok=True)

    segs = load_geojson_segments(geo_path)

    radar_lv = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    radar_cl = ["#38bdf8", "#0284c7", "#22c55e", "#16a34a", "#a3e635", "#facc15",
                "#f59e0b", "#f97316", "#ef4444", "#dc2626", "#d946ef"]
    radar_tk = [5, 15, 25, 35, 45, 55]

    rain_lv  = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0]
    rain_cl  = ["#bae6fd", "#38bdf8", "#0284c7", "#22c55e", "#eab308",
                "#f97316", "#ef4444", "#b91c1c", "#7e22ce"]
    rain_tk  = [2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0]

    snow_lv  = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0]
    snow_cl  = ["#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#3b82f6",
                "#6366f1", "#8b5cf6", "#a855f7", "#d946ef"]
    snow_tk  = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0]

    boundary_str = f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z ECMWF IFS 0.25°"
    base_footer  = f"Başlangıç: {start_dt.strftime('%Y-%m-%d %H:%M UTC')}  |  Sınır Verisi: {boundary_str}"

    frames_meta = []
    prev_rainnc = None
    prev_rainc  = None
    prev_snownc = None

    city_grid = []
    city_series = {}
    icon_data = {}

    for idx, fp in enumerate(files):
        try:
            ds = nc.Dataset(fp)
        except Exception as e:
            print(f"UYARI: {fp} okunamadi, atlandi ({e})")
            continue

        lat = np.array(ds.variables["XLAT"][0, :, :])
        lon = np.array(ds.variables["XLONG"][0, :, :])
        t_str = "".join(c.decode("utf-8") for c in ds.variables["Times"][0])
        vdt = datetime.strptime(t_str, "%Y-%m-%d_%H:%M:%S")
        tsi = vdt + timedelta(hours=3)
        lead_h = int((vdt - start_dt).total_seconds() // 3600)
        fname = f"f{idx:02d}_{vdt.strftime('%H%M')}.webp"

        refl = np.max(np.array(ds.variables["REFL_10CM"][0, :, :, :]), axis=0) if "REFL_10CM" in ds.variables else np.zeros_like(lat)
        rainnc = np.array(ds.variables["RAINNC"][0, :, :])
        rainc  = np.array(ds.variables["RAINC"][0, :, :])
        total_rain = rainnc + rainc

        t2_k = np.array(ds.variables["T2"][0, :, :]) if "T2" in ds.variables else None
        t2_c = (t2_k - 273.15) if t2_k is not None else None
        snownc = np.array(ds.variables["SNOWNC"][0, :, :]) if "SNOWNC" in ds.variables else None

        q2   = np.array(ds.variables["Q2"][0, :, :]) if "Q2" in ds.variables else None
        psfc = np.array(ds.variables["PSFC"][0, :, :]) if "PSFC" in ds.variables else None
        if "HGT" in ds.variables:
            hgt = np.array(ds.variables["HGT"][0, :, :])
        elif "PH" in ds.variables and "PHB" in ds.variables:
            hgt = (np.array(ds.variables["PH"][0, 0, :, :]) + np.array(ds.variables["PHB"][0, 0, :, :])) / 9.80665
        else:
            hgt = None

        if "U10" in ds.variables and "V10" in ds.variables:
            u10 = np.array(ds.variables["U10"][0, :, :])
            v10 = np.array(ds.variables["V10"][0, :, :])
            wind_kmh = np.hypot(u10, v10) * 3.6
        else:
            u10 = v10 = wind_kmh = None

        if wind_kmh is not None and "U" in ds.variables and "V" in ds.variables:
            u_low = np.array(ds.variables["U"][0, :5, :, :])
            v_low = np.array(ds.variables["V"][0, :5, :, :])
            u_c = 0.5 * (u_low[:, :, :-1] + u_low[:, :, 1:])
            v_c = 0.5 * (v_low[:, :-1, :] + v_low[:, 1:, :])
            low_max_kmh = np.max(np.hypot(u_c, v_c), axis=0) * 3.6
            gust_kmh = np.maximum(wind_kmh * 1.45, 0.75 * low_max_kmh + 0.25 * wind_kmh)
        elif wind_kmh is not None:
            gust_kmh = wind_kmh * 1.5
        else:
            gust_kmh = None

        # 3B basinc, sicaklik, nem ve konveksiyon alanlari
        pblh = np.array(ds.variables["PBLH"][0, :, :]) if "PBLH" in ds.variables else np.full_like(lat, 500.0)
        p_3d = (np.array(ds.variables["P"][0, :, :, :]) + np.array(ds.variables["PB"][0, :, :, :])) if ("P" in ds.variables and "PB" in ds.variables) else None
        t_pert_3d = np.array(ds.variables["T"][0, :, :, :]) if "T" in ds.variables else None
        qv_3d = np.array(ds.variables["QVAPOR"][0, :, :, :]) if "QVAPOR" in ds.variables else None
        qgraup_max_gkg = np.max(np.array(ds.variables["QGRAUP"][0, :, :, :]), axis=0) * 1000.0 if "QGRAUP" in ds.variables else None
        w_max = np.max(np.array(ds.variables["W"][0, :, :, :]), axis=0) if "W" in ds.variables else None

        if t_pert_3d is not None and p_3d is not None and t2_k is not None:
            theta_5 = t_pert_3d[4, :, :] + 300.0
            p_5 = p_3d[4, :, :]
            t_500m_k = theta_5 * np.power(p_5 / 100000.0, 0.2854)
            inv_c = t_500m_k - t2_k
            t_low_k = (t_pert_3d[2, :, :] + 300.0) * np.power(p_3d[2, :, :] / 100000.0, 0.2854)
        else:
            inv_c = np.zeros_like(lat)
            t_low_k = None

        if q2 is not None and psfc is not None and t2_k is not None:
            es = 611.2 * np.exp(17.67 * (t2_k - 273.15) / (t2_k - 29.65))
            ws = 0.622 * es / np.maximum(psfc - es, 100.0)
            rh2 = np.clip((q2 / np.maximum(ws, 1e-6)) * 100.0, 0.0, 100.0)
        else:
            rh2 = np.full_like(lat, 65.0)

        qcloud_3d = np.array(ds.variables["QCLOUD"][0, :, :, :]) if "QCLOUD" in ds.variables else None
        if "CLDFRA" in ds.variables:
            cldfra_3d = np.array(ds.variables["CLDFRA"][0, :, :, :])
            cloud_pct_map = np.clip(np.max(cldfra_3d, axis=0) * 100.0, 0.0, 100.0)
        elif qcloud_3d is not None:
            qi = np.array(ds.variables["QICE"][0, :, :, :]) if "QICE" in ds.variables else 0.0
            cldfra_3d = np.clip((qcloud_3d + qi) / 1.0e-4, 0.0, 1.0)
            cloud_pct_map = np.clip(np.sum(qcloud_3d + qi, axis=0) * 100000.0, 0.0, 100.0)
        else:
            cldfra_3d = None
            cloud_pct_map = None

        ds.close()

        if idx == 0:
            xmin, xmax = float(lon.min()), float(lon.max())
            ymin, ymax = float(lat.min()), float(lat.max())
            for cname, cx, cy in FORECAST_CITIES:
                if xmin <= cx <= xmax and ymin <= cy <= ymax:
                    dist2 = (lat - cy) ** 2 + (lon - cx) ** 2
                    iy, ix = np.unravel_index(np.argmin(dist2), dist2.shape)
                    city_grid.append((cname, cx, cy, int(iy), int(ix)))
                    city_series[cname] = []
            icon_data = None  # Yalnızca WRF T2/CLDFRA eksikse yedek olarak cekilir

        if prev_rainnc is None:
            d_nc = np.zeros_like(rainnc)
            d_c  = np.zeros_like(rainc)
            d_sn = np.zeros_like(rainnc)
        else:
            d_nc = np.maximum(rainnc - prev_rainnc, 0.0)
            d_c  = np.maximum(rainc  - prev_rainc,  0.0)
            d_sn = np.maximum(snownc - prev_snownc, 0.0) if (snownc is not None and prev_snownc is not None) else np.zeros_like(rainnc)
        prev_rainnc, prev_rainc, prev_snownc = rainnc, rainc, snownc
        d_tot = d_nc + d_c

        dbz_conv = np.where(d_c > 0.2, 10.0 * np.log10(300.0 * np.power(np.maximum(d_c, 1e-6), 1.4)), -30.0)
        refl = np.maximum(refl, dbz_conv)
        if refl.shape[0] > 10 and refl.shape[1] > 10:
            refl[:4, :] = -30.0; refl[-4:, :] = -30.0
            refl[:, :4] = -30.0; refl[:, -4:] = -30.0

        conv_map = np.zeros_like(lat)
        is_conv = (d_c >= 0.1) & (d_c >= d_nc * 0.35)
        conv_map[(d_tot >= 0.1) & (d_tot < 2.0) & (~is_conv)] = 1.0
        conv_map[(d_tot >= 2.0) & (~is_conv)] = 2.0
        conv_map[(d_tot >= 0.1) & (d_tot < 2.0) & is_conv] = 3.0
        conv_map[(d_tot >= 2.0) & is_conv] = 4.0

        w_safe = wind_kmh if wind_kmh is not None else np.zeros_like(lat)
        sgwx_map  = compute_sgwx_map(d_tot, d_sn)
        aqi_map   = compute_aqi_risk(pblh, w_safe, inv_c, rh2, d_tot)
        mslp_map  = compute_mslp(psfc, hgt, t2_k, q2, t_low_k)
        oraj_map  = compute_oraj_prob(p_3d, t_pert_3d, qv_3d, d_c, d_tot, refl, qgraup_max_gkg, w_max)
        ct_map    = compute_cloud_type(cldfra_3d, p_3d, d_c, d_tot, refl)
        rh500_map = compute_rh500(p_3d, t_pert_3d, qv_3d)

        # Sehir tahmini verilerini kaydet (Tum veriler WRF; T2/CLDFRA eksikse yedek ICON-EU)
        utc_key = vdt.strftime("%Y-%m-%dT%H:00")
        for cname, cx, cy, iy, ix in city_grid:
            t_val = round(float(t2_c[iy, ix]), 1) if (t2_c is not None and np.isfinite(t2_c[iy, ix])) else None
            c_val = int(round(float(cloud_pct_map[iy, ix]))) if (cloud_pct_map is not None and np.isfinite(cloud_pct_map[iy, ix])) else None

            if t_val is None or c_val is None:
                if icon_data is None:
                    icon_data = fetch_icon_eu_data(city_grid, start_dt, end_dt)
                icon_city = icon_data.get(cname, {})
                if t_val is None:
                    icon_t = icon_city.get("temp", {}).get(utc_key)
                    if icon_t is not None:
                        t_val = round(float(icon_t), 1)
                if c_val is None:
                    icon_c = icon_city.get("cloud", {}).get(utc_key)
                    if icon_c is not None:
                        c_val = int(round(float(icon_c)))

            r_val = round(float(d_tot[iy, ix]), 1)
            rtot_val = round(float(total_rain[iy, ix]), 1)
            ctype = int(conv_map[iy, ix])
            w_val = int(round(float(wind_kmh[iy, ix]))) if wind_kmh is not None else None
            is_snow = bool((d_sn[iy, ix] >= 0.2) or (t_val is not None and t_val <= 1.0 and r_val >= 0.1))
            city_series[cname].append({
                "time": tsi.strftime("%H:%M"),
                "date": tsi.strftime("%d.%m"),
                "lead": f"+{lead_h:02d}h",
                "t2": t_val,
                "rain": r_val,
                "rain_tot": rtot_val,
                "type": ctype,
                "snow": is_snow,
                "wind": w_val,
                "cloud": c_val,
            })

        dark_time_str = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi.strftime('%H:%M TSİ')}) | +{lead_h:02d}h"
        sub_title = f"+{lead_h:02d}h  |  {vdt.strftime('%d.%m.%Y %H:%M UTC')}  ({tsi.strftime('%H:%M TSİ')})"

        try:
            plot_colorbar_field(
                lon, lat, refl, radar_lv, radar_cl, "#9333ea", radar_tk, segs,
                f"Simüle Radar | {dark_time_str}", "dBZ",
                os.path.join(base_out, "radar", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} radar atlandi ({e})")

        try:
            plot_colorbar_field(
                lon, lat, total_rain, rain_lv, rain_cl, "#9333ea", rain_tk, segs,
                f"Toplam Yağış | {dark_time_str}", "mm",
                os.path.join(base_out, "rain", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} rain atlandi ({e})")

        try:
            snow_plot = snownc if snownc is not None else np.zeros_like(lat)
            plot_colorbar_field(
                lon, lat, snow_plot, snow_lv, snow_cl, "#f43f5e", snow_tk, segs,
                f"Toplam Kar (Su Eşdeğeri) | {dark_time_str}", "mm",
                os.path.join(base_out, "snow", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} snow atlandi ({e})")

        try:
            plot_sgwx_field(
                lon, lat, sgwx_map, segs,
                "WRF-ARW (9 km) — SGWX (Yağış Tipi & Şiddet)", sub_title,
                base_footer,
                os.path.join(base_out, "sgwx", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} sgwx atlandi ({e})")

        try:
            plot_conv_field(
                lon, lat, conv_map, segs,
                "WRF-ARW (9 km) — Türkiye Konvektif / Stratiform Yağış", sub_title,
                base_footer,
                os.path.join(base_out, "conv", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} conv atlandi ({e})")

        if wind_kmh is not None:
            try:
                plot_wind_field(
                    lon, lat, wind_kmh, u10, v10, 80,
                    "10m Ortalama Rüzgâr Hızı (km/s | 30-50: Kuvvetli | 50-75: Fırtına | >75: Şiddetli Fırtına)",
                    segs, f"WRF ({run_hour}Z) — Türkiye 10m Rüzgâr Hızı (km/s)", sub_title,
                    base_footer, os.path.join(base_out, "wind", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} wind atlandi ({e})")

        if gust_kmh is not None:
            try:
                plot_wind_field(
                    lon, lat, gust_kmh, u10, v10, 100,
                    "10m Ani Rüzgâr / Hamle (km/s | 40-60: Kuvvetli Hamle | 60-90: Fırtına Hamlesi | >90: Tam Fırtına)",
                    segs, f"WRF ({run_hour}Z) — Türkiye 10m Ani Rüzgâr / Hamle (km/s)", sub_title,
                    base_footer, os.path.join(base_out, "gust", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} gust atlandi ({e})")

        if mslp_map is not None:
            try:
                plot_mslp_field(
                    lon, lat, mslp_map, segs,
                    "WRF-ARW — Batı Türkiye Deniz Seviyesi Basıncı (MSLP)", sub_title,
                    base_footer, os.path.join(base_out, "mslp", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} mslp atlandi ({e})")

        try:
            max_oraj = int(round(float(np.max(oraj_map))))
            oraj_sub = f"+{lead_h:02d}h  |  {vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi.strftime('%H:%M TSİ')})  |  Maks: %{max_oraj}"
            plot_oraj_field(
                lon, lat, oraj_map, segs,
                f"WRF-ARW (9 km | {start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z) — Batı Türkiye Oraj İhtimali",
                oraj_sub, base_footer, os.path.join(base_out, "oraj", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} oraj atlandi ({e})")

        try:
            plot_cloudtype_field(
                lon, lat, ct_map, segs,
                "WRF-ARW (9 km) — Batı Türkiye Bulut Türü", sub_title,
                base_footer, os.path.join(base_out, "cloudtype", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} cloudtype atlandi ({e})")

        if rh500_map is not None:
            try:
                plot_rh500_field(
                    lon, lat, rh500_map, segs,
                    f"WRF ({run_hour}Z) — Batı Türkiye 500 hPa (~5.5 km) Bağıl Nem", sub_title,
                    base_footer, os.path.join(base_out, "rh500", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} rh500 atlandi ({e})")

        try:
            plot_aqi_field(
                lon, lat, aqi_map, inv_c, segs,
                f"WRF-ARW ({run_hour}Z) — Hava Kirliliği Birikim Riski", sub_title,
                f"{base_footer}  |  Girdi: PBLH, 10m Rüzgâr, 0-500m İnv., RH2, Yağış Yıkaması",
                os.path.join(base_out, "aqi", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} aqi atlandi ({e})")

        if t2_c is not None:
            try:
                t_min = float(np.nanmin(t2_c))
                t_max = float(np.nanmax(t2_c))
                t2_sub = f"{sub_title}  |  Min: {t_min:.1f}°C  Maks: {t_max:.1f}°C"
                plot_t2m_field(
                    lon, lat, t2_c, segs,
                    f"WRF-ARW (9 km | {run_hour}Z) — 2m Sıcaklık (°C)", t2_sub,
                    base_footer, os.path.join(base_out, "t2m", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} t2m atlandi ({e})")

        if qgraup_max_gkg is not None:
            try:
                g_max = float(np.max(np.nan_to_num(qgraup_max_gkg, nan=0.0)))
                g_sub = f"{sub_title}  |  Maks: {g_max:.2f} g/kg"
                plot_graupel_field(
                    lon, lat, qgraup_max_gkg, segs,
                    f"WRF-ARW (9 km | {run_hour}Z) — Graupel (Bulut İçi, g/kg)", g_sub,
                    base_footer, os.path.join(base_out, "graupel", fname)
                )
            except Exception as e:
                print(f"UYARI: {fname} graupel atlandi ({e})")
        else:
            print(f"UYARI: {fname} graupel atlandi (QGRAUP degiskeni bulunamadi)")

        if t2_c is not None:
            try:
                fog_lm = (
                    np.asarray(np.ma.filled(ds.variables["LANDMASK"][0, :, :], 1.0), dtype=float)
                    if "LANDMASK" in ds.variables else None
                )
                z_agl = None
                if "PH" in ds.variables and "PHB" in ds.variables and hgt is not None:
                    ph_tot = (
                        np.asarray(np.ma.filled(ds.variables["PH"][0, :, :, :], np.nan), dtype=float)
                        + np.asarray(np.ma.filled(ds.variables["PHB"][0, :, :, :], np.nan), dtype=float)
                    ) / 9.80665
                    z_agl = 0.5 * (ph_tot[:-1, :, :] + ph_tot[1:, :, :]) - np.asarray(hgt, dtype=float)[None, :, :]

                inv_500 = None
                if p_3d is not None and t_pert_3d is not None:
                    t_c_3d = (t_pert_3d + 300.0) * np.power(p_3d / 100000.0, 0.2854) - 273.15
                    t_c_3d = np.asarray(np.ma.filled(t_c_3d, np.nan), dtype=float)
                    if z_agl is not None and z_agl.shape == t_c_3d.shape:
                        low_mask = (z_agl >= 0.0) & (z_agl <= 500.0)
                    elif psfc is not None:
                        low_mask = (np.asarray(psfc, dtype=float)[None, :, :] - p_3d) <= 5500.0
                    else:
                        low_mask = np.zeros_like(t_c_3d, dtype=bool)
                        low_mask[:4, :, :] = True
                    t_low_max = np.max(np.where(low_mask & np.isfinite(t_c_3d), t_c_3d, -999.0), axis=0)
                    t_low_max = np.where(t_low_max > -500.0, t_low_max, t2_c)
                    inv_500 = np.maximum(t_low_max - t2_c, 0.0)

                qc_low_gkg = None
                has_qc = "QCLOUD" in ds.variables
                if has_qc:
                    qc_3d = np.asarray(np.ma.filled(ds.variables["QCLOUD"][0, :, :, :], 0.0), dtype=float) * 1000.0
                    if z_agl is not None and z_agl.shape == qc_3d.shape:
                        qc_mask = (z_agl >= 0.0) & (z_agl <= 500.0)
                        qc_low_gkg = np.max(np.where(qc_mask, qc_3d, 0.0), axis=0)
                    else:
                        qc_low_gkg = np.max(qc_3d[:4, :, :], axis=0)

                fog_idx = compute_fog_index(
                    t2_c, rh2, wind_kmh, pblh,
                    inv_500=inv_500, qc_low_gkg=qc_low_gkg, d_tot=d_tot, landmask=fog_lm
                )
                fog_title = f"WRF-ARW (9 km | {run_hour}Z) - Batı Türkiye Pus ve Sis Tahmini"
                fog_sub = f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z  |  +{lead_h:02d}h  |  {tsi.strftime('%d.%m.%Y %H:%M')} TSİ ({t_str} UTC)"
                girdi = "RH2, T2-Td2, 10m Rüzgar, PBLH, 0-500m İnv." + (", QCLOUD" if has_qc else "")
                fog_footer = f"Başlangıç: {start_dt.strftime('%Y-%m-%d_%H:%M:%S')} UTC  |  Geçerlilik: {t_str} UTC  |  Girdi: {girdi}"

                plot_fog_field(
                    lon, lat, fog_idx, t2_c, segs, city_grid,
                    fog_title, fog_sub, fog_footer,
                    os.path.join(base_out, "fog", fname), landmask=fog_lm
                )
            except Exception as e:
                print(f"UYARI: {fname} fog atlandi ({e})")

        frames_meta.append({
            "file": fname,
            "lead": f"+{lead_h:02d}h",
            "utc": vdt.strftime("%d.%m.%Y %H:%M UTC"),
            "tsi": tsi.strftime("%H:%M TSİ"),
            "short": tsi.strftime("%H:%M"),
        })

    # cities.json olustur
    cities_out = []
    for cname, cx, cy, _, _ in city_grid:
        hrs = city_series[cname]
        temps = [h["t2"] for h in hrs if h["t2"] is not None]
        tot_r = hrs[-1]["rain_tot"] if hrs else 0.0
        peak_h = max(hrs, key=lambda h: h["rain"]) if hrs else None
        cities_out.append({
            "name": cname,
            "lat": cy,
            "lon": cx,
            "total_rain": tot_r,
            "min_temp": min(temps) if temps else None,
            "max_temp": max(temps) if temps else None,
            "peak_rain": peak_h["rain"] if peak_h else 0.0,
            "peak_time": peak_h["time"] if (peak_h and peak_h["rain"] >= 0.1) else None,
            "peak_type": peak_h["type"] if (peak_h and peak_h["rain"] >= 0.1) else 0,
            "hourly": hrs,
        })

    with open(os.path.join(base_out, "cities.json"), "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "cities": cities_out}, f, ensure_ascii=False, indent=2)

    now_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    range_str = f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z – {end_dt.day} {AYLAR[end_dt.month]} {end_dt.strftime('%H')}Z"
    new_run = {
        "id": run_id,
        "label": f"{start_dt.day} {AYLAR_UZUN[start_dt.month]} {start_dt.year} {run_hour}Z ({range_str})",
        "resolution": "9 km",
        "boundary": boundary_str,
        "range": range_str,
        "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
        "params": [
            {"id": "radar",     "name": "Simüle Radar (Hibrit)",      "unit": "dBZ"},
            {"id": "rain",      "name": "Toplam Yağış",               "unit": "mm"},
            {"id": "snow",      "name": "Toplam Kar",                 "unit": "mm"},
            {"id": "t2m",       "name": "2m Sıcaklık",                "unit": "°C"},
            {"id": "fog",       "name": "Pus ve Sis Tahmini",         "unit": "indeks"},
            {"id": "graupel",   "name": "Graupel (Bulut İçi)",        "unit": "g/kg"},
            {"id": "sgwx",      "name": "SGWX (Yağış Tipi & Şiddet)", "unit": "tip"},
            {"id": "conv",      "name": "Konvektif / Stratiform",     "unit": "tip"},
            {"id": "wind",      "name": "10m Rüzgâr Hızı",            "unit": "km/s"},
            {"id": "gust",      "name": "10m Ani Rüzgâr / Hamle",     "unit": "km/s"},
            {"id": "mslp",      "name": "Deniz Seviyesi Basıncı",     "unit": "hPa"},
            {"id": "oraj",      "name": "Oraj İhtimali",              "unit": "%"},
            {"id": "cloudtype", "name": "Bulut Türü",                 "unit": "tip"},
            {"id": "rh500",     "name": "500 hPa Bağıl Nem",          "unit": "%"},
            {"id": "aqi",       "name": "Hava Kirliliği Riski",       "unit": "indeks"},
        ],
        "frames": frames_meta,
    }

    man_path = os.path.join(site_dir, "data", "manifest.json")
    os.makedirs(os.path.dirname(man_path), exist_ok=True)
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
    data_root = os.path.join(site_dir, "data")
    for entry in os.listdir(data_root):
        full_p = os.path.join(data_root, entry)
        if os.path.isdir(full_p) and entry not in keep_ids:
            shutil.rmtree(full_p, ignore_errors=True)

    with open(man_path, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, ensure_ascii=False, indent=2)
    print(f"Haritalar, cities.json ve manifest.json hazir ({len(runs)} kosu kayitli):", man_path)

if __name__ == "__main__":
    main()
