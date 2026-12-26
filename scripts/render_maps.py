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

# --- KONVEKTIF / STRATIFORM / SGWX ICIN BEYAZ TEMA ---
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

# --- SGWX (YAGIS TIPI VE SIDDETI: YAGMUR / KKY / KAR) ---
def compute_sgwx_map(d_tot, d_sn, t2_c):
    sgwx = np.zeros_like(d_tot)
    has_p = d_tot >= 0.1
    if not np.any(has_p):
        return sgwx

    snow_ratio = np.where(has_p, d_sn / np.maximum(d_tot, 1e-6), 0.0)
    if t2_c is not None:
        is_snow = has_p & ((snow_ratio >= 0.70) | ((t2_c <= 0.5) & (snow_ratio >= 0.25)) | (t2_c <= -0.5))
        is_mix  = has_p & (~is_snow) & ((snow_ratio >= 0.15) | ((t2_c > -0.5) & (t2_c <= 2.2)))
    else:
        is_snow = has_p & (snow_ratio >= 0.70)
        is_mix  = has_p & (~is_snow) & (snow_ratio >= 0.15)
    is_rain = has_p & (~is_snow) & (~is_mix)

    # Siddet seviyesi: 0=Hafif (0.1-1), 1=Orta (1-4), 2=Kuvvetli (>=4 mm/sa)
    inten = np.zeros_like(d_tot)
    inten[(d_tot >= 1.0) & (d_tot < 4.0)] = 1.0
    inten[d_tot >= 4.0] = 2.0

    # 1-3: Yagmur, 4-6: KKY, 7-9: Kar
    sgwx[is_rain] = 1.0 + inten[is_rain]
    sgwx[is_mix]  = 4.0 + inten[is_mix]
    sgwx[is_snow] = 7.0 + inten[is_snow]
    return sgwx

def plot_sgwx_field(lon, lat, sgwx_map, segs, main_title, sub_title, footer, out_path):
    fig, ax = setup_base_map(lon, lat, segs, main_title, sub_title, footer)
    levels = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    colors = [
        "#bbf7d0", "#22c55e", "#15803d",  # Yagmur: Hafif, Orta, Kuvvetli
        "#fed7aa", "#f97316", "#c2410c",  # KKY:    Hafif, Orta, Kuvvetli
        "#bae6fd", "#38bdf8", "#1d4ed8",  # Kar:    Hafif, Orta, Kuvvetli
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
    for p in ["radar", "rain", "snow", "sgwx", "conv", "wind", "gust", "aqi"]:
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

        # Tum dikey katmanlarin maksimumu (Composite Max Radar)
        refl = np.max(np.array(ds.variables["REFL_10CM"][0, :, :, :]), axis=0) if "REFL_10CM" in ds.variables else np.zeros_like(lat)
        rainnc = np.array(ds.variables["RAINNC"][0, :, :])
        rainc  = np.array(ds.variables["RAINC"][0, :, :])
        total_rain = rainnc + rainc

        t2_k = np.array(ds.variables["T2"][0, :, :]) if "T2" in ds.variables else None
        t2_c = (t2_k - 273.15) if t2_k is not None else None
        snownc = np.array(ds.variables["SNOWNC"][0, :, :]) if "SNOWNC" in ds.variables else None

        # 10m ruzgar ve hamle (ani ruzgar)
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

        # Hava kirliligi girdileri (PBLH, 0-500m inversiyon, RH2)
        pblh = np.array(ds.variables["PBLH"][0, :, :]) if "PBLH" in ds.variables else np.full_like(lat, 500.0)
        if "T" in ds.variables and "P" in ds.variables and "PB" in ds.variables and t2_k is not None:
            theta_5 = np.array(ds.variables["T"][0, 4, :, :]) + 300.0
            p_5 = np.array(ds.variables["P"][0, 4, :, :]) + np.array(ds.variables["PB"][0, 4, :, :])
            t_500m_k = theta_5 * np.power(p_5 / 100000.0, 0.2854)
            inv_c = t_500m_k - t2_k
        else:
            inv_c = np.zeros_like(lat)

        if "Q2" in ds.variables and "PSFC" in ds.variables and t2_k is not None:
            q2 = np.array(ds.variables["Q2"][0, :, :])
            psfc = np.array(ds.variables["PSFC"][0, :, :])
            es = 611.2 * np.exp(17.67 * (t2_k - 273.15) / (t2_k - 29.65))
            ws = 0.622 * es / np.maximum(psfc - es, 100.0)
            rh2 = np.clip((q2 / np.maximum(ws, 1e-6)) * 100.0, 0.0, 100.0)
        else:
            rh2 = np.full_like(lat, 65.0)

        # Yedek WRF bulutluluk orani (0-100%)
        if "CLDFRA" in ds.variables:
            cldfra = np.array(ds.variables["CLDFRA"][0, :, :, :])
            cloud_pct_map = np.clip(np.max(cldfra, axis=0) * 100.0, 0.0, 100.0)
        elif "QCLOUD" in ds.variables:
            qc = np.array(ds.variables["QCLOUD"][0, :, :, :])
            qi = np.array(ds.variables["QICE"][0, :, :, :]) if "QICE" in ds.variables else 0.0
            cloud_pct_map = np.clip(np.sum(qc + qi, axis=0) * 100000.0, 0.0, 100.0)
        else:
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
            icon_data = fetch_icon_eu_data(city_grid, start_dt, end_dt)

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

        # Hibrit radar (Composite Max + konvektif katki + kenar gurultusu temizligi)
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

        sgwx_map = compute_sgwx_map(d_tot, d_sn, t2_c)
        aqi_map  = compute_aqi_risk(pblh, wind_kmh if wind_kmh is not None else np.zeros_like(lat), inv_c, rh2, d_tot)

        # Sehir tahmini verilerini kaydet (2m Sicaklik + Bulutluluk ICON-EU, Yagis/Ruzgar WRF)
        utc_key = vdt.strftime("%Y-%m-%dT%H:00")
        for cname, cx, cy, iy, ix in city_grid:
            icon_city = icon_data.get(cname, {})
            icon_t = icon_city.get("temp", {}).get(utc_key)
            icon_c = icon_city.get("cloud", {}).get(utc_key)

            if icon_t is not None:
                t_val = round(float(icon_t), 1)
            else:
                t_val = round(float(t2_c[iy, ix]), 1) if t2_c is not None else None

            if icon_c is not None:
                c_val = int(round(float(icon_c)))
            else:
                c_val = int(round(float(cloud_pct_map[iy, ix]))) if cloud_pct_map is not None else None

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

        try:
            plot_aqi_field(
                lon, lat, aqi_map, inv_c, segs,
                f"WRF-ARW ({run_hour}Z) — Hava Kirliliği Birikim Riski", sub_title,
                f"{base_footer}  |  Girdi: PBLH, 10m Rüzgâr, 0-500m İnv., RH2, Yağış Yıkaması",
                os.path.join(base_out, "aqi", fname)
            )
        except Exception as e:
            print(f"UYARI: {fname} aqi atlandi ({e})")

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
            {"id": "radar", "name": "Simüle Radar (Hibrit)", "unit": "dBZ"},
            {"id": "rain",  "name": "Toplam Yağış", "unit": "mm"},
            {"id": "snow",  "name": "Toplam Kar", "unit": "mm"},
            {"id": "sgwx",  "name": "SGWX (Yağış Tipi & Şiddet)", "unit": "tip"},
            {"id": "conv",  "name": "Konvektif / Stratiform", "unit": "tip"},
            {"id": "wind",  "name": "10m Rüzgâr Hızı", "unit": "km/s"},
            {"id": "gust",  "name": "10m Ani Rüzgâr / Hamle", "unit": "km/s"},
            {"id": "aqi",   "name": "Hava Kirliliği Riski", "unit": "indeks"},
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
