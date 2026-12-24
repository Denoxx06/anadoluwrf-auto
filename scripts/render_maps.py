import os, glob, json
from datetime import datetime, timedelta, timezone
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image

AYLAR = ["", "Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
AYLAR_UZUN = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
              "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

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

def save_webp(fig, out_path):
    tmp_png = out_path + ".png"
    fig.savefig(tmp_png, dpi=130, bbox_inches="tight", pad_inches=0.05, facecolor="#0b111b")
    plt.close(fig)
    Image.open(tmp_png).save(out_path, "WEBP", quality=85, method=4)
    os.remove(tmp_png)

def plot_field(lon, lat, data, levels, colors, segs, title, unit, out_path):
    fig, ax = plt.subplots(figsize=(9, 6.2), facecolor="#0b111b")
    ax.set_facecolor("#0e1726")
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    masked = np.ma.masked_less(data, levels[0])
    cs = ax.contourf(lon, lat, masked, levels=levels, cmap=cmap, norm=norm, extend="max")
    for s in segs:
        ax.plot(s[:, 0], s[:, 1], color="#cbd5e1", linewidth=0.55, alpha=0.8)
    ax.set_xlim(float(lon.min()), float(lon.max()))
    ax.set_ylim(float(lat.min()), float(lat.max()))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    cbar = fig.colorbar(cs, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.tick_params(colors="#e2e8f0", labelsize=8)
    cbar.set_label(unit, color="#e2e8f0", fontsize=8)
    save_webp(fig, out_path)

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
    for p in ["radar", "rain", "conv"]:
        os.makedirs(os.path.join(base_out, p), exist_ok=True)

    segs = load_geojson_segments(geo_path)

    radar_lv = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    radar_cl = ["#38bdf8","#0ea5e9","#22c55e","#16a34a","#eab308","#f59e0b",
                "#f97316","#ef4444","#dc2626","#d946ef","#9333ea"]
    rain_lv  = [0.2, 1, 2, 5, 10, 15, 25, 40, 60, 100]
    rain_cl  = ["#bae6fd","#38bdf8","#0284c7","#22c55e","#eab308","#f97316",
                "#ef4444","#b91c1c","#7e22ce"]
    conv_lv  = [0.5, 1.5, 2.5]
    conv_cl  = ["#38bdf8", "#f97316"]

    frames_meta = []
    for idx, fp in enumerate(files):
        ds = nc.Dataset(fp)
        lat = ds.variables["XLAT"][0, :, :]
        lon = ds.variables["XLONG"][0, :, :]
        t_str = "".join(c.decode("utf-8") for c in ds.variables["Times"][0])
        vdt = datetime.strptime(t_str, "%Y-%m-%d_%H:%M:%S")
        tsi = vdt + timedelta(hours=3)
        lead_h = int((vdt - start_dt).total_seconds() // 3600)
        fname = f"f{idx:02d}_{vdt.strftime('%H%M')}.webp"

        refl = np.max(ds.variables["REFL_10CM"][0, :, :, :], axis=0) if "REFL_10CM" in ds.variables else np.zeros_like(lat)
        rainnc = ds.variables["RAINNC"][0, :, :]
        rainc  = ds.variables["RAINC"][0, :, :]
        total_rain = rainnc + rainc

        conv_map = np.zeros_like(lat)
        conv_map[total_rain >= 0.2] = 1.0
        conv_map[(rainc >= 0.2) & (rainc >= rainnc * 0.35)] = 2.0
        ds.close()

        lbl = f"{vdt.strftime('%d.%m.%Y %H:%M UTC')} ({tsi.strftime('%H:%M TSİ')}) | +{lead_h:02d}h"
        plot_field(lon, lat, refl, radar_lv, radar_cl, segs, f"Simüle Radar | {lbl}", "dBZ", os.path.join(base_out, "radar", fname))
        plot_field(lon, lat, total_rain, rain_lv, rain_cl, segs, f"Toplam Yağış | {lbl}", "mm", os.path.join(base_out, "rain", fname))
        plot_field(lon, lat, conv_map, conv_lv, conv_cl, segs, f"Konvektif / Stratiform | {lbl}", "tip", os.path.join(base_out, "conv", fname))

        frames_meta.append({
            "file": fname,
            "lead": f"+{lead_h:02d}h",
            "utc": vdt.strftime("%d.%m.%Y %H:%M UTC"),
            "tsi": tsi.strftime("%H:%M TSİ"),
            "short": tsi.strftime("%H:%M"),
        })

    now_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    range_str = f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z – {end_dt.day} {AYLAR[end_dt.month]} {end_dt.strftime('%H')}Z"
    manifest = {
        "runs": [{
            "id": run_id,
            "label": f"{start_dt.day} {AYLAR_UZUN[start_dt.month]} {start_dt.year} {run_hour}Z ({range_str})",
            "resolution": "9 km",
            "boundary": f"{start_dt.day} {AYLAR[start_dt.month]} {run_hour}Z ECMWF IFS 0.25°",
            "range": range_str,
            "updated": now_tsi.strftime("%d.%m.%Y %H:%M"),
            "params": [
                {"id": "radar", "name": "Simüle Radar (Hibrit)", "unit": "dBZ"},
                {"id": "rain",  "name": "Toplam Yağış", "unit": "mm"},
                {"id": "conv",  "name": "Konvektif / Stratiform", "unit": "tip"},
            ],
            "frames": frames_meta,
        }]
    }

    man_path = os.path.join(site_dir, "data", "manifest.json")
    os.makedirs(os.path.dirname(man_path), exist_ok=True)
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("Haritalar ve manifest.json hazir:", man_path)

if __name__ == "__main__":
    main()
