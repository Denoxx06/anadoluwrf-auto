import os
import re
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import eccodes
import numpy as np
from scipy.spatial import cKDTree

RUN_DATE = os.environ["RUN_DATE"]
RUN_HOUR = os.environ["RUN_HOUR"]
OUT_DIR = Path(os.environ.get("ICON_OUT_DIR", "icon_eu_data"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
RUN_ISO = f"{RUN_DATE[:4]}-{RUN_DATE[4:6]}-{RUN_DATE[6:8]}T{RUN_HOUR}%3A00"
YMDH = f"{RUN_DATE}{RUN_HOUR}"
STEPS = [0, 3, 6, 9, 12, 15, 18, 21, 24]

# DWD v1 icinde dogrulanan basinc seviyeleri (Pa)
PLEVELS_PA = [100000, 92500, 90000, 85000, 80000, 70000, 60000, 50000, 40000, 30000, 25000, 20000, 10000]

# (DWD param, discipline, category, number, typeOfFirstFixedSurface, level_val)
SFC_SPECS = [
    ("T_2M",      0, 0, 0, 103, 2),
    ("RELHUM_2M", 0, 1, 1, 103, 2),
    ("U_10M",     0, 2, 2, 103, 10),
    ("V_10M",     0, 2, 3, 103, 10),
    ("PS",        0, 3, 0, 1,   0),
    ("PMSL",      0, 3, 1, 101, 0),
    ("T_G",       0, 0, 0, 1,   0),
]

# (DWD param, discipline, category, number, is_fi)
PL_SPECS = [
    ("T",      0, 0, 0, False),
    ("U",      0, 2, 2, False),
    ("V",      0, 2, 3, False),
    ("RELHUM", 0, 1, 1, False),
    ("FI",     0, 3, 5, True),
]

# Ankara 3km domaini cevresinde genis tamponlu duzenli lat-lon izgara (0.0625 deg)
LAT_N, LAT_S, DLAT = 68.0, 62.0, 0.0625
LON_W, LON_E, DLON = -26.5, -11.0, 0.0625
TARGET_LATS = np.round(np.arange(LAT_N, LAT_S - 1e-9, -DLAT), 6)  # North -> South (Nj=105)
TARGET_LONS = np.round(np.arange(LON_W, LON_E + 1e-9, DLON), 6)   # West -> East  (Ni=145)
NJ, NI = len(TARGET_LATS), len(TARGET_LONS)


def http_get_bytes(url: str) -> bytes:
    last_err = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AnadoluWRF/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Indirilemedi: {url} -> {last_err}")


def read_grib_values(raw_bytes: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".grib2") as tf:
        tf.write(raw_bytes)
        tf.flush()
        with open(tf.name, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                raise RuntimeError("GRIB2 mesaji okunamadi.")
            try:
                vals = eccodes.codes_get_values(gid)
            finally:
                eccodes.codes_release(gid)
    return np.asarray(vals, dtype=np.float64)


def fetch_coord_array(param: str) -> np.ndarray:
    r_url = f"{BASE}/{param}/r/"
    html = http_get_bytes(r_url).decode("utf-8", errors="ignore")
    runs = sorted(set(re.findall(r'href="([^"/]+/)"', html)))
    runs = [r for r in runs if r != "../"]
    chosen_run = f"{RUN_ISO}/" if f"{RUN_ISO}/" in runs else runs[-1]
    s_url = f"{r_url}{chosen_run}s/"
    s_html = http_get_bytes(s_url).decode("utf-8", errors="ignore")
    files = sorted(re.findall(r'href="([^"]+\.grib2)"', s_html))
    if not files:
        raise RuntimeError(f"{param} dosyasi bulunamadi: {s_url}")
    data = http_get_bytes(f"{s_url}{files[0]}")
    arr = read_grib_values(data)
    if np.nanmax(np.abs(arr)) < 3.5:
        arr = np.degrees(arr)
    return arr


def build_regridder():
    print("ICON-EU CLAT/CLON koordinatlari indiriliyor ve regridder hazirlaniyor...")
    clat = fetch_coord_array("CLAT")
    clon = fetch_coord_array("CLON")
    clon = np.where(clon > 180.0, clon - 360.0, clon)

    mask = (clat >= LAT_S - 1.0) & (clat <= LAT_N + 1.0) & (clon >= LON_W - 1.0) & (clon <= LON_E + 1.0)
    sub_lat = clat[mask]
    sub_lon = clon[mask]
    cos_lat = np.cos(np.deg2rad(0.5 * (LAT_N + LAT_S)))

    tree = cKDTree(np.column_stack([sub_lat, sub_lon * cos_lat]))
    lon2d, lat2d = np.meshgrid(TARGET_LONS, TARGET_LATS)
    pts = np.column_stack([lat2d.ravel(), lon2d.ravel() * cos_lat])

    dists, idxs = tree.query(pts, k=4)
    w = 1.0 / np.maximum(dists, 1e-6) ** 2
    w /= np.sum(w, axis=1, keepdims=True)
    print(f"Regridder hazir: {sub_lat.size} ICON-EU hucresi -> {NJ}x{NI} duzenli izgara.")
    return mask, idxs, w


def encode_regular_ll_grib2(vals_1d, fh, disc, cat, num, lvt, lvl_val, is_pl):
    sample = "regular_ll_pl_grib2" if is_pl else "regular_ll_sfc_grib2"
    gid = eccodes.codes_grib_new_from_samples(sample)
    try:
        eccodes.codes_set(gid, "centre", 78)
        eccodes.codes_set(gid, "dataDate", int(RUN_DATE))
        eccodes.codes_set(gid, "dataTime", int(RUN_HOUR) * 100)
        eccodes.codes_set(gid, "significanceOfReferenceTime", 1)
        eccodes.codes_set(gid, "productDefinitionTemplateNumber", 0)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 1)
        eccodes.codes_set(gid, "forecastTime", int(fh))

        eccodes.codes_set(gid, "discipline", int(disc))
        eccodes.codes_set(gid, "parameterCategory", int(cat))
        eccodes.codes_set(gid, "parameterNumber", int(num))

        if is_pl:
            eccodes.codes_set(gid, "typeOfLevel", "isobaricInhPa")
            eccodes.codes_set(gid, "level", int(lvl_val) // 100)
        else:
            eccodes.codes_set(gid, "typeOfFirstFixedSurface", int(lvt))
            eccodes.codes_set(gid, "scaleFactorOfFirstFixedSurface", 0)
            eccodes.codes_set(gid, "scaledValueOfFirstFixedSurface", int(lvl_val))

        eccodes.codes_set(gid, "Ni", NI)
        eccodes.codes_set(gid, "Nj", NJ)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", LAT_N)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", LON_W % 360.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", LAT_S)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", LON_E % 360.0)
        eccodes.codes_set(gid, "iDirectionIncrementInDegrees", DLON)
        eccodes.codes_set(gid, "jDirectionIncrementInDegrees", DLAT)
        eccodes.codes_set(gid, "iScansNegatively", 0)
        eccodes.codes_set(gid, "jScansPositively", 0)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", 16)
        eccodes.codes_set_values(gid, vals_1d)
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def fetch_and_regrid_one(task, mask, idxs, weights, fh):
    url, disc, cat, num, lvt, lvl_val, is_pl, is_fi = task
    raw = http_get_bytes(url)
    src = read_grib_values(raw)
    if is_fi:
        src = src / 9.80665
    regrid_vals = np.sum(src[mask][idxs] * weights, axis=1)
    return encode_regular_ll_grib2(regrid_vals, fh, disc, cat, num, lvt, lvl_val, is_pl)


def main():
    print(f"ICON-EU v1 indiriliyor: {RUN_DATE} {RUN_HOUR}Z (0-24h)")
    mask, idxs, weights = build_regridder()

    for fh in STEPS:
        fh_str = f"{fh:03d}"
        out_file = OUT_DIR / f"icon_eu_{YMDH}_f{fh_str}.grib2"
        if out_file.exists() and out_file.stat().st_size > 100_000:
            print(f"[SKIP] {out_file.name} zaten var.")
            continue

        step_file = f"PT{fh_str}H00M.grib2"
        tasks = []
        for param, disc, cat, num, lvt, lvl_val in SFC_SPECS:
            url = f"{BASE}/{param}/r/{RUN_ISO}/s/{step_file}"
            tasks.append((url, disc, cat, num, lvt, lvl_val, False, False))

        for param, disc, cat, num, is_fi in PL_SPECS:
            for lvl_pa in PLEVELS_PA:
                url = f"{BASE}/{param}/lvt1/100/lv1/{lvl_pa}/r/{RUN_ISO}/s/{step_file}"
                tasks.append((url, disc, cat, num, 100, lvl_pa, True, is_fi))

        print(f"[f{fh_str}] {len(tasks)} ICON-EU v1 dosyasi indiriliyor & regrid yapiliyor...")
        msgs = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {
                ex.submit(fetch_and_regrid_one, t, mask, idxs, weights, fh): i
                for i, t in enumerate(tasks)
            }
            for fut in as_completed(futs):
                msgs[futs[fut]] = fut.result()

        with open(out_file, "wb") as fout:
            for m in msgs:
                fout.write(m)

        mb = out_file.stat().st_size / (1024 * 1024)
        print(f"[OK] {out_file.name} ({mb:.2f} MB)")

    print("Tum ICON-EU v1 adimlari tamamlandi.")


if __name__ == "__main__":
    main()
