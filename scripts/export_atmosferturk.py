import glob
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import boto3
import netCDF4 as nc
import numpy as np
import wrf
from botocore.config import Config
from botocore.exceptions import ClientError

# --- YAPILANDIRMA ---
WRF_DIR = os.environ.get("WRF_DIR", "/home/runner/wrf_bin/WRF/run")
OUT_ROOT = os.environ.get("ATMOSFER_OUT_DIR", "/tmp/atmosfer_export")
DOMAIN = "d01"
LEVELS = [1000, 950, 925, 900, 850, 800, 700, 600, 500, 400]  # 10 seviye (300 hPa haric)
MAX_BYTES = 24_000_000
FILL_INT16 = -32768
MODEL_TOP_HPA = 300
LEAD_HOURS = 24
X_ACCOUNT_URL = "https://x.com/HESAP_ADI"  # Kendi X hesabini buraya yaz

# Tek yerden yonetilen degisken tablolari: (ad, birim, scale_factor, long_name, extra_attrs)
SFC_SPECS = [
    ("t2m", "degC", 0.01, "2 m temperature", {}),
    ("td2m", "degC", 0.01, "2 m dew point temperature", {}),
    ("u10", "m s-1", 0.01, "10 m eastward wind (earth-relative)", {}),
    ("v10", "m s-1", 0.01, "10 m northward wind (earth-relative)", {}),
    ("mslp", "hPa", 0.1, "Mean sea level pressure", {}),
    ("psfc", "hPa", 0.1, "Surface pressure", {}),
    ("precip_total", "mm", 0.05, "Accumulated total precipitation since init", {}),
    ("snow_total", "mm", 0.05, "Accumulated snow and ice water equivalent (SNOWNC)", {}),
    ("graupel_total", "mm", 0.05, "Accumulated graupel water equivalent (GRAUPELNC)", {}),
    ("cloud_low", "%", 1.0, "Low cloud fraction", {}),
    ("cloud_mid", "%", 1.0, "Mid-level cloud fraction", {}),
    ("cloud_high", "%", 1.0, "High cloud fraction", {"note": "model top 300 hPa"}),
    ("sbcape", "J kg-1", 1.0, "Surface-based CAPE", {"note": "model top 300 hPa"}),
    ("sbcin", "J kg-1", 1.0, "Surface-based CIN", {"note": "model top 300 hPa"}),
    ("mucape", "J kg-1", 1.0, "Most unstable CAPE", {"note": "model top 300 hPa"}),
    ("refl_max", "dBZ", 0.1, "Column maximum simulated radar reflectivity", {}),
]

LEV_SPECS = [
    ("t", "degC", 0.01, "Air temperature"),
    ("rh", "%", 0.1, "Relative humidity with respect to liquid water"),
    ("u", "m s-1", 0.01, "Eastward wind (earth-relative)"),
    ("v", "m s-1", 0.01, "Northward wind (earth-relative)"),
    ("z", "m", 1.0, "Geopotential height"),
]

CHECK_CITIES = [
    ("Ankara", 39.93, 32.86),
    ("Izmir", 38.42, 27.14),
    ("Konya", 37.87, 32.48),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_wrf_time(ds):
    raw = ds.variables["Times"][0].tobytes().decode("ascii").strip()
    dt = datetime.strptime(raw, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    if dt.minute != 0 or dt.second != 0:
        raise RuntimeError(f"Zaman kaymasi tespit edildi: {raw} (tam saat degil!)")
    return dt


def pack_int16(arr, scale):
    arr = np.asarray(arr, dtype=np.float64)
    out = np.full(arr.shape, FILL_INT16, dtype=np.int16)
    valid = np.isfinite(arr)
    scaled = np.rint(arr[valid] / scale)
    in_range = (scaled > -32768) & (scaled <= 32767)
    idx = np.where(valid)
    out[tuple(i[in_range] for i in idx)] = scaled[in_range].astype(np.int16)
    return out


def write_grid(ds0, init_iso, out_path):
    lat = np.asarray(ds0.variables["XLAT"][0], dtype=np.float32)
    lon = np.asarray(ds0.variables["XLONG"][0], dtype=np.float32)
    hgt = np.asarray(ds0.variables["HGT"][0], dtype=np.float32)
    lmask = np.asarray(ds0.variables["LANDMASK"][0], dtype=np.int8)
    ny, nx = lat.shape

    with nc.Dataset(out_path, "w", format="NETCDF4") as out:
        out.createDimension("y", ny)
        out.createDimension("x", nx)

        v_lat = out.createVariable("lat", "f4", ("y", "x"), zlib=True, complevel=4, shuffle=True)
        v_lat.units = "degrees_north"
        v_lat.long_name = "Latitude"
        v_lat[:] = lat

        v_lon = out.createVariable("lon", "f4", ("y", "x"), zlib=True, complevel=4, shuffle=True)
        v_lon.units = "degrees_east"
        v_lon.long_name = "Longitude"
        v_lon[:] = lon

        v_hgt = out.createVariable("terrain", "f4", ("y", "x"), zlib=True, complevel=4, shuffle=True)
        v_hgt.units = "m"
        v_hgt.long_name = "Terrain height"
        v_hgt[:] = hgt

        v_lm = out.createVariable("landmask", "i1", ("y", "x"), zlib=True, complevel=4, shuffle=True)
        v_lm.units = "1"
        v_lm.long_name = "Land mask (1=land, 0=sea)"
        v_lm[:] = lmask

        for attr in ("MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON", "CEN_LAT", "CEN_LON", "DX", "DY"):
            if hasattr(ds0, attr):
                setattr(out, attr, getattr(ds0, attr))
        out.model = "anadoluwrf"
        out.init_time = init_iso
        out.domain = DOMAIN
        out.schema = 1

    return lat, lon, nx, ny, int(round(float(getattr(ds0, "DX", 9000))))


def extract_sfc(ds):
    t2m = np.asarray(ds.variables["T2"][0], dtype=np.float64) - 273.15
    td2m = np.asarray(wrf.getvar(ds, "td2", units="degC"), dtype=np.float64)
    uv10 = np.asarray(wrf.getvar(ds, "uvmet10", units="m s-1"), dtype=np.float64)
    u10, v10 = uv10[0], uv10[1]
    mslp = np.asarray(wrf.getvar(ds, "slp", units="hPa"), dtype=np.float64)
    psfc = np.asarray(ds.variables["PSFC"][0], dtype=np.float64) / 100.0

    rainc = np.asarray(ds.variables["RAINC"][0], dtype=np.float64)
    rainnc = np.asarray(ds.variables["RAINNC"][0], dtype=np.float64)
    precip = rainc + rainnc
    if "RAINSH" in ds.variables:
        precip = precip + np.asarray(ds.variables["RAINSH"][0], dtype=np.float64)
    bucket_mm = float(getattr(ds, "BUCKET_MM", -1.0))
    if bucket_mm > 0:
        if "I_RAINC" in ds.variables:
            precip += np.asarray(ds.variables["I_RAINC"][0], dtype=np.float64) * bucket_mm
        if "I_RAINNC" in ds.variables:
            precip += np.asarray(ds.variables["I_RAINNC"][0], dtype=np.float64) * bucket_mm

    snow = np.asarray(ds.variables["SNOWNC"][0], dtype=np.float64)
    graupel = np.asarray(ds.variables["GRAUPELNC"][0], dtype=np.float64)

    cfrac = np.asarray(wrf.getvar(ds, "cloudfrac", vert_type="height_agl"), dtype=np.float64) * 100.0
    cloud_low = np.clip(cfrac[0], 0.0, 100.0)
    cloud_mid = np.clip(cfrac[1], 0.0, 100.0)
    cloud_high = np.clip(cfrac[2], 0.0, 100.0)

    cape2d = np.asarray(wrf.getvar(ds, "cape_2d"), dtype=np.float64)
    mucape = cape2d[0]

    cape3d = np.asarray(wrf.getvar(ds, "cape_3d"), dtype=np.float64)
    sbcape = cape3d[0, 0, :, :]
    sbcin = cape3d[1, 0, :, :]

    refl_max = np.asarray(wrf.getvar(ds, "mdbz"), dtype=np.float64)

    return {
        "t2m": t2m, "td2m": td2m, "u10": u10, "v10": v10,
        "mslp": mslp, "psfc": psfc,
        "precip_total": precip, "snow_total": snow, "graupel_total": graupel,
        "cloud_low": cloud_low, "cloud_mid": cloud_mid, "cloud_high": cloud_high,
        "sbcape": sbcape, "sbcin": sbcin, "mucape": mucape, "refl_max": refl_max,
    }


def extract_lev(ds, psfc_hpa):
    p = wrf.getvar(ds, "pressure")  # hPa
    tc = wrf.getvar(ds, "tc")
    rh = wrf.getvar(ds, "rh")
    uv = wrf.getvar(ds, "uvmet", units="m s-1")
    z = wrf.getvar(ds, "z", units="m")

    t_lev = np.asarray(wrf.interplevel(tc, p, LEVELS), dtype=np.float64)
    rh_lev = np.asarray(wrf.interplevel(rh, p, LEVELS), dtype=np.float64)
    u_lev = np.asarray(wrf.interplevel(uv[0], p, LEVELS), dtype=np.float64)
    v_lev = np.asarray(wrf.interplevel(uv[1], p, LEVELS), dtype=np.float64)
    z_lev = np.asarray(wrf.interplevel(z, p, LEVELS), dtype=np.float64)

    # Yer altinda kalan seviyeleri (level > psfc) maskele
    for i, lv in enumerate(LEVELS):
        underground = lv > psfc_hpa
        t_lev[i][underground] = np.nan
        rh_lev[i][underground] = np.nan
        u_lev[i][underground] = np.nan
        v_lev[i][underground] = np.nan
        z_lev[i][underground] = np.nan

    return {"t": t_lev, "rh": rh_lev, "u": u_lev, "v": v_lev, "z": z_lev}


def write_sfc_file(out_path, data, valid_ts, init_iso, fhour, ny, nx):
    with nc.Dataset(out_path, "w", format="NETCDF4") as out:
        out.createDimension("time", 1)
        out.createDimension("y", ny)
        out.createDimension("x", nx)

        vt = out.createVariable("time", "i8", ("time",))
        vt.units = "seconds since 1970-01-01 00:00:00"
        vt.calendar = "standard"
        vt.long_name = "Valid time (UTC)"
        vt[:] = [valid_ts]

        for name, units, scale, long_name, extra in SFC_SPECS:
            var = out.createVariable(
                name, "i2", ("time", "y", "x"),
                zlib=True, complevel=4, shuffle=True, fill_value=FILL_INT16
            )
            var.set_auto_maskandscale(False)
            var.units = units
            var.long_name = long_name
            var.scale_factor = float(scale)
            for k, v in extra.items():
                setattr(var, k, v)
            var[0, :, :] = pack_int16(data[name], scale)

        out.model = "anadoluwrf"
        out.init_time = init_iso
        out.forecast_hour = int(fhour)
        out.domain = DOMAIN
        out.schema = 1


def write_lev_file(out_path, data, valid_ts, init_iso, fhour, ny, nx):
    with nc.Dataset(out_path, "w", format="NETCDF4") as out:
        out.createDimension("time", 1)
        out.createDimension("level", len(LEVELS))
        out.createDimension("y", ny)
        out.createDimension("x", nx)

        vt = out.createVariable("time", "i8", ("time",))
        vt.units = "seconds since 1970-01-01 00:00:00"
        vt.calendar = "standard"
        vt.long_name = "Valid time (UTC)"
        vt[:] = [valid_ts]

        vl = out.createVariable("level", "i4", ("level",))
        vl.units = "hPa"
        vl.long_name = "Pressure level"
        vl[:] = LEVELS

        for name, units, scale, long_name in LEV_SPECS:
            var = out.createVariable(
                name, "i2", ("time", "level", "y", "x"),
                zlib=True, complevel=4, shuffle=True, fill_value=FILL_INT16
            )
            var.set_auto_maskandscale(False)
            var.units = units
            var.long_name = long_name
            var.scale_factor = float(scale)
            var[0, :, :, :] = pack_int16(data[name], scale)

        out.model = "anadoluwrf"
        out.init_time = init_iso
        out.forecast_hour = int(fhour)
        out.domain = DOMAIN
        out.schema = 1


def validate_all(file_records, grid_path, ny, nx):
    expected_hours = set(range(0, LEAD_HOURS + 1))
    seen_sfc, seen_lev = set(), set()
    prev_precip, prev_snow = None, None

    if os.path.getsize(grid_path) > MAX_BYTES:
        raise RuntimeError("grid.nc 24 MB sinirini asiyor!")

    for rec in file_records:
        p = rec["local_path"]
        sz = os.path.getsize(p)
        if sz > MAX_BYTES:
            raise RuntimeError(f"Dosya 24 MB sinirini asiyor: {p} ({sz} B)")
        if sz != rec["bytes"] or sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"Manifest bytes/sha256 uyusmazligi: {p}")

        with nc.Dataset(p, "r") as ds:
            assert len(ds.dimensions["y"]) == ny and len(ds.dimensions["x"]) == nx
            if rec["kind"] == "sfc":
                hr = rec["hour"]
                seen_sfc.add(hr)
                for name, *_ in SFC_SPECS:
                    assert name in ds.variables, f"Eksik degisken: {name}"
                t2m = ds.variables["t2m"][0]
                mslp = ds.variables["mslp"][0]
                u10 = ds.variables["u10"][0]
                v10 = ds.variables["v10"][0]
                precip = ds.variables["precip_total"][0]
                snow = ds.variables["snow_total"][0]
                assert np.nanmin(t2m) >= -50 and np.nanmax(t2m) <= 55, "t2m aralik disi"
                assert np.nanmin(mslp) >= 930 and np.nanmax(mslp) <= 1070, "mslp aralik disi"
                wspd = np.hypot(u10, v10)
                assert np.nanmax(wspd) < 100.0, "10m ruzgar >= 100 m/s"
                for c in ("cloud_low", "cloud_mid", "cloud_high"):
                    cv = ds.variables[c][0]
                    assert np.nanmin(cv) >= 0 and np.nanmax(cv) <= 100, f"{c} aralik disi"
                if hr == 0:
                    assert np.nanmax(np.abs(precip)) <= 0.05, "f000 precip_total sifir degil"
                    assert np.nanmax(np.abs(snow)) <= 0.05, "f000 snow_total sifir degil"
                else:
                    assert np.nanmin(precip - prev_precip) >= -0.051, f"f{hr:03d} precip_total azaldi"
                    assert np.nanmin(snow - prev_snow) >= -0.051, f"f{hr:03d} snow_total azaldi"
                assert np.nanmax(snow - precip) <= 0.051, f"f{hr:03d} snow_total > precip_total"
                prev_precip = np.array(precip, dtype=np.float64)
                prev_snow = np.array(snow, dtype=np.float64)
            elif rec["kind"] == "lev":
                hr = rec["hour"]
                seen_lev.add(hr)
                for name, *_ in LEV_SPECS:
                    assert name in ds.variables, f"Eksik degisken: {name}"
                rh = ds.variables["rh"][0]
                assert np.nanmin(rh) >= 0 and np.nanmax(rh) <= 110, "rh aralik disi"
                wspd = np.hypot(ds.variables["u"][0], ds.variables["v"][0])
                assert np.nanmax(wspd) < 100.0, "lev ruzgar >= 100 m/s"
                sfc_path = p.replace("_lev_", "_sfc_")
                with nc.Dataset(sfc_path, "r") as sds:
                    psfc = np.array(sds.variables["psfc"][0], dtype=np.float64)
                t_raw = ds.variables["t"]
                t_raw.set_auto_maskandscale(False)
                t_i16 = t_raw[0]
                for i, lv in enumerate(LEVELS):
                    ug = lv > psfc
                    if np.any(ug):
                        assert np.all(t_i16[i][ug] == FILL_INT16), f"f{hr:03d} {lv} hPa yer alti maskelenmemis"

    assert seen_sfc == expected_hours, f"Eksik sfc saatleri: {expected_hours - seen_sfc}"
    assert seen_lev == expected_hours, f"Eksik lev saatleri: {expected_hours - seen_lev}"
    print("[DENETIM] Tum otomatik kontroller BASARILI.")


def print_city_table(sfc_path, lat, lon, fhour):
    print(f"\n--- UC SEHIR DENETIM TABLOSU (f{fhour:03d}) ---")
    print(f"{'Sehir':<10} {'t2m (C)':>8} {'precip (mm)':>12} {'hiz (m/s)':>10} {'yon (deg)':>10}")
    with nc.Dataset(sfc_path, "r") as ds:
        t2m = ds.variables["t2m"][0]
        pr = ds.variables["precip_total"][0]
        u10 = ds.variables["u10"][0]
        v10 = ds.variables["v10"][0]
        for name, clat, clon in CHECK_CITIES:
            dist = (lat - clat) ** 2 + (lon - clon) ** 2
            iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
            u, v = float(u10[iy, ix]), float(v10[iy, ix])
            spd = np.hypot(u, v)
            wdir = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
            print(f"{name:<10} {float(t2m[iy, ix]):>8.2f} {float(pr[iy, ix]):>12.2f} {spd:>10.2f} {wdir:>10.1f}")


def s3_client():
    endpoint = os.environ["ATMOSFER_R2_ENDPOINT"]
    key_id = os.environ["ATMOSFER_R2_KEY_ID"]
    secret = os.environ["ATMOSFER_R2_SECRET"]
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        region_name="auto",
        config=Config(retries={"max_attempts": 3, "mode": "standard"}),
    )


def upload_with_verify(client, bucket, local_path, key, content_type="application/x-netcdf"):
    expected_size = os.path.getsize(local_path)
    for attempt in range(1, 4):
        try:
            client.upload_file(local_path, bucket, key, ExtraArgs={"ContentType": content_type})
            head = client.head_object(Bucket=bucket, Key=key)
            if int(head["ContentLength"]) != expected_size:
                raise RuntimeError(f"Boyut uyusmazligi: {key}")
            return
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Yukleme 3 denemede basarisiz: {key}") from exc
            time.sleep(2 * attempt)


def main():
    wrf_files = sorted(glob.glob(os.path.join(WRF_DIR, f"wrfout_{DOMAIN}_*")))
    if not wrf_files:
        raise RuntimeError(f"wrfout dosyalari bulunamadi: {WRF_DIR}")

    with nc.Dataset(wrf_files[0], "r") as ds0:
        init_dt = parse_wrf_time(ds0)
        run_id = init_dt.strftime("%Y%m%d%H")
        init_iso = init_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        run_dir = os.path.join(OUT_ROOT, "runs", run_id, DOMAIN)
        os.makedirs(run_dir, exist_ok=True)
        grid_path = os.path.join(run_dir, "grid.nc")
        lat, lon, nx, ny, dx_m = write_grid(ds0, init_iso, grid_path)

    file_records = []
    max_sfc, max_lev, total_bytes = 0, 0, os.path.getsize(grid_path)
    sample_f12_path = None

    for wf in wrf_files:
        with nc.Dataset(wf, "r") as ds:
            vdt = parse_wrf_time(ds)
            diff_sec = int((vdt - init_dt).total_seconds())
            if diff_sec % 3600 != 0:
                raise RuntimeError(f"Saatlik olmayan adim: {wf}")
            fhour = diff_sec // 3600
            if fhour < 0 or fhour > LEAD_HOURS:
                continue

            valid_ts = int(vdt.timestamp())
            valid_iso = vdt.strftime("%Y-%m-%dT%H:%M:%SZ")

            sfc_data = extract_sfc(ds)
            sfc_name = f"anadoluwrf_{run_id}_{DOMAIN}_sfc_f{fhour:03d}.nc"
            sfc_local = os.path.join(run_dir, sfc_name)
            write_sfc_file(sfc_local, sfc_data, valid_ts, init_iso, fhour, ny, nx)

            lev_data = extract_lev(ds, sfc_data["psfc"])
            lev_name = f"anadoluwrf_{run_id}_{DOMAIN}_lev_f{fhour:03d}.nc"
            lev_local = os.path.join(run_dir, lev_name)
            write_lev_file(lev_local, lev_data, valid_ts, init_iso, fhour, ny, nx)

            for kind, local_p, fname in (("sfc", sfc_local, sfc_name), ("lev", lev_local, lev_name)):
                sz = os.path.getsize(local_p)
                total_bytes += sz
                if kind == "sfc":
                    max_sfc = max(max_sfc, sz)
                    if fhour == 12:
                        sample_f12_path = local_p
                else:
                    max_lev = max(max_lev, sz)
                file_records.append({
                    "local_path": local_p,
                    "path": f"runs/{run_id}/{DOMAIN}/{fname}",
                    "kind": kind,
                    "hour": fhour,
                    "valid_time": valid_iso,
                    "bytes": sz,
                    "sha256": sha256_file(local_p),
                })

    validate_all(file_records, grid_path, ny, nx)
    print(f"[BOYUT] En buyuk sfc: {max_sfc/1e6:.2f} MB | En buyuk lev: {max_lev/1e6:.2f} MB | Toplam: {total_bytes/1e6:.2f} MB")
    if sample_f12_path:
        print_city_table(sample_f12_path, lat, lon, 12)

    # Yukleme oncesi 4 deniz noktasi denetimi
    with nc.Dataset(grid_path) as gds:
        lm_key = next(k for k in ("land_mask", "landmask", "LANDMASK") if k in gds.variables)
        glm = np.asarray(gds.variables[lm_key][:])
        if glm.ndim == 3:
            glm = glm[0]
    sea_pts = [
        ("Karadeniz", 42.0, 30.0),
        ("Marmara",   40.8, 28.0),
        ("Ege",       38.6, 26.0),
        ("Antalya",   36.5, 31.0),
    ]
    for name, plat, plon in sea_pts:
        j, i = np.unravel_index(np.argmin((lat - plat) ** 2 + (lon - plon) ** 2), lat.shape)
        if int(glm[j, i]) != 0:
            raise RuntimeError(f"Yukleme durduruldu: {name} ({plat},{plon}) grid.nc icinde kara (landmask={int(glm[j,i])})!")
    print("[OK] 4 deniz noktasi (Karadeniz, Marmara, Ege, Antalya) grid.nc icinde deniz (LANDMASK=0).")

    # R2 yukleme
    bucket = os.environ["ATMOSFER_R2_BUCKET"]
    client = s3_client()

    existing_runs = []
    try:
        obj = client.get_object(Bucket=bucket, Key="manifest.json")
        old_manifest = json.loads(obj["Body"].read().decode("utf-8"))
        existing_runs = old_manifest.get("runs", [])
        if existing_runs and existing_runs[0].get("init_time", "") > init_iso:
            print(f"[ATLA] Kovadaki en yeni run ({existing_runs[0]['init_time']}) daha yeni.")
            return
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") not in ("NoSuchKey", "404"):
            raise RuntimeError("Kovadaki manifest.json okunamadi, yukleme durduruldu.") from e

    # Once veri dosyalari yuklenir
    grid_key = f"runs/{run_id}/{DOMAIN}/grid.nc"
    upload_with_verify(client, bucket, grid_path, grid_key)
    for rec in file_records:
        upload_with_verify(client, bucket, rec["local_path"], rec["path"])

    # Yeni manifest olusturulur ve EN SON yuklenir
    new_run = {
        "id": run_id,
        "init_time": init_iso,
        "last_hour": LEAD_HOURS,
        "lead_hours": LEAD_HOURS,
        "model_top_hpa": MODEL_TOP_HPA,
        "driver": "ECMWF 0.25",
        "spinup_hours": 3,
        "domains": [
            {
                "id": DOMAIN,
                "dx_m": dx_m,
                "nx": nx,
                "ny": ny,
                "grid": {
                    "path": grid_key,
                    "bytes": os.path.getsize(grid_path),
                    "sha256": sha256_file(grid_path),
                },
                "files": [
                    {k: v for k, v in r.items() if k != "local_path"}
                    for r in file_records
                ],
            }
        ],
    }

    merged_runs = [new_run] + [r for r in existing_runs if r.get("id") not in (run_id, "2026122606")]
    manifest = {
        "schema": 1,
        "model": "anadoluwrf",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attribution": {
            "name": "AnadoluWRF",
            "site": "https://anadoluwrf.org",
            "x": X_ACCOUNT_URL,
        },
        "runs": merged_runs[:2],
    }

    manifest_local = os.path.join(OUT_ROOT, "manifest.json")
    with open(manifest_local, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    upload_with_verify(client, bucket, manifest_local, "manifest.json", content_type="application/json")
    print("[TAMAM] Tum dosyalar ve manifest.json R2 kovasina yuklendi.")
    print("\n--- MANIFEST.JSON ---")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
