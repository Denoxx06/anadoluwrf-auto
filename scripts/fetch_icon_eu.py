import bz2
import os
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUN_DATE = os.environ["RUN_DATE"]
RUN_HOUR = os.environ["RUN_HOUR"]
OUT_DIR = Path(os.environ.get("ICON_OUT_DIR", "icon_eu_data"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE = f"https://opendata.dwd.de/weather/nwp/icon-eu/grib/{RUN_HOUR}"
STEPS = [0, 3, 6, 9, 12, 15, 18, 21, 24]
PLEVELS = [1000, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200]
SFC_VARS = ["t_2m", "relhum_2m", "u_10m", "v_10m", "ps", "pmsl", "t_g"]
PL_VARS = ["t", "u", "v", "relhum", "fi"]

YMDH = f"{RUN_DATE}{RUN_HOUR}"


def download_and_convert(url: str, is_fi: bool, tmp_dir: Path, idx: int) -> Path:
    raw_bz2 = tmp_dir / f"raw_{idx:04d}.grib2.bz2"
    raw_grib = tmp_dir / f"raw_{idx:04d}.grib2"
    out_grib = tmp_dir / f"conv_{idx:04d}.grib2"

    last_err = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AnadoluWRF/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw_bz2.write_bytes(resp.read())
            break
        except Exception as e:
            last_err = e
    else:
        raise RuntimeError(f"Indirilemedi: {url} -> {last_err}")

    raw_grib.write_bytes(bz2.decompress(raw_bz2.read_bytes()))
    raw_bz2.unlink(missing_ok=True)

    if is_fi:
        # Jeopotansiyel (m2/s2) -> Jeopotansiyel Yukseklik (m), param 4 -> 5
        cmd = [
            "grib_set", "-r",
            "-s", "packingType=grid_simple,scaleValuesBy=0.10197162129779283,parameterNumber=5",
            str(raw_grib), str(out_grib),
        ]
    else:
        cmd = [
            "grib_set", "-r",
            "-s", "packingType=grid_simple",
            str(raw_grib), str(out_grib),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"grib_set hatasi ({url}): {res.stderr}")
    raw_grib.unlink(missing_ok=True)
    return out_grib


def fetch_step(fh: int):
    fh_str = f"{fh:03d}"
    out_file = OUT_DIR / f"icon_eu_{YMDH}_f{fh_str}.grib2"
    if out_file.exists() and out_file.stat().st_size > 100_000:
        print(f"[SKIP] {out_file.name} zaten var.")
        return

    tasks = []
    for v in SFC_VARS:
        url = f"{BASE}/{v}/icon-eu_europe_regular-lat-lon_single-level_{YMDH}_{fh_str}_{v.upper()}.grib2.bz2"
        tasks.append((url, False))
    for v in PL_VARS:
        for lvl in PLEVELS:
            url = f"{BASE}/{v}/icon-eu_europe_regular-lat-lon_pressure-level_{YMDH}_{fh_str}_{lvl}_{v.upper()}.grib2.bz2"
            tasks.append((url, v == "fi"))

    print(f"[f{fh_str}] {len(tasks)} ICON-EU dosyasi indiriliyor...")
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        results = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {
                ex.submit(download_and_convert, url, is_fi, tmp_dir, i): url
                for i, (url, is_fi) in enumerate(tasks)
            }
            for fut in as_completed(futs):
                results.append(fut.result())

        results.sort()
        with open(out_file, "wb") as fout:
            for p in results:
                fout.write(p.read_bytes())

    mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_file.name} ({mb:.1f} MB)")


def main():
    print(f"ICON-EU indiriliyor: {RUN_DATE} {RUN_HOUR}Z (0-24h)")
    for fh in STEPS:
        fetch_step(fh)
    print("Tum ICON-EU adimlari tamamlandi.")


if __name__ == "__main__":
    main()
