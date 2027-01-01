#!/usr/bin/env python3
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

SOURCES = [
    "https://noaa-gfs-bdp-pds.s3.amazonaws.com",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod",
]
FHOURS = list(range(0, 27, 3))  # 00, 03, ..., 24
HEADERS = {"User-Agent": "anadoluwrf-auto/1.0"}


def url_exists(url: str) -> bool:
    try:
        r = requests.head(url, headers=HEADERS, timeout=15, allow_redirects=True)
        if r.status_code == 200:
            return True
        r2 = requests.get(url, headers={**HEADERS, "Range": "bytes=0-1023"}, timeout=15, stream=True)
        ok = r2.status_code in (200, 206)
        r2.close()
        return ok
    except Exception:
        return False


def pick_latest_cycle():
    now = datetime.now(timezone.utc)
    cycle_hour = (now.hour // 6) * 6
    cand = now.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
    for _ in range(8):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.strftime("%H")
        for base in SOURCES:
            test_url = f"{base}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f024"
            if url_exists(test_url):
                return ymd, hh, base
        cand -= timedelta(hours=6)
    raise RuntimeError("Hazir GFS 0.25 cevrimi bulunamadi.")


def main():
    check_only = "--check" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--check"]
    out_dir = Path(args[0] if args else "gfs_data")

    ymd = os.environ.get("RUN_DATE", "").strip()
    hh = os.environ.get("RUN_CYCLE", "").strip()
    if ymd and hh:
        hh = hh.zfill(2)
        base = next((b for b in SOURCES if url_exists(f"{b}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f024")), SOURCES[0])
    else:
        ymd, hh, base = pick_latest_cycle()

    print(f"GFS 0.25 secilen cevrim: {ymd} {hh}Z | kaynak={base}")
    if check_only:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for fh in FHOURS:
        fname = f"gfs.t{hh}z.pgrb2.0p25.f{fh:03d}"
        url = f"{base}/gfs.{ymd}/{hh}/atmos/{fname}"
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 5_000_000:
            print(f"Mevcut, atlaniyor: {fname}")
            continue
        print(f"Indiriliyor: {url}")
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(f"OK: {fname} ({dest.stat().st_size // (1024 * 1024)} MB)")

    (out_dir / "cycle.txt").write_text(f"{ymd}{hh}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
