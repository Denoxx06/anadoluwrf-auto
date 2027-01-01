#!/usr/bin/env python3
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_URL = "https://noaa-nam-pds.s3.amazonaws.com"
FHOURS = list(range(0, 27, 3))  # 00, 03, ..., 24


def url_exists(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def pick_latest_cycle():
    now = datetime.now(timezone.utc)
    # En son 00/06/12/18Z cevriminden geriye dogru hazir olani bul
    cycle_hour = (now.hour // 6) * 6
    cand = now.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
    for _ in range(6):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.strftime("%H")
        test_url = f"{BASE_URL}/nam.{ymd}/nam.t{hh}z.awphys24.tm00.grib2"
        if url_exists(test_url):
            return ymd, hh
        cand -= timedelta(hours=6)
    raise RuntimeError("Hazir NAM 12km cevrimi bulunamadi.")


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "nam_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    ymd = os.environ.get("RUN_DATE", "").strip()
    hh = os.environ.get("RUN_CYCLE", "").strip()
    if not (ymd and hh):
        ymd, hh = pick_latest_cycle()
    else:
        hh = hh.zfill(2)

    print(f"NAM 12km secilen cevrim: {ymd} {hh}Z")
    for fh in FHOURS:
        fname = f"nam.t{hh}z.awphys{fh:02d}.tm00.grib2"
        url = f"{BASE_URL}/nam.{ymd}/{fname}"
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Mevcut, atlaniyor: {fname}")
            continue
        print(f"Indiriliyor: {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"OK: {fname} ({dest.stat().st_size // 1024} KB)")

    (out_dir / "cycle.txt").write_text(f"{ymd}{hh}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
