#!/usr/bin/env python3
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

SOURCES = [
    "https://noaa-nam-pds.s3.amazonaws.com",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/nam/prod",
]
PREFIXES = ["awphys", "awip12"]
FHOURS = list(range(0, 27, 3))  # 00, 03, ..., 24
HEADERS = {"User-Agent": "anadoluwrf-auto/1.0"}


def url_exists(url: str) -> bool:
    try:
        r = requests.head(url, headers=HEADERS, timeout=15, allow_redirects=True)
        if r.status_code == 200:
            return True
        # Bazi sunucular HEAD yerine Range GET kabul eder
        r2 = requests.get(url, headers={**HEADERS, "Range": "bytes=0-1023"}, timeout=15, stream=True)
        ok = r2.status_code in (200, 206)
        r2.close()
        if not ok:
            print(f"  [yok {r.status_code}/{r2.status_code}] {url}")
        return ok
    except Exception as e:
        print(f"  [hata] {url} -> {e}")
        return False


def pick_latest_cycle():
    now = datetime.now(timezone.utc)
    cycle_hour = (now.hour // 6) * 6
    cand = now.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
    for _ in range(8):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.strftime("%H")
        for base in SOURCES:
            for pref in PREFIXES:
                test_url = f"{base}/nam.{ymd}/nam.t{hh}z.{pref}24.tm00.grib2"
                if url_exists(test_url):
                    return ymd, hh, base, pref
        cand -= timedelta(hours=6)
    raise RuntimeError("Hazir NAM 12km cevrimi bulunamadi (S3 ve NOMADS kontrol edildi).")


def main():
    check_only = "--check" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--check"]
    out_dir = Path(args[0] if args else "nam_data")

    ymd = os.environ.get("RUN_DATE", "").strip()
    hh = os.environ.get("RUN_CYCLE", "").strip()
    if ymd and hh:
        hh = hh.zfill(2)
        base, pref = SOURCES[0], PREFIXES[0]
        for b in SOURCES:
            for p in PREFIXES:
                if url_exists(f"{b}/nam.{ymd}/nam.t{hh}z.{p}24.tm00.grib2"):
                    base, pref = b, p
                    break
            else:
                continue
            break
    else:
        ymd, hh, base, pref = pick_latest_cycle()

    print(f"NAM 12km secilen cevrim: {ymd} {hh}Z | kaynak={base} | tip={pref}")
    if check_only:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for fh in FHOURS:
        fname = f"nam.t{hh}z.{pref}{fh:02d}.tm00.grib2"
        url = f"{base}/nam.{ymd}/{fname}"
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Mevcut, atlaniyor: {fname}")
            continue
        print(f"Indiriliyor: {url}")
        with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(f"OK: {fname} ({dest.stat().st_size // 1024} KB)")

    (out_dir / "cycle.txt").write_text(f"{ymd}{hh}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
