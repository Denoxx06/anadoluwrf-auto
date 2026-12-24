import os, sys, subprocess
from datetime import datetime, timezone
from ecmwf.opendata import Client

run_date = os.environ.get("RUN_DATE")  # YYYYMMDD
run_hour = os.environ.get("RUN_HOUR")  # 00 veya 12

if not run_date or not run_hour:
    now = datetime.now(timezone.utc)
    run_date = now.strftime("%Y%m%d")
    run_hour = "00" if now.hour < 18 else "12"

out_dir = os.path.abspath("ecmwf_data")
os.makedirs(out_dir, exist_ok=True)

client = Client(source="azure", model="ifs", resol="0p25")
steps = list(range(0, 25, 3))  # 0, 3, 6, ..., 24 saat

sfc_raw = os.path.join(out_dir, "ifs_sfc_raw.grib2")
pl_raw  = os.path.join(out_dir, "ifs_pl_raw.grib2")
sfc_out = os.path.join(out_dir, "ifs_sfc.grib2")
pl_out  = os.path.join(out_dir, "ifs_pl.grib2")

print(f"ECMWF IFS 0.25° indiriliyor: {run_date} {run_hour}Z (0-24h)")
client.retrieve(
    date=run_date, time=int(run_hour), step=steps, type="fc",
    param=["2t", "2d", "10u", "10v", "msl", "sp", "skt", "lsm", "sd", "ci", "stl1", "swvl1"],
    target=sfc_raw,
)
client.retrieve(
    date=run_date, time=int(run_hour), step=steps, type="fc",
    levtype="pl", levelist=[1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50],
    param=["t", "u", "v", "gh", "r", "q"],
    target=pl_raw,
)

for src, dst in [(sfc_raw, sfc_out), (pl_raw, pl_out)]:
    subprocess.run(["grib_set", "-r", "-s", "packingType=grid_simple", src, dst], check=True)
    os.remove(src)

print("ECMWF verileri hazir:", sfc_out, pl_out)
