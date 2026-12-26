import os, subprocess
from datetime import datetime, timezone
from ecmwf.opendata import Client

run_date = os.environ.get("RUN_DATE")
run_hour = os.environ.get("RUN_HOUR")

if not run_date or not run_hour:
    now = datetime.now(timezone.utc)
    run_date = now.strftime("%Y%m%d")
    run_hour = "00" if now.hour < 18 else "12"

run_hour = str(run_hour).zfill(2)
stream = "scda" if run_hour in ("06", "18") else "oper"
sources = ["aws", "google", "ecmwf", "azure"] if stream == "scda" else ["azure", "aws", "google", "ecmwf"]

out_dir = os.path.abspath("ecmwf_data")
os.makedirs(out_dir, exist_ok=True)

steps = list(range(0, 25, 3))

def retrieve_with_fallback(**kwargs):
    last_err = None
    for src in sources:
        try:
            client = Client(source=src, model="ifs", resol="0p25")
            client.retrieve(**kwargs)
            return src
        except Exception as e:
            print(f"UYARI: source={src} basarisiz ({e}), sonraki kaynak deneniyor...")
            last_err = e
    raise last_err

print(f"ECMWF IFS 0.25° indiriliyor: {run_date} {run_hour}Z (stream={stream}, kaynak sirasi={sources}, 0-24h)")
for s in steps:
    sfc_raw = os.path.join(out_dir, f"ifs_{s:03d}_sfc_raw.grib2")
    pl_raw  = os.path.join(out_dir, f"ifs_{s:03d}_pl_raw.grib2")
    sfc_out = os.path.join(out_dir, f"ifs_{s:03d}_sfc.grib2")
    pl_out  = os.path.join(out_dir, f"ifs_{s:03d}_pl.grib2")

    retrieve_with_fallback(
        date=run_date, time=int(run_hour), step=s, type="fc", stream=stream,
        param=["2t", "2d", "10u", "10v", "msl", "sp", "skt", "lsm", "sd", "ci", "stl1", "swvl1"],
        target=sfc_raw,
    )
    retrieve_with_fallback(
        date=run_date, time=int(run_hour), step=s, type="fc", stream=stream,
        levtype="pl", levelist=[1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50],
        param=["t", "u", "v", "gh", "r", "q"],
        target=pl_raw,
    )

    for src, dst in [(sfc_raw, sfc_out), (pl_raw, pl_out)]:
        subprocess.run(["grib_set", "-r", "-s", "packingType=grid_simple", src, dst], check=True)
        os.remove(src)

print("ECMWF verileri hazir:", out_dir)
