import os, re
from datetime import datetime, timedelta

run_date = os.environ["RUN_DATE"]  # YYYYMMDD
run_hour = int(os.environ["RUN_HOUR"])  # 0 veya 12
start = datetime.strptime(f"{run_date}{run_hour:02d}", "%Y%m%d%H")
end = start + timedelta(hours=24)

s_str = start.strftime("%Y-%m-%d_%H:00:00")
e_str = end.strftime("%Y-%m-%d_%H:00:00")

# namelist.wps
with open("namelist.wps", "r") as f:
    txt = f.read()
txt = re.sub(r"start_date\s*=.*", f"start_date = '{s_str}',", txt)
txt = re.sub(r"end_date\s*=.*",   f"end_date   = '{e_str}',", txt)
with open("namelist.wps", "w") as f:
    f.write(txt)

# namelist.input
with open("namelist.input", "r") as f:
    txt = f.read()
repls = {
    "run_days": "0", "run_hours": "24",
    "start_year": f"{start.year}", "start_month": f"{start.month:02d}",
    "start_day": f"{start.day:02d}", "start_hour": f"{start.hour:02d}",
    "end_year": f"{end.year}", "end_month": f"{end.month:02d}",
    "end_day": f"{end.day:02d}", "end_hour": f"{end.hour:02d}",
}
for k, v in repls.items():
    txt = re.sub(rf"({k}\s*=\s*)[^\n]+", rf"\g<1>{v},", txt)
with open("namelist.input", "w") as f:
    f.write(txt)

print(f"Namelist guncellendi: {s_str} -> {e_str}")
