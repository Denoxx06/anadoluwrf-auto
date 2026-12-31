import os
import requests

CLIENT_ID = os.environ["X_CLIENT_ID"]
CLIENT_SECRET = os.environ["X_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["X_REFRESH_TOKEN"]

RUN_LABEL = os.environ.get("RUN_LABEL", "Ankara 3 km ICON-EU")
RUN_HOUR = os.environ.get("RUN_HOUR", "")
NEXT_HOUR = os.environ.get("NEXT_HOUR", "")
TWEET_TYPE = os.environ.get("TWEET_TYPE", "done")

# 1. Token yenile
r = requests.post(
    "https://api.x.com/2/oauth2/token",
    auth=(CLIENT_ID, CLIENT_SECRET),
    data={
        "grant_type": "refresh_token",
        "refresh_token": REFRESH_TOKEN,
    },
    timeout=30,
)
r.raise_for_status()
tokens = r.json()

access_token = tokens["access_token"]
new_refresh_token = tokens.get("refresh_token", REFRESH_TOKEN)

with open(os.environ["GITHUB_ENV"], "a") as f:
    f.write(f"NEW_X_REFRESH_TOKEN={new_refresh_token}\n")

# 2. Mesajı seç
if TWEET_TYPE == "starting":
    text = (
        f"⏳ {RUN_LABEL} {RUN_HOUR}Z güncelleme saati yaklaşıyor!\n\n"
        f"Model koşusu başladı, güncel Ankara yağış, kar ve sıcaklık haritaları birazdan yayında olacak.\n\n"
        f"#WRF #Ankara #HavaDurumu"
    )
else:
    next_line = f"🕒 Bir sonraki güncelleme: {NEXT_HOUR}Z koşusu.\n\n" if NEXT_HOUR else ""
    text = (
        f"✅ {RUN_LABEL} {RUN_HOUR}Z koşusu güncellendi!\n\n"
        f"Ankara için en güncel haritalar yayında (link profilde).\n"
        f"{next_line}"
        f"#WRF #Ankara #HavaDurumu"
    )

# 3. Tweet at
t = requests.post(
    "https://api.x.com/2/tweets",
    headers={"Authorization": f"Bearer {access_token}"},
    json={"text": text},
    timeout=30,
)
print("X yanıtı:", t.status_code, t.text)
t.raise_for_status()
