import os
import requests

CLIENT_ID = os.environ["X_CLIENT_ID"]
CLIENT_SECRET = os.environ["X_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["X_REFRESH_TOKEN"]
RUN_LABEL = os.environ.get("RUN_LABEL", "Güncel")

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

# 2. Tweet at
text = (
    f"🌦️ AnadoluWRF {RUN_LABEL} koşusu güncellendi!\n\n"
    f"Ankara ve çevre iller için güncel yağış, kar ve sıcaklık haritaları yayında:\n"
    f"🔗 https://anadoluwrf.org\n\n"
    f"#WRF #Ankara #HavaDurumu"
)

t = requests.post(
    "https://api.x.com/2/tweets",
    headers={"Authorization": f"Bearer {access_token}"},
    json={"text": text},
    timeout=30,
)
print("X yanıtı:", t.status_code, t.text)
t.raise_for_status()
