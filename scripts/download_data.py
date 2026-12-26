"""Download the public challenge CSV after verifying its published checksum."""
from pathlib import Path
import hashlib
from urllib.request import urlopen
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import DATA_PATH,SHA256
URLS=[
    "https://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/AdityaDabrase/ab-testing-email-marketing/main/data/raw/hillstrom.csv",
]
if DATA_PATH.exists() and hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()==SHA256:
    print("Verified existing challenge CSV.")
    sys.exit(0)
for url in URLS:
    try:
        with urlopen(url,timeout=25) as r:
            blob=r.read()
        if hashlib.sha256(blob).hexdigest()!=SHA256:
            raise ValueError("checksum mismatch")
        DATA_PATH.parent.mkdir(exist_ok=True)
        DATA_PATH.write_bytes(blob)
        print(f"Verified and downloaded {DATA_PATH.name}")
        break
    except Exception as exc:
        print(f"Data source unavailable or invalid: {exc}")
else:
    raise SystemExit("No verified copy downloaded. See data/README.md.")
