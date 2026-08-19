"""Download every third-party dataset the study depends on.

All sources are open access and require no credentials:
  * GDSC release 8.5 bulk dose-response  (Sanger Institute)
  * PubChem PUG-REST                     (structures, resolved in s02)
  * ChEMBL 37 REST API                   (replication set, resolved in s04)
"""
import sys, time, requests
from config import RAW, GDSC_FILES


def fetch(url: str, dest, retries: int = 4) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached  {dest.name}")
        return
    delay = 2
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            print(f"  ok      {dest.name}  ({dest.stat().st_size/1e6:.1f} MB)")
            return
        except Exception as exc:                       # noqa: BLE001
            print(f"  retry {attempt+1}/{retries} {dest.name}: {exc}", file=sys.stderr)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"failed to download {url}")


def main() -> None:
    print("Downloading GDSC release 8.5 ...")
    for name, url in GDSC_FILES.items():
        fetch(url, RAW / name)


if __name__ == "__main__":
    main()
