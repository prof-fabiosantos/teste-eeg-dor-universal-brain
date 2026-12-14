"""Baixa do OpenNeuro (espelho público S3, sem login) as 26 gravações do ds005284: ~1,7 GB."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://s3.amazonaws.com/openneuro.org/ds005284"
OUT = Path(__file__).resolve().parent / "dados_dor" / "ds005284"


def get(job):
    url, dst = job
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urlretrieve(url, tmp)
        tmp.replace(dst)
        print(dst.name, flush=True)


jobs = [(f"{URL}/{f}", OUT / f) for f in ("participants.tsv", "README")]
for i in range(1, 27):
    s = f"sub-{i:03d}"
    for f in ("channels.tsv", "events.tsv", "eeg.json", "eeg.bdf"):
        n = f"{s}_task-26ByBiosemi_{f}"
        jobs.append((f"{URL}/{s}/eeg/{n}", OUT / s / n))
with ThreadPoolExecutor(6) as ex:
    list(ex.map(get, jobs))
print(len(list(OUT.glob("sub-*/*.bdf"))), "gravações em", OUT)
