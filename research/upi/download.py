"""Fetch the public research datasets without touching existing model inputs."""
from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2] / "backend/data/raw/upi_research"


def fetch(url):
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.mendeley-public-dataset.1+json, */*"}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        return response.read()


def save(folder, name, data, expected=None):
    if Path(name).name != name or ":" in name:
        raise ValueError(name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
    else:
        with path.open("xb") as out:
            out.write(data)
    print(name, len(data), flush=True)
    return {"file": name, "sha256": digest, "bytes": len(data)}


def download(item):
    folder, ref = item
    dest = ROOT / folder
    files = []
    if folder == "mendeley":
        source = "https://data.mendeley.com/datasets/wsc4tkgk26/1"
        blob = fetch("https://data.mendeley.com/public-api/zip/wsc4tkgk26/download/1")
        z = zipfile.ZipFile(io.BytesIO(blob))
        names = {Path(n).name: n for n in z.namelist()}
        for entry in json.loads(fetch("https://data.mendeley.com/public-api/datasets/wsc4tkgk26/files?folder_id=root&version=1")):
            info = entry["content_details"]
            name = entry["filename"]
            files.append(save(dest, name, z.read(names[name]), info["sha256_hash"]))
        z.close()
    else:
        source = "https://www.kaggle.com/datasets/" + ref
        archive = fetch("https://api.kaggle.com/v1/datasets/download/" + ref)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for name in z.namelist():
                if name.endswith(".csv"):
                    files.append(save(dest, name, z.read(name)))
    if not files:
        raise ValueError(source)
    return {"source": source, "files": files}


if __name__ == "__main__":
    refs = {"benchmark": "rohit8527kmr7518/digital-payment-fraud-detection-benchmark",
            "inr_2024": "skullagos5246/upi-transactions-2024-dataset",
            "mendeley": None, "behavior_reference": "omsshete/upi-fraud-detection-dataset"}
    with ThreadPoolExecutor(4) as pool:
        manifest = dict(zip(refs, pool.map(download, refs.items())))
    Path(__file__).with_name("sources.json").write_text(json.dumps(manifest, indent=2)+"\n")
