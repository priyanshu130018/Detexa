"""Capture the active June replay before stream trimming and verify terminal outcomes."""
import csv
import json
import time
from pathlib import Path
from urllib.request import urlopen
import redis

ROOT = Path(__file__).resolve().parents[1]/"data/synthetic/india_upi_v1"
OUT = ROOT/"comparison"


def status():
    with urlopen("http://127.0.0.1:8771/shadow/feed",timeout=10) as stream:
        return json.loads(stream.readline().decode().removeprefix("data: "))


def capture():
    client = redis.Redis(host="127.0.0.1",port=16475,decode_responses=True,socket_timeout=20)
    stream, = client.scan_iter(match="detexa:shadow:v1:demo-*:scores",count=10000)
    prefix = stream.removesuffix("scores")
    path = OUT/(stream.split(":")[3]+"-june.csv")
    last = "0-0"
    count = 0
    if path.exists():
        with path.open() as f:
            for row in csv.reader(f):
                last = row[0]
                count += 1
    print(path, count,flush=True)
    limits = status()["limits"]
    failures = 0
    with path.open("a",newline="") as f:
        writer = csv.writer(f)
        while True:
            try:
                info = status()
                while True:
                    batch = client.xrange(stream,min="("+last,count=2000)
                    if not batch:
                        break
                    for key,row in batch:
                        assert int(row["transaction_ref"])==495216+count
                        writer.writerow([key,row["transaction_ref"],row["event_time"],row["baseline"],row["score"],row["above_threshold"],row["model"]])
                        last = key
                        count += 1
                    f.flush()
                assert info["limits"]==limits
                if info["phase"]=="error":
                    raise RuntimeError("Replay halted")
                if info["phase"]=="complete":
                    assert count==104785 and info["count"]==info["mature"]==600000
                    assert client.zcard(prefix+"feedback")==0
                    assert client.scard(prefix+"seen:confirmed")==info["confirmed"]==1687
                    info.update(score_file=path.name,rows=count,feedback_pending=0)
                    (OUT/"june_final.json").write_text(json.dumps(info,indent=2))
                    print("Complete",count,flush=True)
                    return
                if count//5000!=(count+200)//5000 or count<3000:
                    print(info["stamp"],count,flush=True)
                failures = 0
            except (OSError,redis.exceptions.ConnectionError,redis.exceptions.TimeoutError):
                failures += 1
                if failures>10:
                    raise
            time.sleep(12)


if __name__=="__main__":
    capture()
