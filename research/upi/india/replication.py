"""Replay the locked models on a new seed in a separate local directory."""
import json
import runpy
import joblib
import generate
import train
import first_payment
import rolling_payment
from combine import risk
from threadpoolctl import threadpool_limits

def replicate():
    here = train.HERE
    baseline = joblib.load(train.OUT/"D_XGBoost.joblib")
    selected = json.loads((here/"combined_selection.json").read_text())["winner"]
    candidate = joblib.load(first_payment.DEST/(selected+".joblib"))
    seed = 20261218
    dest = train.DATA / "synthetic" / f"replication_{seed}"
    dest.mkdir(exist_ok=True)
    # Redirect V1 generation, audit and input loaders for this process only.
    generate.SEED = seed
    generate.OUT = generate.HERE = dest
    train.ROOT = train.HERE = first_payment.ROOT = rolling_payment.ROOT = dest
    generate.generate()
    print("Generated",seed,flush=True)
    runpy.run_path(str(here/"audit.py"))
    x,e,l,m = first_payment.build()
    x = rolling_payment.rolling(x,e)
    results = {}
    for name,b,fn in [("original",baseline,train.predict),(selected,candidate,risk)]:
        p = fn(b,x.loc[m["June"],b["features"]].to_numpy(dtype=float))
        item = first_payment.scorecard(l[m["June"]],p,b["threshold"])
        results[name] = item
        print(name,item["first_hits"],item["TP"],item["FP"],item["value_recall"],flush=True)
    (here/"replication.json").write_text(json.dumps(dict(seed=seed,results=results),indent=2)+"\n")

if __name__=="__main__":
    with threadpool_limits(limits=2):
        replicate()
