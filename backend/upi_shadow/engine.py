import hashlib
import io
import re
from datetime import datetime, timezone, timedelta, date
from pathlib import Path
from decimal import Decimal

import joblib
import numpy as np
from scipy.special import logit

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent/"data/synthetic/india_upi_v1/comparison/first_payment/combined_reports.joblib"
SHA256 = "ade5fd7f9c7624501ceaf9176247706d3d83d68f28e47d6359f5bc5e2f218489"
IST = timezone(timedelta(hours=5, minutes=30))
CATEGORIES = "bills food grocery person retail services transport".split()
FIELDS = """amount_paise merchant qr intent hour_ist weekend account_age_days prior_count prior_1h prior_24h
prior_30d known_failures_24h prior_mean_paise amount_to_prior_mean seconds_since_prior cold_start pair_count
new_recipient recipient_24h recipient_30d device_count unfamiliar_device distinct_payers payer_acquisition_rate
new_payer_share repeat_history device_share device_gap pair_gap same_last_recipient same_last_device
cat_bills cat_food cat_grocery cat_person cat_retail cat_services cat_transport category_deviation payer_deviation
payer_type_deviation payee_deviation acquisition_30d new_share_30d repeat_30d acquisition_60d infrequent_30d
recent_device_share pair_recency outside_recent_pair mature_new_5 mature_new_20 prior_confirmed_payers confirmed_share""".split()


def token(v):
    if not isinstance(v,(int,str)) or isinstance(v,bool) or not re.fullmatch(r"[A-Za-z0-9_.@-]{1,160}",str(v)):
        raise ValueError("invalid identifier")
    return str(v)


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.microsecond or dt.year<2000:
        raise ValueError("timezone-aware whole seconds required")
    return dt.astimezone(IST)


def parse(event):
    """Accept Detexa TransactionIngestionEvent plus verified UPI extension."""
    p = event["payload"]
    if p.get("transaction_type")!="UPI" or p.get("currency")!="INR" or p.get("transaction_direction")!="Debit":
        raise ValueError("unsupported payment")
    ctx = p["upi_context"]
    dt = timestamp(ctx["event_time"])
    age = (dt.date()-date.fromisoformat(ctx["opened_date"])).days
    amount = Decimal(str(p["amount"]))*100
    rail,mode,cat = ctx["payment_type"],ctx["initiation"],ctx["category"]
    if not (amount.is_finite() and 100<=amount<=10000000 and amount==int(amount) and age>=0):
        raise ValueError("amount or age outside V1 domain")
    if rail not in ("P2P","P2M") or mode not in ("qr","intent","direct") or cat not in CATEGORIES or (rail=="P2P")!=(cat=="person"):
        raise ValueError("invalid UPI context")
    args = ("payment",token(p["transaction_ref"]),int(dt.timestamp()),token(p["customer_id"]),
            token(ctx["recipient_id"]),token(p["device_fingerprint"]),cat,int(amount),rail)
    return args,(mode,dt.hour,dt.weekday()>=5,age)


def vector(args,context,state):
    mode,hour,weekend,age = context
    cat,amount,rail = args[-3:]
    (n,h,d,m,fail,total,gap,pair,rday,rm,dev,unique,rc,dgap,pgap,prev_r,prev_d,
     arrivals,new60,rare,used,five,twenty,reports,cd,ud,td,rd,elapsed) = map(float,state)
    days = elapsed/86400
    mean = total/n if n else 0
    # The offline export rounded these two float fields to eight significant digits.
    return [amount,rail=="P2M",mode=="qr",mode=="intent",hour,weekend,age,n,h,d,m,fail,
            float(f"{mean:.8g}"),float(f"{amount/mean:.8g}") if mean else 0,gap,n==0,pair,pair==0,
            rday,rm,dev,dev==0 and n>0,unique,unique/(days+7),(unique+1)/(rc+2),rc-unique,
            (dev+.1)/(n+1),dgap,pgap,prev_r,prev_d,*[cat==c for c in CATEGORIES],cd,ud,td,rd,
            arrivals/(min(30,days)+2),(arrivals+1)/(rm+2),rm-arrivals,new60/(min(60,days)+2),
            rare/(rm+1),(used+.25)/(m+1),min(pgap,2592000),pgap<0 or pgap>2592000,
            five/(rm+2),twenty/(rm+2),reports,reports/(unique+10)]


class State:
    def __init__(self,client,scope):
        self.client = client
        self.prefix = "detexa:shadow:v1:"+token(scope)+":"
        self.lua = client.register_script((HERE/"state.lua").read_text())

    def apply(self,args,pipe=None):
        return self.lua(keys=[self.prefix],args=args,client=pipe)


class Ensemble:
    def __init__(self,path=MODEL):
        blob = Path(path).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=SHA256:
            raise ValueError("unexpected model digest")
        self.b = joblib.load(io.BytesIO(blob))
        if self.b["features"]!=FIELDS or not self.b["feed"]:
            raise ValueError("unexpected feature schema")
        for model,_ in self.b["members"]:
            model.set_params(n_jobs=1)

    def score(self,rows):
        x = np.asarray(rows,dtype=float)
        if x.ndim!=2 or x.shape[1]!=54 or not np.isfinite(x).all():
            raise ValueError("invalid features")
        z = []
        for model,idx in self.b["members"]:
            p = model.predict_proba(x[:,idx])[:,1].astype(float)
            z.append(logit(np.clip(p,1e-10,1-1e-10)))
        z.extend([np.log1p(x[:,-2]),np.log1p(100*x[:,-1])])
        return self.b["calibrator"].predict_proba(np.column_stack(z))[:,1]
