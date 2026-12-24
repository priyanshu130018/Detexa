"""Synthetic domestic UPI payment events. No customer data or model fitting."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "backend/data/synthetic/india_upi_v1"
SEED = 20251217
N, USERS, PEOPLE, SHOPS = 600_000, 6000, 18000, 6500
START = pd.Timestamp("2025-01-01", tz="Asia/Kolkata")
SCENARIOS = ["ordinary", "impersonation", "account_takeover", "merchant_scam",
             "investment_scam", "misdirected_qr", "unobserved_other"]


def generate():
    OUT.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(SEED)
    def save(frame,name):
        frame.to_csv(OUT / (name+".csv"),index=False)
    def draw(weights,size):
        return rng.choice(len(weights),size,p=weights/np.sum(weights))

    # Stable account profiles, staggered enrolment and occasional handset migration.
    joined = rng.integers(-1800, -15, USERS)
    joined[:800] = rng.integers(0,135,800)
    weight = rng.lognormal(0,.78,USERS)
    spend = rng.lognormal(-.125,.50,USERS)
    late = rng.random(USERS)<.14
    switch = np.where(rng.random(USERS)<.22,rng.integers(10,180,USERS),999)
    banks = draw(np.arange(1,13)**-.7, USERS)
    save(pd.DataFrame({"customer_id":np.arange(USERS),"bank_id":banks,
                       "opened_date":(START+pd.to_timedelta(joined,unit="D")).date}),"customers")
    # Device slots include occasional secondary devices shared by household pairs.
    devices = rng.permutation(USERS*2+USERS//2)
    os_type = rng.choice(["android","ios"],len(devices),p=[.89,.11])
    u = draw(weight*(181-np.maximum(joined,0)),N)
    first = np.maximum(joined[u],0)
    day = rng.integers(first,181)
    hour = draw(np.array([2,1,1,1,1,2,5,9,13,14,13,13,16,18,14,12,12,15,19,21,20,16,10,5]),N)
    hour = (hour+late[u]*3)%24
    time = day*86400+hour*3600+rng.integers(0,3600,N)
    # Episodes are sampled before event attributes. Benign bursts use the same timing process.
    scenario = np.zeros(N,dtype=np.int8)
    episode = np.zeros(N,dtype=int)
    sizes = rng.choice([1,2,3,4],1200,p=[.72,.18,.07,.03])
    kinds = rng.choice([1,2,3,4,5,6],len(sizes),p=[.27,.17,.18,.15,.13,.10])
    sizes = np.r_[sizes,rng.integers(2,5,5000)]
    kinds = np.r_[kinds,np.zeros(5000,dtype=int)]
    starts = np.r_[0,np.cumsum(sizes)[:-1]]
    idx = np.repeat(np.arange(len(sizes)),sizes)
    length = len(idx)
    s = slice(0,length)
    u[s] = u[starts[idx]]
    scenario[s] = kinds[idx]
    episode[s] = idx+1
    time[s] = np.minimum(181*86400-3001,time[starts[idx]])+rng.integers(0,3000,length)
    # A payer cannot initiate two payments in the same second in this simulation.
    while True:
        duplicate = pd.DataFrame({"u":u,"t":time}).duplicated().to_numpy()
        if not duplicate.any():
            break
        time[duplicate] += 1
    day = time//86400
    fraud = scenario>0
    # All scenarios overlap with ordinary customer behaviour.
    p_shop = np.array([.63,.23,.44,.96,.29,.72,.63])
    shop = rng.random(N)<p_shop[scenario]
    shop_weights = np.arange(1,SHOPS+1)**-.68
    favorites = draw(shop_weights,USERS*14).reshape(USERS,14)
    contacts = rng.integers(0,PEOPLE,(USERS,9))
    familiar = rng.random(N)<np.where((scenario>0)&(scenario!=6),.23,.69)
    personal = np.where(familiar,contacts[u,draw(np.arange(1,10)**-1.2,N)],rng.integers(0,PEOPLE,N))
    merchant = np.where(familiar,favorites[u,draw(np.arange(1,15)**-.85,N)],draw(shop_weights,N))
    # Concentrate some payments among overlapping recipient groups, also used by legitimate payers.
    focused = rng.random(N)<np.where((scenario>0)&(scenario!=6),.42,.018)
    pool = rng.choice(PEOPLE,180,replace=False)
    stores = rng.choice(SHOPS,85,replace=False)
    personal[focused] = rng.choice(pool,focused.sum())
    merchant[focused] = rng.choice(stores,focused.sum())
    recipient = np.where(shop,PEOPLE+merchant,personal)
    same = (rng.random(length)<np.where(fraud[s],.78,.35)) & (scenario[s]!=6)
    recipient[s] = np.where(same,recipient[starts[idx]],recipient[s])
    shop = recipient>=PEOPLE
    category = rng.choice(["grocery","food","transport","retail","bills","services"],SHOPS,
                          p=[.29,.22,.13,.19,.09,.08])
    recipients = rng.permutation(PEOPLE+SHOPS)
    save(pd.DataFrame({"recipient_id":recipients,"payment_type":np.where(np.arange(len(recipients))<PEOPLE,"P2P","P2M"),
                       "category":np.r_[np.repeat("person",PEOPLE),category],
                       "bank_id":draw(np.arange(1,13)**-.7,len(recipients))}).sort_values("recipient_id"),"recipients")
    slot = u+(day>=switch[u])*USERS
    secondary = rng.random(N)<np.where(scenario==2,.52,.027)
    slot[secondary] = 2*USERS+u[secondary]//2
    device = devices[slot]
    save(pd.DataFrame({"device_id":np.arange(len(devices)),"platform":os_type}),"devices")
    # Low-value retail plus a long tail of larger bills and discretionary purchases.
    medians = dict(grocery=165,food=150,transport=95,retail=340,bills=950,services=390)
    store_median = np.array([medians[c] for c in category])
    median = np.where(shop,store_median[np.maximum(0,recipient-PEOPLE)],1350.)
    amount = median*spend[u]*rng.lognormal(0,1.10,N)
    amount *= np.where(shop & (rng.random(N)<.042),7.,1.)
    amount *= np.where((day%30)<5,1.12,1.)
    amount *= np.array([1,1.9,2.4,1.6,3.1,1.25,1])[scenario]
    unit = rng.choice([1,100,1000,5000,10000],N,p=[.09,.42,.21,.12,.16])
    paise = np.clip(np.rint(amount*100/unit)*unit,100,10_000_000).astype(int)
    qr = rng.random(N)<np.where(scenario==5,.93,np.where(shop,.71,.19))
    mode = np.where(qr,"qr",np.where(rng.random(N)<np.where(shop,.75,.16),"intent","direct"))
    # Failed attempts have no settled loss. Their results become visible after the request.
    failed = rng.random(N)<np.array([.032,.062,.21,.05,.057,.048,.032])[scenario]
    delay = rng.integers(1,46,N)
    lag = np.clip(np.ceil(rng.lognormal(1.85,.88,N)),1,45).astype(int)
    order = np.argsort(time,kind="stable")
    tx = np.arange(1,N+1)
    stamp = START+pd.to_timedelta(time[order],unit="s")
    rid = recipients[recipient[order]]
    save(pd.DataFrame(dict(transaction_id=tx,event_time=stamp,customer_id=u[order],recipient_id=rid,
                           device_id=device[order],payment_type=np.where(shop[order],"P2M","P2P"),
                           initiation=mode[order],amount_paise=paise[order],currency="INR")),"events")
    save(pd.DataFrame(dict(transaction_id=tx,result_time=stamp+pd.to_timedelta(delay[order],unit="s"),
                           status=np.where(failed[order],"failed","settled"))),"results")
    # Private simulation truth, kept separate from the authorisation feed.
    save(pd.DataFrame(dict(transaction_id=tx,is_fraud=fraud[order].astype(int),
                           scenario=np.array(SCENARIOS)[scenario[order]],
                           incident_id=np.where(fraud,episode,0)[order],
                           label_available_at=stamp+pd.to_timedelta(np.where(fraud,lag,45)[order],unit="D"),
                           gross_fraud_paise=np.where(fraud & ~failed,paise,0)[order])),"labels")


if __name__ == "__main__":
    generate()
