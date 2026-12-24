"""Generate independent monthly files with persistent entities and hidden incident truth."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / 'backend/data/synthetic/india_upi_v2'
START = pd.Timestamp('2025-01-01', tz='Asia/Kolkata')
U, P, M = 18000, 48000, 22000
DAY = 86400
KINDS = 'ordinary impersonation takeover fake_store investment qr_swap merchant_hijack refund_scam fake_support loan_fee delivery_scam charity_scam job_scam sim_swap unknown'.split()
CATS = 'personal grocery food transport retail utilities medical tuition services'.split()


def generate():
    rng = np.random.default_rng(20251219)
    pick, rand, integers = rng.choice, rng.random, rng.integers
    ROOT.mkdir(parents=True, exist_ok=True)
    weights = rng.lognormal(0, .78, U)
    spend = rng.lognormal(-.125, .5, U)
    joined = integers(-1900, -30, U)
    joined[:2600] = integers(0, 335, 2600)
    switch = joined.clip(0) + integers(1, 970, U)
    sim = joined.clip(0) + integers(1, 1700, U)
    devices = rng.permutation(3*U)
    people = integers(0, P, (U, 10))
    shops = integers(P, P+M, (U, 18))
    category = np.r_[np.zeros(P, int), pick(np.arange(1,9), M, p=[.26,.2,.14,.17,.08,.045,.025,.08])]
    verified = (np.arange(P+M)>=P) & (rand(P+M)<.72)
    account = integers(-2400, -1, P+M)
    vpa = np.floor(account*rand(P+M)).astype(int)
    # New handles can only enter the general sampling pool after opening.
    new = np.r_[np.arange(P-5000,P),np.arange(P+M-2500,P+M)]
    account[new] = integers(-50, 320, len(new))
    vpa[new] = account[new] + integers(0, 30, len(new))
    network = integers(0, 11000, P+M)
    popularity = rng.lognormal(0, 1.25, P+M)
    rid = rng.permutation(P+M)
    pd.DataFrame(dict(recipient_id=rid,bank_id=integers(1,19,P+M),account_day=account,
                      handle_day=vpa,category=np.array(CATS)[category],verified_merchant=verified,
                      settlement_cluster=network)).sort_values('recipient_id').to_parquet(ROOT/'recipients.parquet',index=False)
    pd.DataFrame(dict(customer_id=np.arange(U),bank_id=integers(1,19,U),joined_day=joined)).to_parquet(ROOT/'customers.parquet',index=False)
    pd.DataFrame(dict(device_id=devices,platform=pick(['android','ios'],3*U,p=[.89,.11]))).to_parquet(ROOT/'devices.parquet',index=False)
    tx = incident = 0
    for month in range(1,13):
        folder = ROOT / f'{month:02}'
        folder.mkdir(exist_ok=True)
        date = START.replace(month=month)
        d0, days = (date-START).days, date.days_in_month
        n = days*(7650+month*100)
        w = weights*(joined<=d0)
        u = pick(U,n,p=w/w.sum())
        h = np.array([2,1,1,1,1,2,5,9,13,14,13,13,16,18,14,12,13,15,19,22,21,16,10,5])
        t = integers(d0,d0+days,n)*DAY + pick(24,n,p=h/h.sum())*3600 + integers(0,3600,n)
        count = 540+month*10
        sizes = np.r_[pick([1,2,3,4],count,p=[.71,.18,.08,.03]),integers(2,5,2050)]
        mix = np.array([14,12,9,9,8,5+month,7,8,5,5,3,3+month,4,5])
        kinds = np.r_[pick(np.arange(1,15),count,p=mix/mix.sum()),np.zeros(2050,int)]
        idx = np.repeat(np.arange(len(sizes)),sizes)
        base = np.r_[0,sizes.cumsum()[:-1]][idx]
        s = slice(0,len(idx))
        k = np.zeros(n,int)
        k[s] = kinds[idx]
        u[s] = u[base]
        t[s] = np.minimum(t[base],(d0+days)*DAY-3601)+integers(0,3600,len(idx))
        while True:
            dup = pd.Series(u*40000000+t).duplicated().to_numpy()
            if not dup.any():
                break
            t[dup] = np.minimum(t[dup]+1,(d0+days)*DAY-1)
        day = t//DAY
        fraud = k>0
        ids = np.zeros(n,int)
        ids[s] = np.where(k[s]>0,incident+idx+1,0)
        incident += count
        targeted = (k>0)&(k!=14)
        merchant = rand(n)<np.array([.63,.14,.42,.96,.25,.62,1,.64,.26,.35,.78,.48,.28,.39,.63])[k]
        r = np.empty(n,int)
        for is_shop, fav, low, high in [(False,people,0,P),(True,shops,P,P+M)]:
            mask = merchant==is_shop
            available = np.arange(low,high)
            available = available[vpa[available]<=d0]
            p = popularity[available]
            r[mask] = pick(available,mask.sum(),p=p/p.sum())
            rank = np.arange(1,fav.shape[1]+1)**-.9
            familiar = fav[u,pick(len(rank),n,p=rank/rank.sum())]
            known = mask & (vpa[familiar]<=day) & (rand(n)<np.where(targeted,.16,.61))
            r[known] = familiar[known]
            # Rotating campaigns share settlement links. Legitimate payers also use these endpoints.
            pool = available[np.isin(network[available],pick(11000,22,replace=False))]
            fresh = available[vpa[available]>=d0-45]
            pool = np.r_[pool,pick(fresh,25)]
            focus = mask & (rand(n)<np.where(targeted,.46-.012*month,.009))
            r[focus] = pick(pool,focus.sum())
        hijack = k==6
        candidates = np.flatnonzero(verified & (vpa<=d0-50))
        compromised = pick(candidates,12,replace=False)
        mask = hijack | (merchant & (rand(n)<.0012))
        r[mask] = pick(compromised,mask.sum())
        same = (rand(len(idx))<np.where(targeted[s],.74,.34)) & (vpa[r[base]]<=day[s])
        r[s] = np.where(same,r[base],r[s])
        merchant = r>=P
        cat = category[r]
        median = np.array([1250,165,150,95,420,980,1750,4800,390])[cat]
        amount = median*spend[u]*rng.lognormal(0,1.05,n)
        rent = (~merchant)&(rand(n)<np.where(date.day+day-d0<=6,.09,.013))
        amount[rent] = rng.lognormal(9.4,.48,rent.sum())
        amount[merchant & (rand(n)<.041)] *= 7
        amount *= np.array([1,1.9,2.4,1.7,3.2,1.2,1.6,1.5,2,1.4,1.1,1,1.8,2.5,1])[k]
        unit = pick([1,100,1000,5000,10000],n,p=[.09,.42,.21,.12,.16])
        paise = np.clip(np.rint(amount*100/unit)*unit,100,10000000).astype(int)
        alt = rand(n)<np.where(np.isin(k,[2,13]),.38,.026)
        device = devices[np.where(alt,2*U+u//2,u+U*(day>=switch[u]))]
        bind = (day>=switch[u])&(day-switch[u]<3) | (alt & (rand(n)<.11))
        sim_recent = ((day>=sim[u])&(day-sim[u]<3)) | ((k==13)&(rand(n)<.55))
        qr = rand(n)<np.where(k==5,.93,np.where(merchant,.68,.16))
        mode = np.where(qr,'qr',np.where(rand(n)<np.where(merchant,.72,.14),'intent','direct'))
        mode[(~merchant)&(rand(n)<np.where(np.isin(k,[7,8,10]),.36,.04))] = 'collect'
        mismatch = rand(n)<np.where(np.isin(k,[1,3,5,7,8]),.18,.035)
        name = np.where(rand(n)<.13,'unavailable',np.where(mismatch,'mismatch','match'))
        failed = rand(n)<np.where(np.isin(k,[2,13]),.19,np.where(targeted,.058,.033))
        lag = np.clip(np.ceil(rng.lognormal(1.95,.95,n)),1,60).astype(int)
        order = np.argsort(t,kind='stable')
        stamp = START+pd.to_timedelta(t[order],unit='s')
        tid = np.arange(tx+1,tx+n+1)
        tx += n
        def save(file,**cols):
            frame = pd.DataFrame(dict(transaction_id=tid,**{key:a[order] for key,a in cols.items()}))
            if file=='events':
                frame['event_time'] = stamp
                frame['currency'] = 'INR'
            elif file=='labels':
                frame['label_available_at'] = stamp+pd.to_timedelta(np.where(fraud,lag,60)[order],unit='D')
                frame['first_attempt'] = frame.is_fraud & ~frame.incident_id.duplicated()
            else:
                frame['result_time'] = stamp+pd.to_timedelta(integers(1,46,n),unit='s')
            frame.to_parquet(folder/(file+'.parquet'),index=False,compression='zstd')
        save('events',customer_id=u,recipient_id=rid[r],device_id=device,amount_paise=paise,
             payment_type=np.where(merchant,'P2M','P2P'),initiation=mode,name_check=name,
             recent_binding=bind,recent_sim_change=sim_recent)
        save('results',settled=~failed)
        save('labels',is_fraud=fraud,incident_id=ids,scenario=np.array(KINDS)[k],
             gross_fraud_paise=np.where(fraud & ~failed,paise,0))
        print(month,tx)


if __name__=='__main__':
    generate()
