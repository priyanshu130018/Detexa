"""Structural checks on all files. Exploratory analysis restricted to January-August."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from generate import ROOT, KINDS, START, DAY
from features import seconds

HERE = Path(__file__).parent
lines = ['# Detexa India UPI V2 audit','']
def table(header, rows):
    lines.extend(['| '+' | '.join(header)+' |','|'+'---|'*len(header)])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')


def audit():
    read = pd.read_parquet
    recipients = read(ROOT/'recipients.parquet').set_index('recipient_id')
    users = read(ROOT/'customers.parquet').set_index('customer_id')
    devices = read(ROOT/'devices.parquet').set_index('device_id')
    assert all(df.index.is_unique and not df.isna().any().any() for df in [recipients,users,devices])
    assert (recipients.account_day<=recipients.handle_day).all()
    history, reports, months, numeric = [], [], [], []
    counts = defaultdict(Counter)
    segments = defaultdict(lambda:np.zeros(6,dtype='int64'))
    total = last = ties = checks = 0
    def segment(key,mask):
        segments[key] += [mask.sum(),(mask&bad).sum(),(mask&first).sum(),gross[mask].sum(),
                          (mask&first&merchant).sum(),(mask&failed).sum()]
    for m in range(1,13):
        folder = ROOT/f'{m:02}'
        e,f,l,z = [read(folder/(name+'.parquet')) for name in ['events','features','labels','results']]
        n = len(e)
        assert np.array_equal(e.transaction_id,np.arange(total+1,total+n+1))
        for frame in [e,f,l,z]:
            assert e.transaction_id.equals(frame.transaction_id) and not frame.isna().any().any()
        assert np.isfinite(f.select_dtypes('number')).all().all()
        assert not set(f.columns)&(set(l.columns)|set(z.columns)|{'customer_id','device_id','recipient_id'})-{'transaction_id'}
        assert (e.event_time.dt.month==m).all() and (e.event_time.dt.year==2025).all()
        assert e.event_time.is_monotonic_increasing and not e.duplicated(['customer_id','event_time']).any()
        ties += e.event_time.duplicated().sum()
        assert e.currency.eq('INR').all() and e.amount_paise.between(100,10000000).all()
        assert (z.result_time>e.event_time).all() and (l.label_available_at>z.result_time).all()
        assert (l.label_available_at<=e.event_time+pd.Timedelta(days=60)).all()
        t = seconds(e.event_time)
        meta = recipients.loc[e.recipient_id].reset_index(drop=True)
        assert e.device_id.isin(devices.index).all() and (users.loc[e.customer_id].joined_day.to_numpy()<=t//DAY).all()
        assert (f.handle_age_days==t//DAY-meta.handle_day).all() and f.handle_age_days.min()>=0
        merchant = e.payment_type.eq('P2M')
        assert merchant.equals(meta.category.ne('personal'))
        bad,first,failed,gross = l.is_fraud,l.first_attempt,~z.settled,l.gross_fraud_paise
        assert bad.equals(l.incident_id.gt(0)) and bad.equals(l.scenario.ne('ordinary'))
        assert first.equals(bad & ~l.incident_id.duplicated())
        assert l.incident_id[bad].min()>last
        last = l.incident_id.max()
        assert e[bad].groupby(l.incident_id).customer_id.nunique().max()==1
        assert gross.equals(e.amount_paise.where(bad & ~failed,0))
        assert (f.distinct_senders_24h<=f.recipient_attempts_24h).all()
        assert (f.distinct_senders_24h>=0).all() and (f.cluster_confirmed_30d>=f.recipient_confirmed_30d).all()
        history.append(e[['customer_id','recipient_id','amount_paise']].assign(t=t))
        h = pd.concat(history,ignore_index=True)
        history = history[-2:]
        reports.append(pd.DataFrame(dict(r=e.recipient_id,c=meta.settlement_cluster,t=seconds(l.label_available_at)))[bad])
        log = pd.concat(reports)
        for i in [0,n//2,n-1,int(f.recipient_confirmed_30d.argmax()),int(f.distinct_senders_24h.argmax())]:
            past = h[(h.t<t[i])&(h.t>=t[i]-30*DAY)]
            rr = past[past.recipient_id==e.recipient_id[i]]
            uu = past[past.customer_id==e.customer_id[i]]
            confirmed = log[(log.t<t[i])&(log.t>=t[i]-30*DAY)]
            assert f.distinct_senders_24h[i]==rr[rr.t>=t[i]-DAY].customer_id.nunique()
            assert f.payer_attempts_30d[i]==len(uu) and f.recipient_attempts_30d[i]==len(rr)
            assert f.pair_attempts_30d[i]==(rr.customer_id==e.customer_id[i]).sum()
            assert f.recipient_confirmed_30d[i]==(confirmed.r==e.recipient_id[i]).sum()
            assert f.cluster_confirmed_30d[i]==(confirmed.c==meta.settlement_cluster[i]).sum()
            checks += 1
        for col in ['customer_id','recipient_id','device_id']:
            counts[col].update(e[col].value_counts().to_dict())
        total += n
        months.append([m,('development' if m<=8 else 'validation' if m<=10 else 'test'),n,
                       *([bad.sum(),first.sum(),round(gross.sum()/100,2)] if m<=8 else ['held out']*3)])
        print('checked',m)
        if m>8:
            continue
        numeric.append(f.select_dtypes('number').drop(columns='transaction_id').astype('float32').assign(opening=first))
        segment('All',e.amount_paise.gt(0))
        for kind in KINDS[1:]:
            segment('Scenario / '+kind,l.scenario==kind)
        new = f.pair_attempts_30d.eq(0)
        for name,mask in {'P2M':merchant,'P2P':~merchant,'P2M unfamiliar':merchant&new,
                          'P2M repeat':merchant&~new,'P2P unfamiliar':~merchant&new,'P2P repeat':~merchant&~new,
                          'Verified merchant':f.verified_merchant,'Unverified merchant':merchant&~f.verified_merchant,
                          'Recent binding':f.recent_binding,'Recent SIM signal':f.recent_sim_change,
                          'Cold payer':f.payer_attempts_30d.eq(0),'No recipient history':f.recipient_attempts_30d.eq(0),
                          'Handle age <30 days':f.handle_age_days.lt(30),'Recipient complaint':f.recipient_confirmed_30d.gt(0),
                          'Cluster complaint':f.cluster_confirmed_30d.gt(0),'At least 5 senders/day':f.distinct_senders_24h.ge(5),
                          'Above 3x payer mean':f.payer_amount_ratio.gt(3),'Above 3x recipient mean':f.recipient_amount_ratio.gt(3),
                          'INR 10000+':e.amount_paise.ge(1000000),'Failed':failed}.items():
            segment(name,mask)
        for col in ['category','name_check','initiation']:
            for val in f[col].unique():
                segment(col+' / '+val,f[col]==val)
    lines.extend([f'{total:,} unique requests, {last:,} distinct incident IDs (some payers recur). '
                  f'{ties:,} requests share a second with an earlier row. Windows exclude the entire current second.',
                  '', 'All months passed ID alignment, required-field completeness, finite numerical values, '
                  'payer-second uniqueness, references, INR bounds, chronology, incident opening and settlement reconciliation. '
                  f'{checks} direct window checks passed across month boundaries and high-activity rows.',''])
    table(['Entity','Observed','Used more than once','Max payments'],[[k,len(v),sum(i>1 for i in v.values()),max(v.values())] for k,v in counts.items()])
    table(['Month IST','Split','Requests','Fraud attempts','Incidents','Settled fraud INR'],months)
    lines.extend(['## January–August exploratory analysis','',
                  'Rows overlap. Unfamiliar means no prior pair attempt in 30 days. Opening means earliest fraud attempt per incident, even if failed. '
                  'Lift compares the segment fraud rate to the development baseline. Scenario rows are private labels.',''])
    a,b,c,*_ = segments['All']
    table(['Segment','N','Fraud','Fraud %','Lift','First','First coverage %','Merchant first','Gross fraud INR','Failed'],
          [[k,n,j,round(100*j/n,4),round(j*a/(n*b),2),o,round(100*o/c,2),p,f'{g/100:,.2f}',d]
           for k,(n,j,o,g,p,d) in segments.items() if n])
    frame = pd.concat(numeric,ignore_index=True)
    opening = frame.pop('opening')
    lines.extend(['## Numerical feature distributions','', 'Amounts are in paise. Ratios default to 1 and means to 0 with no history.',''])
    table(['Feature','Zero %','Median','P95','P99','Max','First median'],
          [[k,*[round(float(x),3) for x in [(v==0).mean()*100,*v.quantile([.5,.95,.99]),v.max(),v[opening].median()]]] for k,v in frame.items()])
    corr = frame.corr()
    table(['Features with absolute Pearson r ≥ 0.7','Other feature','r'],
          [[k,j,round(corr.loc[k,j],3)] for i,k in enumerate(corr) for j in corr.columns[:i] if abs(corr.loc[k,j])>=.7])
    (HERE/'audit.md').write_text('\n'.join(lines),encoding='utf8')
    (HERE/'sha256.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()+'\n'
                                            for p in sorted(ROOT.rglob('*.parquet'))),encoding='utf8')


if __name__=='__main__':
    audit()
