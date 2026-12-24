"""Point-in-time feature extraction. Counts include attempts regardless of settlement."""
import numpy as np
import pandas as pd
from generate import ROOT, START, DAY

STRIDE = 50000000


def seconds(stamp):
    return (stamp-START).dt.total_seconds().to_numpy(dtype=np.int64)


def build():
    recipients = pd.read_parquet(ROOT/'recipients.parquet').set_index('recipient_id')
    reports, history = [], []
    for month in range(1,13):
        folder = ROOT/f'{month:02}'
        e = pd.read_parquet(folder/'events.parquet')
        meta = recipients.loc[e.recipient_id].reset_index(drop=True)
        now = seconds(e.event_time)
        day = now//DAY
        n = len(e)
        out = e[['transaction_id','amount_paise','payment_type','initiation','name_check',
                 'recent_binding','recent_sim_change']].copy()
        out['hour'] = now//3600%24
        out['weekday'] = e.event_time.dt.weekday
        out['category'] = meta.category
        out['verified_merchant'] = meta.verified_merchant
        out['account_age_days'] = day-meta.account_day
        out['handle_age_days'] = day-meta.handle_day
        current = e[['customer_id','recipient_id','device_id','amount_paise']].assign(time=now)
        history.append(current)
        h = pd.concat(history,ignore_index=True)
        history = history[-2:]
        t = h.time.to_numpy()
        u, r, d = (h[c].to_numpy(dtype=np.int64) for c in ['customer_id','recipient_id','device_id'])
        pair = u*70000+r
        for name, key, windows in [('payer',u,[3600,DAY,30*DAY]),('recipient',r,[3600,DAY,30*DAY]),
                                  ('pair',pair,[30*DAY]),('payer_device',u*54000+d,[30*DAY])]:
            code = key*STRIDE+t
            order = code.argsort()
            sorted_code = code[order]
            q = code[-n:]
            end = sorted_code.searchsorted(q)
            for w in windows:
                begin = sorted_code.searchsorted(q-w)
                count = end-begin
                suffix = {3600:'1h',DAY:'24h',30*DAY:'30d'}[w]
                out[f'{name}_attempts_{suffix}'] = count
            if name in ('payer','recipient'):
                sums = np.r_[0,h.amount_paise.to_numpy()[order].cumsum()]
                avg = (sums[end]-sums[begin])/np.maximum(1,count)
                out[name+'_mean_paise_30d'] = avg
                out[name+'_amount_ratio'] = np.where(count,e.amount_paise/np.maximum(avg,1),1.)
        # Union of (payment, payment + 24h] intervals per payer-recipient pair.
        ix = np.lexsort((t,pair))
        linked = (np.diff(pair[ix])==0)&(np.diff(t[ix])<=DAY)
        code = r*STRIDE+t
        starts = np.sort(code[ix[np.r_[True,~linked]]])
        ends = np.sort(code[ix[np.r_[~linked,True]]]+DAY)
        out['distinct_senders_24h'] = starts.searchsorted(code[-n:])-ends.searchsorted(code[-n:])
        out['recipient_acceleration'] = (out.recipient_attempts_1h+1)/((out.recipient_attempts_24h-out.recipient_attempts_1h)/23+1)
        # Only confirmed complaint timestamps are consulted. Never expose target or result fields.
        l = pd.read_parquet(folder/'labels.parquet',columns=['is_fraud','label_available_at'])
        reports.append(pd.DataFrame(dict(recipient=r[-n:],cluster=meta.settlement_cluster,
                                         available=seconds(l.label_available_at)))[l.is_fraud])
        log = pd.concat(reports)
        for name,key in [('recipient',r[-n:]),('cluster',meta.settlement_cluster.to_numpy())]:
            events = np.sort((log[name].astype(np.int64)*STRIDE+log.available).to_numpy())
            query = key.astype(np.int64)*STRIDE+now
            out[name+'_confirmed_30d'] = events.searchsorted(query)-events.searchsorted(query-30*DAY)
        out.to_parquet(folder/'features.parquet',index=False,compression='zstd')
        print(month,len(out),len(out.columns)-1)


if __name__=='__main__':
    build()
