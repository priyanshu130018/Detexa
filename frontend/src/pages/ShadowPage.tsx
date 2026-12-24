import { useEffect, useState } from 'react';
import { Activity, Flag, Pause, Play, Radio, ShieldCheck } from 'lucide-react';
import './shadow.css';

type Row = {id:string; at:string; kind:string; amount:number; scores:number[]; flags:number[]};
type Stats = {tp:number; fp:number; value:number; first:number};
type Feed = {
  phase:string; count:number; stamp:string; confirmed:number; disagree:number; june_only?:boolean;
  alerts:number[]; limits:number[]; mature:number; frauds:number; total:number;
  first:number; metrics:Stats[]; rows:Row[]; diff:Row[];
};
const fmt = (v:number) => v.toLocaleString('en-IN');
const money = (p:number) => (p/100).toLocaleString('en-IN',{style:'currency', currency:'INR',minimumFractionDigits:0,maximumFractionDigits:2});
const pct = (v:number, d=1) => d ? (100*v/d).toFixed(2)+'%' : '—';
const names = ['Original XGBoost','Improved ensemble'];

export default function ShadowPage() {
  const [live,setLive] = useState<Feed>();
  const [frozen,freeze] = useState<Feed>();
  const [diff,filter] = useState(false);
  const [connected,connect] = useState(false);
  useEffect(()=>{
    document.title='UPI shadow comparison · Detexa';
    const source = new EventSource('/shadow/feed');
    source.onmessage = e => { setLive(JSON.parse(e.data)); connect(true); };
    source.onerror = () => connect(false);
    return () => source.close();
  },[]);
  const data=frozen ?? live;
  const status=!connected?'Connecting':live?.phase==='error'?'Replay stopped':frozen?'Paused':
    live?.phase==='complete'?'Complete':live?.phase==='live'?'Live replay':'Loading history';
  const ok=connected && live?.phase==='live' && !frozen;
  if (!data?.count) return <main className="shadow-ui"><div className="sh-wrap">{status} · Detexa UPI shadow</div></main>;
  const rows=diff?data.diff:data.rows;
  const metrics:[string,(s:Stats)=>string][]=[
    ['First payments caught',s=>pct(s.first,data.first)],
    ['Fraud recall',s=>pct(s.tp,data.frauds)],
    ['Precision',s=>pct(s.tp,s.tp+s.fp)],
    ['False positives',s=>fmt(s.fp)],
    ['False-positive rate',s=>pct(s.fp,data.mature-data.frauds)],
    ['Fraud value flagged',s=>money(s.value)],
    ['Value recall',s=>pct(s.value,data.total)]
  ];
  return <main className="shadow-ui">
   <header><div className="sh-wrap"><strong><ShieldCheck size={23}/>Detexa</strong>
    <span className="sh-tag">SYNTHETIC UPI</span>
    <span className={'sh-status '+(ok?'ok':'')}><Radio size={16}/>{status}</span>
   </div></header>
   <div className="sh-wrap">
    <section className="sh-title">
      <div><h1>Shadow comparison</h1><p>Two models score the same payments. Neither can approve or block a transaction.</p></div>
      <button onClick={()=>freeze(frozen?undefined:data)}>{frozen?<Play size={15}/>:<Pause size={15}/>}{frozen?'Resume':'Pause view'}</button>
    </section>
    {(!connected || live?.phase==='error') && <p role="alert">Feed unavailable. Showing the last snapshot.</p>}
    <section className="sh-overview">
     <div><small>Payments scored</small><b>{fmt(data.count)}</b><p>{data.stamp.slice(0,19)} IST</p></div>
     {names.map((n,i)=><div key={n}><small><i className={'sh-dot c'+i}/>{n}</small><b>{fmt(data.alerts[i])}</b><p>Flagged at ≥ {pct(data.limits[i])}</p></div>)}
     <div><small>Different flags</small><b>{fmt(data.disagree)}</b><p>{pct(data.disagree,data.count)} of payments</p></div>
    </section>
    <section className="sh-grid">
     <article>
      <div className="sh-bar"><h2><Activity size={18}/>Payment stream</h2>
       <div className="sh-tabs">{['Latest','Disagreements'].map((t,i)=><button key={t} aria-pressed={diff===!!i} onClick={()=>filter(!!i)}>{t}</button>)}</div>
      </div>
      <div className="sh-scroll"><table>
       <thead><tr><th>Payment / IST</th><th>Amount</th><th className="c0">Original</th><th className="c1">Improved</th></tr></thead>
       <tbody>{rows.map(r=><tr key={r.id}><td>#{r.id} <em>{r.kind}</em><small>{r.at.slice(5,19)}</small></td>
       <td>{money(r.amount)}</td>
       {r.scores.map((score,i)=><td className={'c'+i} key={i}><span className="sh-score">{!!r.flags[i]&&<Flag size={12} fill="currentColor" aria-label="Flagged"/>}{pct(score)}</span>
       <div className="sh-track"><div style={{width:Math.min(100,50*score/data.limits[i])+'%'}}/></div></td>)}</tr>)}</tbody>
      </table></div>
      {!rows.length&&<p className="sh-note">No differing flags yet.</p>}
      <p className="sh-note">Scores are fraud probabilities. The centre tick marks each model’s threshold.</p>
     </article>
     <aside>
      <article><div className="sh-bar"><h2>Delayed fraud feedback</h2></div>
       <div className="sh-note"><b>{fmt(data.confirmed)}</b> confirmed fraudulent attempts received<br/>
       <b>{fmt(data.count-data.mature)}</b> payments awaiting maturity</div>
       <div className="sh-progress"><div style={{width:pct(data.mature,data.count)}}/></div>
       <p className="sh-note">{fmt(data.mature)} payments past 45 days · {fmt(data.frauds)} fraud attempts · {fmt(data.first)} incidents</p>
       <table><thead><tr><th>Metric</th><th className="c0">Original</th><th className="c1">Improved</th></tr></thead>
        <tbody>{metrics.map(([label,get])=><tr key={label}><td>{label}</td>{data.metrics.map((s,i)=><td key={i}>{data.mature?get(s):'—'}</td>)}</tr>)}</tbody>
       </table>
       <p className="sh-note">Only mature payments enter these metrics. First payment means the opening attempt of a fraud incident.</p>
      </article>
      <article className="sh-note"><h2>Replay scope</h2><p>India UPI V1 · {data.june_only?'June 2025 only':'January–June 2025'}</p>
      <p>{data.june_only?'January–May history supplies features only. The comparison counts June payments with mature labels.':'Totals include the January–May history used to initialise Redis, including training data. June streams through Kafka.'} Flagged value is simulated exposure, not money saved.</p></article>
     </aside>
    </section>
   </div>
  </main>
}
