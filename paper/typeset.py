"""Typeset already frozen CSV entries. Run from the bundle root. No fit or analysis."""
from pathlib import Path
import csv
out=Path('paper/tables')
out.mkdir(parents=True,exist_ok=True)
def read(f):
    with open('results/final/tables/'+f+'.csv',encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))
def val(r,k,n=3):
    return f'{float(r[k]):.{n}f}' if r[k] else '--'
def tab(name,rows):
    assert rows and len(set(map(len,rows)))==1
    (out/(name+'.tex')).write_bytes((''.join(' & '.join(x)+r' \\'+'\n' for x in rows)).encode())
def p(r):
    name=r['policy'].replace('C-RPD-','').replace('GNN-','').replace('MAPPO-GAT-','').replace('Opt-FixedShare','Fixed-Share').replace('Opt-Rand','Random').replace('WDRO-','').replace('EmpBernstein-DRO','Emp. Bernstein').replace('EmpBernstein-Exp','Exp. Bernstein').replace('BinaryOFDMA-Fair','Opt-Binary').replace('StaticRPD','Static').replace('NonRobustDPP','Nonrobust')
    return name
def risk(r):
    return [val(r,k) for k in ('work_pct','battery_viol_pct','deadline_viol_pct')]+[val(r,'joint21_sum',0),val(r,'joint11_sum',0)]
def full(r):
    a=risk(r)
    return [a[0],val(r,'full_pct'),val(r,'end_queued_pct'),val(r,'net_j_slot',4),val(r,'scheduled_steps',1),*a[1:]]
def mark_best(rows,spec,qcol=8,qval='10'):
    qual=[r for r in rows if r[qcol]==qval]
    if not qual: return rows
    best={j:(max(float(r[j]) for r in qual) if d=='max' else min(float(r[j]) for r in qual)) for j,d in spec.items()}
    out=[]
    for r in rows:
        rr=list(r)
        if r[qcol]==qval:
            for j in spec:
                if float(r[j])==best[j]: rr[j]='\\textbf{'+rr[j]+'}'
        out.append(rr)
    return out
def mark_best_blocks(rows,spec,qcol):
    out=[]; start=0
    blocks=[r[0] for r in rows]
    while start<len(rows):
        end=start+1
        while end<len(rows) and rows[end][0]==rows[start][0]: end+=1
        out+=mark_best(rows[start:end],spec,qcol=qcol)
        start=end
    return out
def mark_time_rows(rows):
    out=[]
    for r in rows:
        if r[0]=='MLP' and r[1]=='1': r=[r[0],r[1]]+['\\textbf{'+x+'}' for x in r[2:]]
        out.append(r)
    return out
data=read('summary')
def sel(e,cond=None,clock='sync',**kw):
    return [r for r in data if r['exp']=='E'+str(e) and (cond==None or cond==r['condition']) and r['clock']==clock and all(r[k]==v for k,v in kw.items())]
for ch in ['sl','dl']:
    tab('e1'+ch,[[p(r)]+full(r) for r in sel(1,'base',channel='3gpp_inf_'+ch)])
tab('e2',[[p(r)]+full(r) for r in sel(2,'base',drift_mode='step')])
tab('e1sl',mark_best([[p(r)]+full(r) for r in sel(1,'base',channel='3gpp_inf_sl')],{1:'max',2:'max',3:'min',4:'max',6:'min',7:'min'}))
tab('e2',mark_best([[p(r)]+full(r) for r in sel(2,'base',drift_mode='step')],{1:'max',2:'max',3:'min',4:'max',6:'min',7:'min'}))
tab('drift',[[p(r)]+risk(r)+risk(t) for r,t in zip(sel(2,'base',drift_mode='stationary'),sel(2,'base',drift_mode='sinusoidal')) if p(r)==p(t)])
tab('load',[[r['load'],r['condition']]+full(r) for r in sorted(sel(2,policy='C-RPD-Opt',drift_mode='step'),key=lambda r:float(r['load'])) if r['condition'] in ['base','load','retain']])
tab('e3',[[r['deadline_ms'][0],p(r)]+full(r) for r in sel(3)])
tab('cuts',[[r['deadline_ms'][0],p(r),val(r,'early_exit_count',1),val(r,'native_short_completed',1),val(r,'mixed_steps_sum',0),val(r,'early_exit_saved_pct',2),val(r,'planned_payload_bits',0),val(r,'planned_compute_eq_bits',0)] for r in sel(3)])
sl=sel(4)
sg=sel(4,clock='segmented')
assert list(map(p,sl))==list(map(p,sg))
tab('e4',[[p(r)]+risk(r)+risk(s) for r,s in zip(sl,sg)])
sh_order=['FastPrior','MLP','IntraOnly','Full','Opt','Safe','Safe-Dual']
shrows=[[c,p(r)]+full(r) for c,arr in [('S',sl),('A',sg)] for name in sh_order for r in arr if p(r)==name]
tab('sh',mark_best_blocks(shrows,{2:'max',3:'max',4:'min',5:'max',7:'min',8:'min'},qcol=9))
tab('e5',[[r['users'],p(r),r['superframe_interval'],val(r,'work_pct'),val(r,'serial_mean_ms'),val(r,'serial_p95_ms'),val(r,'serial_p99_ms'),val(r,'serial_timeout_pct'),val(r,'barrier_mean_ms'),val(r,'barrier_p95_ms'),val(r,'barrier_p99_ms'),val(r,'barrier_timeout_pct')] for r in read('timing')])
txrows=[[p(r),r['superframe_interval'],val(r,'work_pct'),val(r,'full_pct'),val(r,'net_j_slot',4),val(r,'serial_p99_ms'),val(r,'serial_timeout_pct'),val(r,'barrier_p99_ms'),val(r,'barrier_timeout_pct')] for r in read('timing') if r['users']=='1000']
tab('time',mark_time_rows(txrows))
tab('active',[[r['users'],p(r),r['superframe_interval'],r['forward_slots'],val(r,'forward_mean_ms'),val(r,'forward_p99_ms'),val(r,'serial_p99_ms'),val(r,'serial_timeout_pct'),val(r,'barrier_p99_ms')] for r in read('timing_active_pooled')])
tab('e6',[[p(r) if r['condition']=='base' else r['condition']]+full(r) for r in sel(6,load='0.08') if r['condition']!='long'])
t=[r for r in sel(6,stress='False') if r['condition'].startswith('ocv')]
u=[r for r in sel(6,stress='True') if r['condition'].startswith('ocv')]
tab('ocv',[[r['condition'][4:],r['delay_b']]+risk(r)[:4]+risk(s)[:4]+[val(s,'missing_sum',0),val(s,'pending_sum',0)] for r,s in zip(t,u) if r['condition']==s['condition'] and r['delay_b']==s['delay_b']])
tab('primary',[[a,b,val(r,'a'),val(r,'b'),val(r,'delta'),'['+val(r,'low')+', '+val(r,'high')+']',val(r,'p',5),val(r,'holm',5)] for a,b,r in zip(['E1-SL','E2-step','E2-step'],['Work','BV','DV'],read('primary'))])
tab('experts',[[r['channel'],r['gamma']]+[val(r,k) for k in ['miss_pct','endpoint_pp','positive_pp','bound_pct']] for r in read('calibration_experts')])

deltas=[r for r in read('seed_deltas') if r['primary']=='True']
assert len(deltas)==30
tab('seeds',[[str(s)]+[val(r,'delta',4) for r in deltas if int(r['seed'])==s] for s in range(2100000,2100010)])
tab('perturb',[[r['exp'],p(r),r['clock']]+[val(r,k,0) for k in ['scheduled_steps_sum','offload_steps_sum','actual_tx_steps_sum','censored_offload_steps_sum','rate_labels_sum']]+risk(r)[:3] for r in read('perturbations')])
tab('extra',[[r['exp'],r['channel'][-2:].upper(),r['condition'].replace('_',' '),r['load']]+risk(r)+[val(r,'scheduled_steps',1),val(r,'end_queued_pct')] for r in read('sensitivity') if p(r)=='Opt' and r['exp']!='E6']+[['E6','SL',p(r),r['load']]+risk(r)+[val(r,'scheduled_steps',1),val(r,'end_queued_pct')] for r in sel(6,'long')])
tab('train',[[p(r),val(r,'training_time_s',1),val(r,'work_pct'),val(r,'work_pct_lo'),val(r,'work_pct_hi'),val(r,'battery_viol_pct'),val(r,'deadline_viol_pct')] for r in sl if r['training_time_s'] and float(r['training_time_s'])>0])
tab('timesplit',[[r['users'],p(r),val(r,'a_max_mean_ms'),val(r,'central_mean_ms'),val(r,'b_max_mean_ms'),val(r,'mlp_forward_mean_ms',4),val(r,'gat_forward_mean_ms',4),val(r,'signal_kbps',2)] for r in read('timing') if r['superframe_interval']=='1'])
tab('short',[[r['deadline_ms'][0],p(r),val(r,'total_utility_acc',1),val(r,'mean_utility_acc',4),val(r,'ontime_work_pct',3),val(r,'device_energy_mj',3),val(r,'harvest_energy_mj',3)] for r in sel(3)])
