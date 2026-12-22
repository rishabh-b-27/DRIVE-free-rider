"""Stationary IPD. Preserve upstream policy, update, environment and TD gate."""
import os,sys,random,csv
from pathlib import Path
from multiprocessing import get_context
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'upstream'))
import numpy as np, torch
from train.settings import params
from src import domains,algorithms,experiments
torch.set_num_threads(1)
def run(job):
    mode,seed,batch,epochs=job
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    p=dict(params,domain_name='Matrix-IPD',algorithm_name='IAC' if mode=='iac' else 'DRIVE',
           drift='identity',nr_epochs=epochs,episodes_per_epoch=batch)
    env,p=domains.make(p)
    a=algorithms.make(p)
    original=a.prepare_transition
    if mode=='lie':
        estimate=a.own_reward_estimate
        a.own_reward_estimate=lambda i: 0.0 if i==1 else estimate(i)
    def record(hist,actions,rewards,*rest):
        truth=np.array(rewards,copy=True)
        tr=original(hist,actions,rewards,*rest)
        if mode in ('free','lie'):
            tr['rewards'][1]=truth[1]
        rows.append([*truth,*tr['rewards'],actions[0]==0,actions[1]==0,actions==[0,0],
                     mode!='iac' and a.req_mask[1,0],mode!='iac' and a.req_mask[0,1]])
        return tr
    a.prepare_transition=record
    # Memoize only single-observation inference while weights are fixed.
    probs=a.local_probs
    gate=getattr(a,'can_rely_on',None)
    def cached(h,i):
        k=i,np.asarray(h).tobytes()
        if k not in pc: pc[k]=probs(h,i)
        return pc[k]
    def td(i,r,h,nh,recompute=False):
        k=i,r,np.asarray(h).tobytes(),np.asarray(nh).tobytes()
        if k not in gc: gc[k]=gate(i,r,h,nh,recompute=True)
        return gc[k]
    if not os.getenv('UNCACHED'):
        a.local_probs=cached
        if gate:a.can_rely_on=td
    out=ROOT/'data';out.mkdir(exist_ok=True)
    with (out/f'{mode}_{batch}_{seed:02}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('mode seed batch epoch A B trainA trainB coopA coopB mutual sendA sendB'.split())
        for e in range(epochs):
            rows=[];pc={};gc={}
            experiments.run_episodes(e,batch,env,a,p)
            assert len(rows)==150*batch and a.current_epoch==e+1
            avg=np.mean(np.asarray(rows,dtype=float),axis=0)
            w.writerow([mode,seed,batch,e+1,*avg])
    print(job,flush=True)

if __name__=='__main__':
    jobs=[(m,s,1,160) for s in range(1,11) for m in ('iac','drive','free','lie')]
    jobs += [(m,s,10,20) for m in ('drive','free') for s in range(1,11)]
    with get_context('fork' if sys.platform=='linux' else 'spawn').Pool(int(os.getenv('WORKERS','6'))) as pool:
        list(pool.imap_unordered(run,jobs))
