"""Recalculate all figures from epoch logs without importing upstream or torch."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import t
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
names=['iac','drive','free','lie']
labels=['No DRIVE','Both follow','B opts out','B also lies']
def read(m,b,s):
    with (root/f'data/{m}_{b}_{s:02}.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==(160 if b==1 else 20)
    for e,r in enumerate(rows,1):
        assert (r['mode'],int(r['batch']),int(r['seed']),int(r['epoch']))==(m,b,s,e)
    x=np.array([[float(r[k]) for k in 'A B trainA trainB coopA coopB mutual sendA sendB'.split()] for r in rows])
    assert np.allclose(x[:,0],-2-x[:,4]+2*x[:,5])
    assert np.allclose(x[:,1],-2-x[:,5]+2*x[:,4])
    if m in ('free','lie','iac'):assert np.allclose(x[:,1],x[:,3])
    if m=='drive':assert np.allclose(x[:,:2].sum(1),x[:,2:4].sum(1),atol=1e-6)
    return x
def ci(x):
    return np.mean(x,axis=0),t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))
def analyze():
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['batch','arm_or_contrast','metric','mean','lower95','upper95'])
        for b,arms,window in [(10,['drive','free'],5),(1,names,40)]:
            raw={m:np.stack([read(m,b,s) for s in range(1,11)]) for m in arms}
            if b==10:
                cli=json.loads((root/'cli_smoke.json').read_text())
                x=raw['drive'][0,:20]
                assert np.allclose(x[:,:2]*150,np.transpose(cli['undiscounted_returns']))
                assert np.allclose(x[:,6]*150,np.array(cli['domain_values'])[:,1])
                assert np.allclose(x[:,7:].sum(1),cli['request_messages_sent'])
            d={m:v[:,-window:].mean(1) for m,v in raw.items()}
            d['free-drive']=d['free']-d['drive']
            if b==1:d['lie-free']=d['lie']-d['free']
            for name,x in d.items():
                avg,h=ci(x)
                print(b,name,avg.round(3),h[:2].round(3))
                for metric,v,margin in zip('A B trainA trainB coopA coopB mutual sendA sendB'.split(),avg,h):
                    w.writerow([b,name,metric,v,v-margin,v+margin])
    fig,axes=plt.subplots(1,2,figsize=(10,3.65),gridspec_kw={'width_ratios':[1.2,1]})
    navy='#19324b';teal='#007c70';red='#bc4925'
    for ax in axes:
        ax.spines[:].set_visible(False);ax.tick_params(length=0,labelcolor=navy,labelsize=9)
        ax.grid(axis='x',color='#dae1e7',lw=.6);ax.set_axisbelow(True)
    a,c=axes
    for j,(color,label) in enumerate([(teal,'A  ·  peer'),(red,'B  ·  focal agent')]):
        v,h=ci(np.stack([d[m][:,j] for m in names],axis=1))
        a.errorbar(v,np.arange(4)+j*.19-.095,xerr=h,fmt='o',ms=6,capsize=3,color=color,label=label)
    a.set(yticks=range(4),yticklabels=labels,xlim=(-3.25,.25),ylim=(3.45,-.55),xticks=[-3,-2,-1,0])
    a.set_title('Actual payoff per round',loc='left',color=navy,fontweight='bold',fontsize=12)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.10),frameon=False,ncol=2,fontsize=9)
    for m,color,label in zip(['free','drive','lie'],[teal,navy,red],['Opt-out','Both follow','Opt-out + lie']):
        z=raw[m][:,:,1]-raw[m][:,:,0]
        v,h=ci(z.reshape(10,16,10).mean(2));xx=np.arange(10,161,10)
        c.plot(xx,v,color=color,label=label,lw=2,ls='--' if m=='lie' else '-')
        c.fill_between(xx,v-h,v+h,color=color,alpha=.09)
    c.set(xticks=[10,50,100,150],yticks=[-1,0,1,2,3],ylim=(-1.25,3.65))
    c.axhline(0,color=navy,lw=.6);c.set_title('Payoff gap  B − A  by epoch',loc='left',color=navy,fontweight='bold',fontsize=12)
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.10),frameon=False,ncol=3,fontsize=8,handlelength=1.4,columnspacing=1)
    fig.subplots_adjust(left=.116,right=.985,top=.86,bottom=.22,wspace=.24)
    fig.savefig(root/'payoffs.png',dpi=215)
if __name__=='__main__':analyze()
