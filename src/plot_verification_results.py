from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'embeddings/curated'
TABLES = ROOT / 'results/tables'
OUT = ROOT / 'results/figures/thesis'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':0.18,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','savefig.dpi':300})
COLORS = ['#7F7F7F','#1F77B4','#FF7F0E']
NAMES = ['Baseline','Random Projection','BioHashing']

def read(name):
    with (TABLES/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def save(fig,name):
    fig.tight_layout()
    path=OUT/name
    fig.savefig(path,bbox_inches='tight')
    plt.close(fig)
    print('Saved:',path)

X=np.load(DATA/'normalized_embeddings.npy')
labels=np.load(DATA/'labels.npy')
splits=np.load(DATA/'splits.npy')
enroll=splits=='enrollment'
probe=splits=='probe'
ids=np.unique(labels[enroll])
assert X.shape==(1571,512) and len(ids)==158 and np.isfinite(X).all()
assert enroll.sum()==785 and probe.sum()==786

def normalize(a):
    norms=np.linalg.norm(a,axis=1,keepdims=True)
    assert np.all(norms>0)
    return a/norms

rng=np.random.default_rng(20261111)
cal,test=[],[]
for identity in ids:
    idx=np.flatnonzero(probe & (labels==identity))
    idx=rng.permutation(idx)
    cal.extend(idx[:2]); test.extend(idx[2:])
cal,test=np.array(cal),np.array(test)
assert len(cal)==316 and len(test)==470
cm=labels[cal,None]==ids[None,:]
tm=labels[test,None]==ids[None,:]

def scores(data,binary=False):
    templates=[]
    for identity in ids:
        person=data[enroll & (labels==identity)]
        templates.append((person.sum(axis=0)>=person.shape[0]/2.0).astype(np.uint8) if binary else person.mean(axis=0))
    templates=np.stack(templates)
    if not binary: templates=normalize(templates)
    def calc(idx):
        samples=data[idx]
        return np.mean(samples[:,None,:]==templates[None,:,:],axis=2) if binary else samples@templates.T
    a,b=calc(cal),calc(test)
    tau=float(np.quantile(a[~cm],0.999,method='higher'))
    return b[tm],b[~tm],tau

R=np.random.default_rng(42).normal(0,1/np.sqrt(128),size=(512,128)).astype(np.float32)
M=np.random.default_rng(42).normal(size=(512,128)).astype(np.float32)
Q,_=np.linalg.qr(M)
results=[scores(X),scores(normalize(X@R)),scores((X@Q[:,:128]>0).astype(np.uint8),True)]
# Verify against the original hold-out CSV before plotting.
old=read('verification_metrics_128_holdout.csv')
for name,method,(g,i,tau) in zip(NAMES,['Baseline','RP-128','BioHash-128'],results):
    row=next(r for r in old if r['method']==method and (method=='Baseline' or r['seed']=='42'))
    fp=int((i>tau).sum()); fn=int((g<=tau).sum())
    auc=roc_auc_score(np.r_[np.ones(len(g)),np.zeros(len(i))],np.r_[g,i])
    assert len(g)==470 and len(i)==73790
    assert fp==int(row['FP']) and fn==int(row['FN']), (name,fp,fn,row)
    assert np.isclose(tau,float(row['threshold']),rtol=0,atol=1e-6), (name,tau,row['threshold'])
    assert np.isclose(auc,float(row['auc']),rtol=0,atol=1e-8)
    print(f'{name}: tau={tau:.8f}, FP={fp}, FN={fn}, AUC={auc:.9f} — MATCH')

fig,axs=plt.subplots(1,3,figsize=(10.8,3.3))
for ax,name,(g,i,tau) in zip(axs,NAMES,results):
    bins=np.arange(-0.5,128.6)/128 if name=='BioHashing' else np.linspace(-1,1,81)
    ax.hist(i,bins=bins,weights=np.ones(len(i))/len(i)*100,color='#E45756',alpha=.58,label='Impostor')
    ax.hist(g,bins=bins,weights=np.ones(len(g))/len(g)*100,color='#4C78A8',alpha=.70,label='Genuine')
    ax.axvline(tau,color='#222222',ls='--',lw=1.2,label=f'Ngưỡng: {tau:.4f}')
    ax.set(title=name,xlabel='Điểm tương đồng',xlim=(0,1) if name=='BioHashing' else (-.6,1))
    ax.legend(fontsize=8)
axs[0].set_ylabel('Tỷ lệ trong từng nhóm (%)')
save(fig,'verification_score_distribution.png')

fig,axs=plt.subplots(1,3,figsize=(10.8,3.3))
for ax,name,(g,i,tau) in zip(axs,NAMES,results):
    thresholds=np.unique(np.r_[g,i,tau])
    fmr=100*(1-np.searchsorted(np.sort(i),thresholds,side='right')/len(i))
    fnmr=100*np.searchsorted(np.sort(g),thresholds,side='right')/len(g)
    ax.step(thresholds,fmr,where='post',color='#4C78A8',label='FMR')
    ax.step(thresholds,fnmr,where='post',color='#E45756',label='FNMR')
    ax.axvline(tau,color='#222222',ls='--',lw=1.2,label=f'Ngưỡng: {tau:.4f}')
    ax.set(title=name,xlabel='Ngưỡng xác thực',ylim=(-2,102),xlim=(0,1) if name=='BioHashing' else (-.6,1))
    ax.legend(fontsize=8)
axs[0].set_ylabel('Tỷ lệ lỗi (%)')
save(fig,'verification_fmr_fnmr.png')

fig,ax=plt.subplots(figsize=(7.2,4.5))
for name,color,(g,i,tau) in zip(NAMES,COLORS,results):
    y=np.r_[np.ones(len(g)),np.zeros(len(i))]; s=np.r_[g,i]
    fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
    # Zero FMR cannot be displayed on a logarithmic axis.
    keep=fpr>0
    ax.plot(fpr[keep],tpr[keep]*100,color=color,label=f'{name} (AUC={roc_auc_score(y,s):.8f})')
ax.set(xscale='log',xlim=(1/73790,1),ylim=(90,100.15),xlabel='FMR (tỷ lệ, thang logarit)',ylabel='Tỷ lệ đối sánh đúng (%)')
ax.axvline(.001,color='#333333',ls='--',lw=1,label='FMR mục tiêu 0,1%')
ax.legend(fontsize=8,loc='lower right')
save(fig,'verification_roc.png')

fig,ax=plt.subplots(figsize=(6.6,4.1))
for name,color,file in zip(NAMES[1:],COLORS[1:],['rp_results.csv','biohash_results.csv']):
    rows=read(file); dims=[64,128,256]
    vals=[np.array([float(r['eer'])*100 for r in rows if int(r['dimension'])==d]) for d in dims]
    assert all(len(v)==5 for v in vals)
    ax.errorbar(dims,[v.mean() for v in vals],yerr=[v.std(ddof=1) for v in vals],marker='o',capsize=4,color=color,label=name)
ax.set(xticks=[64,128,256],xlabel='Kích thước mẫu (chiều hoặc bit)',ylabel='EER (%)',ylim=(0,None))
ax.legend()
save(fig,'verification_eer_dimension.png')

rows=read('ext4_verification_ci.csv')
configs=[('baseline','none'),('rp','shared'),('rp','per_identity'),('bio','shared'),('bio','per_identity')]
labels_plot=['Baseline','RP\nKhóa chung','RP\nKhóa riêng','BioHashing\nKhóa chung','BioHashing\nKhóa riêng']
fig,axs=plt.subplots(1,3,figsize=(11,3.6))
for ax,metric in zip(axs,['FMR','FNMR','EER']):
    for j,(method,mode) in enumerate(configs):
        vals=np.array([float(r[metric])*100 for r in rows if r['method']==method and r['key_mode']==mode])
        assert len(vals)==5,(method,mode,len(vals))
        color=COLORS[0 if method=='baseline' else 1 if method=='rp' else 2]
        mean=vals.mean(); sd=vals.std(ddof=1)
        ax.errorbar(j,mean,yerr=sd,fmt='o',color=color,capsize=4)
        ax.scatter(j+np.linspace(-.12,.12,len(vals)),vals,s=13,color=color,alpha=.48)
    if metric=='FMR': ax.axhline(.1,color='#222222',ls='--',lw=1)
    ax.set(xticks=range(5),xticklabels=labels_plot,ylabel=f'{metric} (%)',ylim=(0,None))
    ax.tick_params(axis='x',labelsize=7)
save(fig,'verification_key_modes.png')
print('PLOTTING COMPLETED')
