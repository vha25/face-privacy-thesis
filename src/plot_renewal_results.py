from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / 'results/tables'
OUT = ROOT / 'results/figures/thesis'
OUT.mkdir(parents=True, exist_ok=True)
C = {'baseline':'#7F7F7F','rp':'#1F77B4','bio':'#FF7F0E'}
N = {'baseline':'Baseline','rp':'Random Projection','bio':'BioHashing'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white'})

def read(name):
    with (TABLE/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def vals(rows, field, **filters):
    a = np.array([float(r[field]) for r in rows if all(r[k]==str(v) for k,v in filters.items())])
    assert len(a)==5 and np.isfinite(a).all(), (field, filters, a)
    return a

def stats(a):
    return a.mean(), a.std(ddof=1)

def check(detail, summary, groups, fields):
    for s in summary:
        f = {k:s[k] for k in groups}
        for k in fields:
            a=vals(detail,k,**f)
            assert np.allclose(stats(a), [float(s[k+'_mean']),float(s[k+'_std'])], rtol=1e-7,atol=1e-10), (f,k)

def points(ax,x,a,color):
    mu,sd=stats(a)
    ax.scatter(x+np.linspace(-.10,.10,len(a)),a,color=color,alpha=.45,s=20,zorder=3)
    ax.errorbar(x,mu,yerr=sd,fmt='o',color=color,capsize=4,zorder=4)

def save(fig,name):
    fig.tight_layout()
    p=OUT/name
    fig.savefig(p,dpi=300,bbox_inches='tight')
    plt.close(fig)
    print('Saved:',p)

u=read('lfw_unlinkability_stability_5seeds.csv')
e1=read('ext1_cross_version_attack.csv')
s1=read('ext1_cross_version_attack_summary.csv')
e2=read('ext2_multiversion_arm.csv')
s2=read('ext2_multiversion_arm_summary.csv')
assert len(u)==20 and len(e1)==60 and len(s1)==12 and len(e2)==50 and len(s2)==10
check(e1,s1,['variant','method','system'],['tau','TAR','FMR_emp','ASR','ASR_control'])
check(e2,s2,['method','m'],['cos_template','cos_probe','rank1','ASR'])
print('Ext1 and Ext2: detail and summary MATCH')

fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for i,(field,mult,ylabel,ref) in enumerate([('auc',1,'AUC liên kết',.5),('rank1',100/158,'Rank-1 (%)',100/158)]):
    ax=axs[i]
    for x,key in enumerate(['rp','bio','rp_rec','bio_rec']):
        a=vals(u,field,method=key)*mult
        points(ax,x,a,C[key.split('_')[0]])
        print('Unlinkability',key,field,stats(a))
    ax.axhline(ref,color='black',ls='--',lw=1,label=f'Ngẫu nhiên: {ref:.4g}')
    ax.set_xticks(range(4),['RP\nChỉ mẫu','BioHashing\nChỉ mẫu','RP\nMẫu và khóa','BioHashing\nMẫu và khóa'])
    ax.set_ylabel(ylabel); ax.set_ylim(0,1.05*mult if i==0 else 105)
    ax.legend(loc='center right',fontsize=8)
    ax.set_title('(a) AUC liên kết' if i==0 else '(b) Rank-1')
save(fig,'renewal_unlinkability.png')

fig,axs=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for ax,var,title in zip(axs,['same_images','new_images'],['(a) Cùng tập ảnh','(b) Tập ảnh mới']):
    for j,method in enumerate(['baseline','rp','bio']):
        means=[]; sds=[]
        for ver in ['v1','v2']:
            a=vals(e1,'ASR',variant=var,method=method,system=ver)*100
            mu,sd=stats(a);means.append(mu);sds.append(sd)
        ax.errorbar(np.arange(2)+(j-1)*.18,means,yerr=sds,fmt='o-',color=C[method],capsize=4,label=N[method])
    ax.set_xticks([0,1],['v1','v2']);ax.set_xlim(-.35,1.35);ax.set_ylim(0,108);ax.set_title(title);ax.set_xlabel('Phiên bản mẫu')
axs[0].set_ylabel('ASR (%)');axs[1].legend(loc='lower left',fontsize=8)
save(fig,'renewal_cross_version.png')

fig,axs=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for ax,field,title in zip(axs,['cos_template','cos_probe'],['(a) So với embedding tham chiếu','(b) So với embedding truy vấn']):
    for method in ['rp','bio']:
        a=np.array([stats(vals(e2,field,method=method,m=m)) for m in range(1,6)])
        ax.errorbar(range(1,6),a[:,0],yerr=a[:,1],fmt='o-',color=C[method],capsize=4,label=N[method])
    ax.set_title(title);ax.set_xticks(range(1,6));ax.set_ylim(0,1.05);ax.set_xlabel('Số phiên bản bị rò rỉ');ax.legend(loc='lower right',fontsize=8)
axs[0].set_ylabel('Độ tương đồng Cosine')
save(fig,'renewal_multiversion.png')
print('PLOTTING COMPLETED')
