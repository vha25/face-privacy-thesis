from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / 'results/tables'
OUT = ROOT / 'results/figures/thesis'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':0.18,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','savefig.dpi':300})
colors = ['#1F77B4','#FF7F0E']
names = ['RP','BioHashing']

def read(name):
    with (TABLES/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(fig,name):
    fig.tight_layout()
    path = OUT/name
    fig.savefig(path,bbox_inches='tight')
    plt.close(fig)
    print('Saved:',path)

rows=read('ext3_template_only_wrongkey.csv')
summary=read('ext3_template_only_wrongkey_summary.csv')
assert len(rows)==20 and len(summary)==4
sets={}
for m in ['rp','bio']:
    for condition,trials in [('khóa đúng',158),('khóa ngẫu nhiên',3160)]:
        group=[r for r in rows if r['method']==m and r['condition']==condition]
        assert sorted(int(r['seed']) for r in group)==[42,43,44,45,46]
        assert all(int(r['trials'])==trials for r in group)
        s=next(r for r in summary if r['method']==m and r['condition']==condition)
        sets[m,condition]={}
        for metric in ['rank1','mean_rank','top5pct']:
            a=np.array([float(r[metric]) for r in group])
            assert np.isfinite(a).all()
            assert np.isclose(a.mean(),float(s[metric+'_mean']))
            assert np.isclose(a.std(ddof=1),float(s[metric+'_std']))
            sets[m,condition][metric]=a
print('Ext3: detail and summary MATCH')

fig,axs=plt.subplots(1,3,figsize=(10.8,3.5))
for ax,condition,metric,scale,ref,ylabel,title in [
    (axs[0],'khóa đúng','rank1',100,None,'Rank-1 (%)','(a) Đúng khóa'),
    (axs[1],'khóa ngẫu nhiên','rank1',100,100/158,'Rank-1 (%)','(b) Khóa ngẫu nhiên'),
    (axs[2],'khóa ngẫu nhiên','mean_rank',1,79.5,'Thứ hạng trung bình','(c) Khóa ngẫu nhiên')]:
    for j,m in enumerate(['rp','bio']):
        a=sets[m,condition][metric]*scale
        if condition=='khóa đúng':
            ax.bar(j,a.mean(),width=.48,color=colors[j],alpha=.9)
            ax.text(j,a.mean()+2,f'{a.mean():.0f}%',ha='center')
        else:
            ax.scatter(j+np.linspace(-.13,.13,len(a)),a,color=colors[j],alpha=.45,s=23,zorder=3)
            ax.errorbar(j,a.mean(),yerr=a.std(ddof=1),fmt='o',color=colors[j],capsize=5,zorder=4)
    if ref is not None:
        ax.axhline(ref,color='#222222',ls='--',lw=1.1,label=f'Ngẫu nhiên: {ref:.4f}' if metric=='rank1' else f'Ngẫu nhiên: {ref:.1f}')
        ax.legend(fontsize=8,loc='best')
    ax.set(xticks=[0,1],xticklabels=names,xlim=(-.55,1.55),ylabel=ylabel,title=title)
    ax.set_ylim((0,110) if condition=='khóa đúng' else (0,1.05) if metric=='rank1' else (76,83))
save(fig,'leakage_identification.png')

rows=read('lfw_reconstruction_158.csv')
assert len(rows)==158 and len({r['identity'] for r in rows})==158
values=[np.array([float(r[col]) for r in rows]) for col in ['rp_cosine','bio_cosine']]
for name,a,col in zip(names,values,['rp_rank','bio_rank']):
    assert np.isfinite(a).all() and np.all(np.abs(a)<=1.000001)
    print(f'{name}: n={len(a)}, cosine mean={a.mean():.6f}, SD={a.std(ddof=1):.6f}, min={a.min():.6f}, max={a.max():.6f}, Rank-1={sum(int(r[col])==1 for r in rows)}/{len(rows)}')
print('Baseline Rank-1:',sum(int(r['baseline_rank'])==1 for r in rows),'/',len(rows))
fig,axs=plt.subplots(1,2,figsize=(9,3.6),gridspec_kw={'width_ratios':[1.5,1]})
lo=min(a.min() for a in values); hi=max(a.max() for a in values)
pad=max(.02,(hi-lo)*.08)
bins=np.linspace(lo-pad,hi+pad,25)
for name,a,c in zip(['Random Projection','BioHashing'],values,colors):
    axs[0].hist(a,bins=bins,weights=np.full(len(a),100/len(a)),alpha=.58,color=c,label=name)
    axs[0].axvline(a.mean(),color=c,ls='--',lw=1.4)
axs[0].set(xlabel='Độ tương đồng Cosine',ylabel='Tỷ lệ danh tính (%)',xlim=(lo-pad,hi+pad),title='(a) Phân bố Cosine')
axs[0].legend(fontsize=8)
bp=axs[1].boxplot(values,patch_artist=True,showmeans=True,meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'black','markersize':4},medianprops={'color':'#222222'})
for box,c in zip(bp['boxes'],colors):
    box.set_facecolor(c); box.set_alpha(.55)
axs[1].set(xticks=[1,2],xticklabels=names,ylabel='Độ tương đồng Cosine',ylim=(lo-pad,hi+pad),title='(b) Biểu đồ hộp')
save(fig,'leakage_reconstruction.png')
