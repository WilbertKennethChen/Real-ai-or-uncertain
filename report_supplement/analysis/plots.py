"""Generate publication figures from included aggregates with matplotlib."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parents[1]
e=json.loads((root/'v2/reports/evaluation.json').read_text())
def table(name):
    with (root/'evidence'/(name+'.csv')).open(encoding='utf8') as f: return list(csv.DictReader(f))
ink='#16344D'
teal='#08796F'
red='#B64825'
blue='#3267A0'
gray='#BBC9D5'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':gray,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
def save(name):
    for fmt in ['png','pdf']:plt.savefig(root/'figures'/(name+'.'+fmt),dpi=240,bbox_inches='tight',pad_inches=.16)
    plt.close()
def plot(title,labels,values,colors,legend,xlabel):
    fig,ax=plt.subplots(figsize=(8.1,1.8+len(labels)*.57))
    ax.set_xlim(0,100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e7edf2')
    ax.tick_params(axis='y',length=0,pad=7)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_title(title,loc='left',pad=16,weight='bold',fontsize=13)
    for i,series in enumerate(values):
        offset=0
        for j,num in enumerate(series):
            value=100*num/sum(series) if legend else num
            ax.barh(i,value,left=offset,height=.63,color=colors[j] if legend else colors[i],label=legend[j] if legend and not i else None)
            if legend:
                if value>=7:ax.text(offset+value/2,i,str(num),va='center',ha='center',color=ink if j==1 else 'white',weight='bold')
            else:ax.text(value-1.4 if value>=30 else value+1.4,i,f'{value:.2f}%',va='center',ha='right' if value>=30 else 'left',weight='bold',color='white' if value>=30 else ink)
            offset+=value
    ax.set_xlabel(xlabel,labelpad=7)
    if legend:ax.legend(frameon=False,ncol=len(legend),loc='upper center',bbox_to_anchor=(.5,-.18))
plot('Screening outcomes depend on the image source',
     ['Internal genuine   (571)','Internal AI   (470)','External genuine   (200)','External AI   (200)'],
     [[e[c]['research']['counts_by_true_label'][k][a] for a in ('pass','review','flag')] for c in ('internal','fresh') for k in ('genuine','ai')],
     [teal,gray,red],['Pass','Review','Flag'],'Share within each class   ·   Labels show counts where space allows')
save('01_actions')
plot('Recompression reduced validation performance',['Original','Half size','WebP 85','JPEG 75'],
     [[100*e['validation_balanced_accuracy_by_condition'][k]] for k in ['original','half_size','webp85','jpeg75']],
     [teal,blue,blue,red],None,'Balanced accuracy   ·   Same 1,042 validation images per condition')
save('02_robustness')
p=table('by_pairs')
q=[next(t for t in p if t['stratum']==tag) for tag in ['edited_photo','edited_document','Midjourney v5','DALL-E 3']]
plot('Which member of each pair received the higher AI score?',
     ['Edited photos   (207)','Edited documents   (72)','Midjourney v5   (114)','DALL-E 3   (86)'],
     [[int(x['ai_higher']),int(x['genuine_higher'])] for x in q],
     [blue,gray],['AI scored higher','Genuine scored higher'],'Internal original/edit pairs and external prompt pairs   ·   No ties')
save('03_pairs')
fig,axes=plt.subplots(1,2,figsize=(8.5,3.6),sharey=True)
for ax,c,title in zip(axes,('internal','fresh'),('Internal test','Fresh external')):
    vals=[r for r in table('by_band') if r['cohort']==c]
    for y,label,col in [('0','Genuine',blue),('1','AI',red)]:
        rows={int(r['stratum']):int(r['n']) for r in vals if r['label']==y}
        total=sum(rows.values())
        ax.bar([i*10+(2.9 if y=='0' else 7.1) for i in range(10)],[100*rows.get(i,0)/total for i in range(10)],4,label=label,color=col)
    ax.set(xlim=(0,100),ylim=(0,105),xlabel='AI score (%)')
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis='y',color='#e7edf2')
    ax.set_axisbelow(True)
    ax.set_title(title,weight='bold',loc='left')
axes[0].set_ylabel('Share of class')
axes[0].legend(frameon=False,loc='upper center')
fig.tight_layout()
save('04_score_shift')
fig,axs=plt.subplots(1,2,figsize=(8,3.4))
for ax,r,label in zip(axs,[t for t in table('review_comparison') if t['policy']=='research'],['Internal','External']):
    n=int(r['forced_errors'])
    x=[100*float(r[k])/n for k in ('random_exact','errors_in_review')]
    ax.bar(['Random','Screen v2'],x,color=[gray,teal],width=.6)
    ax.set_title(label+'   ·   '+r['reviewed']+' referrals',weight='bold')
    ax.set_ylim(0,108)
    for i,y in enumerate(x):ax.text(i,y+2,f'{y:.1f}%',ha='center',weight='bold')
    ax.yaxis.set_major_formatter(PercentFormatter(100))
axs[0].set_ylabel('Share of forced errors referred')
fig.tight_layout()
save('05_matched_review')
data=table('validation_robustness')
fig,ax=plt.subplots(figsize=(8.4,3.8))
for j,(cat,label,color) in enumerate([('generated_document','Generated document',blue),('edited_document','Edited document',red)]):
    rows={r['condition']:r for r in data if r['subtype']==cat}
    for i,k in enumerate(['original','half_size','webp85','jpeg75']):
        score=100*float(rows[k]['binary_recall'])
        x=i+(j-.5)*.36
        ax.bar(x,score,width=.34,color=color,label=label if i==0 else None)
        ax.text(x,score+1.6,f'{round(73*score/100)}/73',ha='center',fontsize=9)
ax.set_xticks(range(4),['Original','Half size','WebP 85','JPEG 75'])
ax.set_ylabel('Binary AI recall')
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_ylim(0,113)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#e7edf2')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=2,frameon=False)
ax.set_title('Edits were much harder to detect after image processing',loc='left',weight='bold',pad=12)
save('06_document_shift')
