"""Render the two validation charts from the reproduced comparison results."""
from pathlib import Path
import csv
import argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir', type=Path, default=Path('outputs/member3/comparison'))
folder = parser.parse_args().results_dir
with (folder/'primary.csv').open() as f:
    rows=list(csv.DictReader(f))
assert [r['method'] for r in rows]==['whole','patches','grid','mixture']
labels=['Whole image','Whole + patches','Grid training','Grid + native crops']
ink='#102b42'; muted='#446079'; blue='#1262b5'; rust='#bf491f'; pale='#d9e6ee'
def label(x,y,t,sz=17,c=ink,w='normal',align='left'):
    fig.text(x,y,t,fontsize=sz,color=c,weight=w,ha=align,va='center')
def line(x,y,x2,y2,c,l=1):
    fig.add_artist(Line2D([x,x2],[y,y2],lw=l,color=c,transform=fig.transFigure,solid_capstyle='round'))
def bar(x,y,width,height,c):
    fig.add_artist(Rectangle((x,y-height/2),width,height,color=c,lw=0,transform=fig.transFigure))
def dot(x,y,c,size,mark='o'):
    fig.add_artist(Line2D([x],[y],marker=mark,markersize=size,markeredgewidth=1.3,markeredgecolor='white',color=c,transform=fig.transFigure))
def header(title,subtitle):
    global fig
    fig=plt.figure(figsize=(16,9),facecolor='white')
    label(.045,.935,title,28,ink,'bold')
    label(.045,.865,subtitle,16,muted)
    line(.045,.815,.955,.815,pale,1.5)
def save(name):
    fig.savefig(folder/(name+'.png'),dpi=150)
    plt.close(fig)
ys=[.60,.48,.34,.22]
def names():
    for i,y in enumerate(ys):
        label(.045,y,'M3' if i<2 else 'M4',14,muted,'bold')
        label(.09,y,labels[i],16,ink,'bold')
    line(.045,.41,.955,.41,pale)
header('Patches caught 13 more edits and flagged 12 more originals',
       'Validation on 58 original–edit pairs   •   Each image received a binary verdict at a raw logit cutoff of zero.')
for x,c,t in [(.045,blue,'Edits correctly flagged'),(.30,rust,'Genuine images falsely flagged')]:
    bar(x,.757,.018,.022,c);label(x+.026,.757,t,15,c,'bold')
label(.91,.75,'Balanced',14,muted,'bold','center');label(.91,.717,'accuracy',14,muted,'bold','center')
names()
for i,(y,r) in enumerate(zip(ys,rows)):
    for j,(k,c) in enumerate([('edits_flagged',blue),('genuine_flagged',rust)]):
        val=int(r[k]); yy=y+.020-j*.04
        bar(.305,yy,.46,.029,'#f1f5f8');bar(.305,yy,val/58*.46,.029,c)
        label(.78,yy,str(val)+'/58',14,c,'bold')
    label(.91,y,format(float(r['balanced_accuracy']),'.2%'),18,ink,'bold','center')
line(.045,.133,.955,.133,pale)
label(.045,.094,'M3 compared two ways of scoring the same model. M4 varied the training crops and kept the scoring grid fixed.',14,muted)
label(.045,.05,'Median CPU time for M3 rose from 90.98 ms to 149.40 ms per image. All results are exploratory.',14,muted)
save('Detection_tradeoff')
header('Confidence review performed about as well as random review',
       'Each method sent 23 of 116 validation images to review. The chart counts errors in the 93 automatic decisions.')
dot(.052,.753,blue,13);label(.07,.753,'Confidence review',15,blue,'bold')
dot(.315,.753,rust,11,'D');label(.333,.753,'Random mean',15,rust,'bold')
line(.536,.753,.575,.753,'#a1b6c5',7);label(.59,.753,'Middle 95% of random draws',15,muted)
names()
def xpos(val): return .31+.44*(val-40)/13
for v in [40,42,44,46,48,50,52]:
    x=xpos(v);line(x,.19,x,.657,'#e1e9ef');label(x,.68,str(v),13,muted,align='center')
label(.819,.68,'Confidence',13,blue,'bold','center');label(.927,.68,'Random',13,rust,'bold','center')
for y,r in zip(ys,rows):
    a=int(r['errors']);b=float(r['random_errors']);n=int(r['answered'])
    line(xpos(float(r['random_low'])*n),y-.013,xpos(float(r['random_high'])*n),y-.013,'#a1b6c5',7)
    dot(xpos(b),y-.013,rust,11,'D');dot(xpos(a),y+.014,blue,13)
    label(.819,y,str(a),18,blue,'bold','center');label(.927,y,f'{b:.2f}',18,rust,'bold','center')
line(.045,.133,.955,.133,pale)
label(.045,.094,'Lower is better. All four confidence results fell inside the range from 1,000 random draws at the same workload.',14,muted)
label(.045,.05,'The ranges describe random selection on this validation set. Performance on unseen generators remains untested.',14,muted)
save('Confidence_vs_random')
