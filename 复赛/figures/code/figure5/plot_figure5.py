"""ModelViz template adaptation for MathorCup figure 5.
A: 09_REL_001 棒棒糖气泡图.py, blob 1ee767f14b708e2fb892d267d217225332e12f64
B: 09_REL_002 环形效应图.py, blob ac47b9b8d60cc5dd482f7c3782becaafd0a64765
Source data: paper Table A-4 (printed pp.30–31), rounded to 0.001.
Original templates untouched; adapted plotting logic only, no demo data.
"""
from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg'
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
from matplotlib import font_manager
for font in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    if Path(font).exists(): font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK JP','Noto Sans CJK SC','Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','font.size':11,'axes.linewidth':.8})
D=pd.read_csv(ROOT/'figure5_data.csv')
keys=['ethanol','body_solids','ethyl_esters','higher_alcohols','sulfur','bitterness','acid']
variables=['乙醇','固形物','乙酯','高级醇','含硫物','苦度','酸度']
fields=['body','aftertaste']; regions=['酒体','余味']
assert len(D)==14 and not D.duplicated(['field','module']).any()
assert ((D.lo<=D.contribution)&(D.contribution<=D.hi)).all()
for f,t in zip(fields,[-.421,-.608]):
    assert abs(D[D.field==f].contribution.sum()-t)<=.0035

def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(ROOT/f'{name}.{ext}',dpi=360,bbox_inches='tight',pad_inches=.09,facecolor='white')
    plt.close(fig)

def forest():
    # Original 09_REL_001: colored background rectangles, zero line, horizontal
    # stems and scatter markers. Here two groups are faceted, stems replaced by
    # actual asymmetric uncertainty bars; fixed marker area avoids redundant encoding.
    colors=['#0571B0','#C45C3C']  # original scheme 1 blue, deeper warm counterpart for legibility
    bg=['#D6E6F0','#FEECE2']
    fig,axes=plt.subplots(1,2,figsize=(10.1,4.1),sharey=True,sharex=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.23,top=.87,wspace=.12)
    for j,(ax,field,title) in enumerate(zip(axes,fields,regions)):
        q=D[D.field.eq(field)].set_index('module').loc[keys]
        y_pos=np.arange(len(q)); x_values=q.contribution.to_numpy()
        # Banded background adapted from template patches.Rectangle.
        for i in range(len(q)):
            if i%2==0: ax.add_patch(mpatches.Rectangle((-.43,i-.5),.68,1,color=bg[j],alpha=.31,zorder=0,linewidth=0))
        ax.axvline(x=0,color='#45484b',linestyle='--',linewidth=1.15,zorder=2)
        ax.errorbar(x_values,y_pos,xerr=[x_values-q.lo,q.hi-x_values],fmt='none',ecolor=colors[j],elinewidth=1.65,capsize=3,capthick=1.2,zorder=3)
        # Hollow point: interval crosses zero; filled: does not cross zero.
        nonzero=(q.lo>0)|(q.hi<0)
        for i,v in enumerate(x_values):
            ax.scatter(v,i,s=40,facecolors=colors[j] if nonzero.iloc[i] else 'white',edgecolors=colors[j],linewidth=1.4,zorder=5)
        ax.set_yticks(y_pos,variables); ax.tick_params(axis='y',length=0,labelsize=11)
        ax.set_xlim(-.43,.25); ax.set_ylim(6.5,-.5)
        ax.set_xticks([-.4,-.3,-.2,-.1,0,.1,.2]); ax.tick_params(axis='x',labelsize=10,length=3)
        ax.grid(axis='x',color='#D8DDE0',linewidth=.5,zorder=1)
        for spine in ['top','right','left']: ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#8D969C')
        ax.set_title(f'({"ab"[j]})  {title}',loc='left',fontsize=14,fontweight='bold',pad=10)
    fig.supxlabel('模块分摊及 95% 重抽区间 / 分',y=.105,fontsize=11)
    handles=[Line2D([0],[0],marker='o',color='none',markeredgecolor='#424C54',markerfacecolor='white',markersize=6,label='区间跨零'),Line2D([0],[0],marker='o',color='none',markeredgecolor='#424C54',markerfacecolor='#424C54',markersize=6,label='区间不跨零')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.55,-.015),ncol=2,frameon=False,fontsize=10)
    save(fig,'figure5_A_forest')

def radial():
    # Original 09_REL_002: polar bar width/gap normalization, clockwise angles,
    # signed radial bars, horizontal effect marks, zero circle, region labels.
    # Two groups are endpoints, not direct/indirect effects. Add genuine intervals.
    num_vars_per_region=len(variables); num_regions=len(regions)
    num_categories=num_vars_per_region*num_regions
    bar_width_base=.04; small_gap_base=.02; large_gap_base=.25
    rotation_angle_degrees=20
    num_inner_gaps=num_categories-num_regions; num_region_gaps=num_regions
    total_base_width=(num_categories*bar_width_base+num_inner_gaps*small_gap_base+num_region_gaps*large_gap_base)
    scale_factor=2*np.pi/total_base_width
    bar_width=bar_width_base*scale_factor; small_gap_rad=small_gap_base*scale_factor; large_gap_rad=large_gap_base*scale_factor
    center_angles=[]; current_pos=np.deg2rad(rotation_angle_degrees)
    for i in range(num_regions):
        for j in range(num_vars_per_region):
            angle=current_pos+bar_width/2; center_angles.append(angle)
            current_pos+=bar_width+(large_gap_rad if j==num_vars_per_region-1 else small_gap_rad)
    fig,ax=plt.subplots(figsize=(7.4,7.4),subplot_kw=dict(projection='polar'))
    fig.subplots_adjust(left=.12,right=.88,bottom=.12,top=.92)
    colors=['#e66101','#fdb863'] # exact original template colors
    data=pd.concat([D[D.field==f].set_index('module').loc[keys] for f in fields])
    for i,(angle,(_,row)) in enumerate(zip(center_angles,data.iterrows())):
        value=row.contribution; color=colors[i//num_vars_per_region]
        # Keep signed bars referenced to 0, not absolute radius or area.
        ax.bar(angle,value,width=bar_width,color=color,edgecolor='white',linewidth=.5,zorder=3,alpha=.9)
        ax.errorbar(angle,value,yerr=[[value-row.lo],[row.hi-value]],fmt='none',ecolor='#37434A',elinewidth=1.15,capsize=3,capthick=1.0,zorder=5)
        line_angular_width=bar_width*.65
        ax.plot([angle-line_angular_width/2,angle+line_angular_width/2],[value,value],color='darkred',linewidth=2,zorder=6)
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.set_ylim(-.51,.26); ax.set_rlabel_position(2)
    ax.set_yticks([-.4,-.3,-.2,-.1,0,.1,.2]); ax.tick_params(axis='y',labelsize=10)
    ax.xaxis.grid(False); ax.spines['polar'].set_visible(False)
    ax.yaxis.grid(True,linestyle='--',color='#BDC4C6',linewidth=.65,zorder=1)
    theta_with_gap=np.linspace(.03,2*np.pi-.03,300)
    ax.plot(theta_with_gap,np.zeros_like(theta_with_gap),color='#272D30',linewidth=1.35,linestyle='--',zorder=2)
    for label in ax.get_yticklabels():
        label.set_verticalalignment('center'); label.set_bbox(dict(facecolor='white',edgecolor='none',pad=.2)); label.set_zorder(10)
    ax.set_xticks(center_angles); ax.set_xticklabels([])
    for i,angle_rad in enumerate(center_angles):
        ax.text(angle_rad,.279,variables[i%num_vars_per_region],ha='center',va='center',fontsize=11,fontweight='medium',clip_on=False,zorder=11)
    # Original regional grouping, placed in the large angular gaps / inner space.
    offset=(num_vars_per_region*bar_width+(num_vars_per_region-1)*small_gap_rad)/2
    for i in range(num_regions):
        angle=np.deg2rad(rotation_angle_degrees)+i*(num_vars_per_region*bar_width+(num_vars_per_region-1)*small_gap_rad+large_gap_rad)+offset
        ax.text(angle,-.34,regions[i],ha='center',va='center',fontsize=14,fontweight='bold',bbox=dict(facecolor='white',alpha=.93,edgecolor='none',pad=2),zorder=8)
    handles=[mpatches.Patch(color=colors[0],label='酒体'),mpatches.Patch(color=colors[1],label='余味'),Line2D([0],[0],color='#37434A',lw=1.2,marker='|',markersize=9,label='95% 重抽区间'),Line2D([0],[0],color='darkred',lw=2,label='分摊点估计')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=4,frameon=False,fontsize=10,columnspacing=1.3)
    ax.set_title('模块分摊 / 分',loc='left',fontsize=11,pad=15)
    save(fig,'figure5_B_radial')

if __name__=='__main__':
    forest(); radial()
