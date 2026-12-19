"""Camera-ready figure sources for Stage 3. Only sealed E5 and performance tables as inputs."""
from stage3.tables import *
os.environ.setdefault("MPLCONFIGDIR",str(Path(os.environ.get("TEMP","."))/"crpd-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Arc
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator,PercentFormatter

INK="#172D45"
TEAL="#007973"
BLUE="#3764AB"
RED="#B73E29"
GOLD="#BB7712"
DIM="#52677D"
GRAY="#B2BFCC"
FILL="#EDF3F7"
MINT="#DBF1ED"
LILAC="#EFEAF6"
VIOLET="#7C529F"
COLS=[TEAL,BLUE,RED,VIOLET,GOLD,INK]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.2,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":GRAY,"text.color":INK,
    "axes.labelcolor":INK,"axes.titlecolor":INK,"axes.titleweight":"bold","axes.titlesize":10.5,
    "axes.titlepad":9,"xtick.color":DIM,"ytick.color":INK,"ytick.major.size":0,"xtick.major.size":3,
    "axes.axisbelow":True,"grid.color":"#DAE3EB","grid.linewidth":.55,"legend.fontsize":8.4,
    "legend.frameon":False,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
    "lines.linewidth":1.65,"axes.labelsize":9.0,"mathtext.fontset":"dejavusans"})

def export(fig,name):
    FIGS.mkdir(exist_ok=True)
    for ext in ("pdf","svg","png"):
        fig.savefig(FIGS/(name+"."+ext),dpi=600,bbox_inches="tight",pad_inches=.08,facecolor="white")
    plt.close(fig)

def head(ax,title,axis="y"):
    ax.set_title(title,loc="left")
    ax.grid(axis=axis)
    ax.tick_params(labelsize=8.7)

def handles(pairs):
    return [Line2D([],[],color=c,marker=m,ms=5,lw=1.5,label=t) for t,c,m in pairs]

def err(ax,x,g,col,color,marker,label,ls="-"):
    y=g[col].to_numpy()
    lo=g[col+"_lo"].to_numpy()
    hi=g[col+"_hi"].to_numpy()
    ax.errorbar(x,y,yerr=np.maximum(0,np.array([y-lo,hi-y])),color=color,ms=4.6,
        marker=marker,ls=ls,elinewidth=1,capsize=2,label=label)

def node(ax,x,y,w,h,title,sub,bg,fg=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.085",
                ec="none",fc=bg))
    ax.text(x+w/2,y+.665*h,title,weight="bold",ha="center",va="center",size=9.3,color=fg)
    ax.text(x+w/2,y+.285*h,sub,ha="center",va="center",size=8.35,color=fg)

def arrow(ax,a,b,col=DIM,ls="-",curve=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,shrinkA=0,shrinkB=0,
                connectionstyle=f"arc3,rad={curve}",ls=ls,lw=1.25,color=col))

def architecture():
    fig,ax=plt.subplots(figsize=(8,5.5))
    ax.set_xlim(0,12)
    ax.set_ylim(0,8.25)
    ax.axis("off")
    ax.text(.07,7.94,"a   Energy and computation within a cell",weight="bold",size=11)
    def device(x,y,col):
        ax.add_patch(FancyBboxPatch((x-.21,y-.36),.42,.72,boxstyle="round,pad=.02,rounding_size=.075",
                                  fc="white",ec=col,lw=1.45))
        ax.add_patch(Rectangle((x-.145,y-.205),.29,.47,fc=col,alpha=.22,ec="none"))
        ax.add_patch(Circle((x,y-.285),.031,color=col))
    device(.65,6.5,TEAL)
    device(7.43,6.5,BLUE)
    ax.plot([3.64,4,4.36,3.64,4.23,3.78,4.36],[6,7.09,6,6,6.4,6.4,6],lw=1.4,c=INK)
    ax.add_patch(Circle((4,7.1),.065,color=INK))
    for rad in (.46,.84):
        for offset in (0,180):
            ax.add_patch(Arc((4,7.1),rad,rad,theta1=-42+offset,theta2=42+offset,lw=1.25,ec=INK))
    arrow(ax,(3.44,6.48),(1.01,6.48),TEAL)
    arrow(ax,(7.07,6.48),(4.58,6.48),BLUE)
    for x,txt,col in [(2.24,"915 MHz WPT",TEAL),(5.83,"5.8 GHz uplink",BLUE)]:
        ax.text(x,6.71,txt,ha="center",color=col,weight="bold")
    for x,txt in [(.67,"Waiting UE"),(4,"BS + edge CPU"),(7.43,"Scheduled UE")]:
        ax.text(x,5.68,txt,ha="center",size=8.6)
    node(ax,8.58,5.87,3.31,1.4,"Interference timing","Full overlap (stress)\nEvent-resolved check",FILL)
    arrow(ax,(8.56,6.56),(7.83,6.56),DIM,"--")
    ax.axhline(5.31,color=GRAY,lw=.8)
    ax.text(.07,4.91,"b   Dispatch and feedback in a 10 ms frame",size=11,weight="bold")
    node(ax,.07,3.26,2.58,1.16,"Observations","Battery, CSI, queue",FILL)
    node(ax,3.16,3.26,3.01,1.16,"Two calibrators","Five equal weights",MINT,TEAL)
    node(ax,6.7,3.26,2.38,1.16,"Admission","Startup + margin",FILL)
    node(ax,9.61,3.26,2.27,1.16,"Precharge","Waiting target",FILL)
    for a,b in [(2.68,3.11),(6.2,6.65),(9.11,9.56)]:
        arrow(ax,(a,3.84),(b,3.84))
    node(ax,7.07,1.73,4.82,.99,"C-RPD-Opt","Analytic allocation + power tuning",LILAC,VIOLET)
    node(ax,7.07,.39,4.82,.99,"C-RPD-MLP","Fast prior + residual + projection",MINT,TEAL)
    ax.plot([10.74,10.74,6.62,6.62],[3.25,3.01,3.01,.89],c=DIM,lw=1.15)
    for y in (2.22,.89):
        arrow(ax,(6.62,y),(7.0,y))
    ax.text(6.49,1.55,"select one",ha="right",va="center",size=8.3,color=DIM)
    node(ax,.07,.39,4.9,1.16,"Execution and residuals","Battery and actual uplink labels",INK,"white")
    ax.plot([9.48,9.48,5.37,5.37],[.37,.12,.12,.99],lw=1.1,c=DIM)
    ax.plot([11.9,11.98,11.98,9.48],[2.22,2.22,.12,.12],lw=1.1,c=DIM)
    arrow(ax,(5.37,.99),(5.04,.99))
    ax.plot([2.51,2.51,4.63],[1.56,2.49,2.49],lw=1.25,c=TEAL)
    ax.text(2.18,2.06,"Next update",ha="right",size=8.5,color=TEAL)
    arrow(ax,(4.63,2.49),(4.63,3.2),TEAL)
    export(fig,"fig1_architecture")

def forest(ax,g,k,title,labels=True,threshold=None,col=TEAL):
    head(ax,title,"x")
    y=np.arange(len(g))
    for i,(_,row) in enumerate(g.iterrows()):
        c=col if row.policy in (MLP,OPT) else DIM
        ax.plot([row[k+"_lo"],row[k+"_hi"]],[i,i],c=c,lw=1.45)
        ax.scatter(row[k],i,marker="o",s=24,color=c,zorder=4)
    ax.set_yticks(y,[SHORT.get(p,p) for p in g.policy] if labels else [""]*len(g))
    ax.set_ylim(len(g)-.45,-.55)
    if threshold:
        ax.axvline(threshold,ls="--",color=RED,lw=1.1)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlim(left=0)

def fig2(data):
    fig,axs=plt.subplots(2,3,figsize=(8.5,5.8),gridspec_kw=dict(height_ratios=[6,9]))
    fig.subplots_adjust(hspace=.46,wspace=.19,left=.18,right=.99,bottom=.07,top=.93)
    for i,(g,order) in enumerate([
        (data["E1"].query("channel=='3gpp_inf_sl'"),[OPT,BINARY,BO,STAT,FIFO,NR]),
        (data["E2"].query("drift_mode=='step'"),[OPT,FIX,RAND,*DRO,"EKF-RPD",STAT,NR])]):
        g=g.set_index("policy").loc[order].copy().reset_index()
        for j,(k,label,th) in enumerate(zip(["work_pct",*RISK],["Work (%)","Battery BV (%)","Deadline DV (%)"],[None,2,1])):
            title=(("a   E1 · SL   " if i==0 else "b   E2 · Step   ") if j==0 else "")+label
            ax=axs[i,j]
            forest(ax,g,k,title,j==0,th)
            if j and g[k].max()>10:
                ax.set_xscale("symlog",linthresh=2)
                xmax=max(g[k+"_hi"])*1.05
                ticks=[t for t in (0,1,2,5,10,30,60,100) if t<=xmax]
                ax.set_xticks(ticks,[str(t) for t in ticks],fontsize=7.8)
                ax.set_xlim(0,xmax)
                ax.set_xlabel("Linear to 2%, then log",size=8)
    fig.text(.18,-.018,"Points show seed means with 95% intervals. Dashed lines mark the 2% BV and 1% DV limits.",size=8.5,color=DIM)
    export(fig,"fig2_e1_e2_fair")

def fig3(data):
    f=data["events_aligned"].query("clock=='sync' and -20<=offset<=60")
    raw=read(OUT/"events.csv").query("clock=='sync' and -20<=offset<=60")
    fig,axs=plt.subplots(5,1,sharex=True,figsize=(8.2,7.2),gridspec_kw={"height_ratios":[1,1,1,1,.75]})
    fig.subplots_adjust(hspace=.62,top=.915,left=.115,right=.985,bottom=.085)
    for i,(k,label) in enumerate([("bv","a   Battery violations  ·  pooled count"),
                              ("attempts","b   Dispatch attempts  ·  pooled count"),
                              ("bits","c   Delivered workload  ·  kbit per seed"),
                              ("margin_uj","d   Battery margin before dispatch  ·  µJ")]):
        ax=axs[i]
        head(ax,label)
        for p,c,ls in [(FIX,BLUE,"--"),(OPT,TEAL,"-")]:
            g=f[f.policy==p]
            y=g[k].to_numpy()/(1000 if k=="bits" else 1)
            if i==0:
                y=np.where(g.attempts>0,y,np.nan)
            ax.plot(g.offset,y,c=c,ls=ls,lw=1.4,marker="." if i<2 else None,ms=3.5,label=SHORT[p])
            if k in ("bits","margin_uj"):
                scale=1000 if k=="bits" else 1
                ax.fill_between(g.offset,g[k+"_lo"]/scale,g[k+"_hi"]/scale,color=c,alpha=.12,lw=0)
        ax.axvline(0,ls=":",c=RED,lw=1.5)
        ax.yaxis.set_major_locator(MaxNLocator(4,integer=i<2))
        ax.set_ylim(bottom=-.03*ax.get_ylim()[1])
    axs[0].legend(ncol=2,loc="lower right",bbox_to_anchor=(1.,1.025),borderaxespad=0)
    ax=axs[4]
    ax.set_title("e   Attempt coverage  ·  one row per seed",loc="left")
    status=[]
    for p in (OPT,FIX):
        a=raw[raw.policy==p].pivot(index="seed",columns="offset",values="attempts").loc[SEEDS].to_numpy()
        status.append(a>0)
    ax.imshow(np.vstack(status),extent=(-20.5,60.5,20,0),cmap=ListedColormap(["#B1BDC8",MINT]),
              interpolation="nearest",aspect="auto",vmin=0,vmax=1)
    ax.axhline(10,color="white",lw=1.5)
    ax.axvline(0,ls=":",c=RED,lw=1.5)
    ax.set_yticks([5,15],["Opt","Fixed-Share"],size=8.1)
    ax.set_xlabel("Slot relative to the step at t = 333")
    ax.set_xlim(-20.5,60.5)
    fig.text(.115,.003,"Gray cells have no risk sample. Shading in c–d shows 95% seed intervals. The dotted line marks the step.",
             fontsize=8.1,color=DIM)
    export(fig,"fig3_dtaci_dynamics")


def fig4(data):
    fig=plt.figure(figsize=(8.5,7.25))
    gs=fig.add_gridspec(2,2,left=.135,right=.965,bottom=.12,top=.94,hspace=.50,wspace=.30,height_ratios=[.87,1.03])
    ord3=[OPT,MLP,PRIOR,FULL,BFAIR,"SplitGreedy",STAT,BO]
    for j,ms in enumerate([2,5]):
        a=fig.add_subplot(gs[0,j])
        g=data["E3"].query("deadline_ms==@ms").set_index("policy").loc[ord3].copy().reset_index()
        head(a,("a   " if j==0 else "")+f"Discrete DVFS  ·  {ms} ms","x")
        for k,d,c,m,label in [("work_pct",-.14,TEAL,"o","Work"),("full_pct",.14,BLUE,"s","Full tasks")]:
            y=np.arange(len(g))+d
            a.hlines(y,g[k+"_lo"],g[k+"_hi"],lw=1.15,color=c)
            a.scatter(g[k],y,marker=m,c=c,s=16,label=label,zorder=3)
        a.set_yticks(range(len(g)),[SHORT.get(x,x) for x in g.policy] if not j else [""]*len(g))
        a.set_ylim(len(g)-.45,-.6)
        a.set_xlabel("Share (%)")
        a.set_xlim(left=0)
        if j:
            a.legend(loc="lower right",bbox_to_anchor=(1.,1.15),borderaxespad=0,ncol=2)
    e=data["E4"]
    select=[OPT,MLP,PRIOR,FULL,SAFE,DUAL]
    for j in range(2):
        a=fig.add_subplot(gs[1,j])
        head(a,["b   Shanghai  ·  all policies","Selected policies  ·  BV 0–4%"][j],"both")
        a.axvspan(0,2,color=MINT,alpha=.48,zorder=-3)
        a.axvline(2,c=TEAL,lw=.95,ls=":")
        for c,col in [("sync",BLUE),("segmented",TEAL)]:
            g=e[e.clock==c]
            for row in g.itertuples():
                k=row.battery_viol_pct
                if not np.isfinite(k) or (j and k>4):
                    continue
                y=row.work_pct
                if j and row.policy not in select:
                    continue
                a.scatter(k,y,marker="o" if row.deadline_viol_pct<=1 else "X",s=47 if row.policy in select else 25,
                          color=col,edgecolor="white",linewidth=.45,zorder=4,alpha=1 if row.policy in select else .56)
        a.set_xlabel("Battery violations (%)")
        a.set_ylabel("Work (%)")
        a.set_xlim(0,4 if j else max(4.3,e.battery_viol_pct.max()*1.08))
        if j:
            g=e[e.policy.isin(select)&e.battery_viol_pct.le(4)].sort_values("work_pct")
            for yy,r0 in zip(np.linspace(.04,.96,len(g)),g.itertuples()):
                col=BLUE if r0.clock=="sync" else TEAL
                a.annotate(SHORT[r0.policy],(r0.battery_viol_pct,r0.work_pct),xycoords="data",
                    xytext=(1.03,yy),textcoords="axes fraction",size=7.5,ha="left",va="center",c=col,
                    arrowprops=dict(arrowstyle="-",lw=.55,color=col,alpha=.7),annotation_clip=False)
    fig.legend(handles=[Line2D([],[],marker="s",ls="",color=c,label=l) for c,l in
        [(BLUE,"Continuous overlap"),(TEAL,"Event-resolved")]]+
        [Line2D([],[],marker=m,ls="",color=INK,label=l) for m,l in [("o","Mean DV ≤ 1%"),("X","Mean DV > 1%")]],
        ncol=4,loc="lower center",bbox_to_anchor=(.52,.015))
    export(fig,"fig4_real_traces_e3_e4")


def fig5(data):
    fig,axs=plt.subplots(2,2,figsize=(8.45,6.55),gridspec_kw=dict(height_ratios=[1,1.3]))
    fig.subplots_adjust(hspace=.55,wspace=.34,top=.90,left=.17,bottom=.09,right=.98)
    time_df=data["timing"].query("superframe_interval==1")
    for i,k in enumerate(("work_pct","barrier_p99_ms")):
        ax=axs[0,i]
        head(ax,["a   Completion across scales","Barrier P99  ·  10 ms budget"][i])
        for j,p in enumerate([MLP,OPT,FULL,PRIOR]):
            g=time_df[time_df.policy==p].sort_values("users")
            err(ax,np.arange(4)+(j-1.5)*.05,g,k,COLS[j],"os^D"[j],SHORT[p],["-","--","-.",":"][j])
        ax.set_xticks(range(4),["4 / 50","9 / 200","16 / 500","25 / 1k"])
        ax.set_xlabel("Cells / users")
        ax.set_ylabel(["Work (%)","Time (ms)"][i])
        ax.set_ylim(bottom=0)
        if i and ax.get_ylim()[1]>=10:
            ax.axhline(10,c=INK,ls=":",lw=1.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,bbox_to_anchor=(.56,1.005))
    f=data["E6"]
    settings=["base","base","base","base","gamma0.05","DelayedOCV","DelayedOCV-Adap","DelayedOCV-6","DelayedOCV-8"]
    names=[OPT,"C-RPD-BatOnly","C-RPD-NoPowerOpt",NOCHARGE,"C-RPD-SingleACI",OPT,OPT,OPT,OPT]
    labels=["Opt","Battery only","No power opt.","No precharge","Single 0.05","OCV, no buffer","Adaptive","Fixed 6 µJ","Fixed 8 µJ"]
    g=pd.DataFrame([f[(f.condition==s)&(f.policy==p)].iloc[0] for s,p in zip(settings,names)])
    for j,keys in enumerate([RISK,["work_pct","full_pct"]]):
        ax=axs[1,j]
        head(ax,["b   Physical risk","Completion"][j],"x")
        for i,k in enumerate(keys):
            y=np.arange(len(g))+(i-.5)*.31
            col=([RED,BLUE] if j==0 else [TEAL,BLUE])[i]
            ax.hlines(y,g[k+"_lo"],g[k+"_hi"],color=col,lw=1.4)
            ax.scatter(g[k],y,c=col,marker="os"[i],s=18,label=(["BV","DV"] if j==0 else ["Work","Full tasks"])[i],zorder=4)
            if j==0:
                ax.axvline([2,1][i],ls=":",c=col,lw=.9)
        ax.axhline(4.5,c=GRAY,lw=.8)
        ax.set_ylim(8.65,-.65)
        ax.set_yticks(range(len(g)),labels if j==0 else [""]*len(g))
        ax.set_xlabel(["Violations (%)","Share (%)"][j])
        ax.set_xlim(left=0)
        ax.legend(loc="lower right",bbox_to_anchor=(1,1.01),borderaxespad=0,ncol=2,columnspacing=.6,handletextpad=.25)
    export(fig,"fig5_e5_e6_scale_ablation")

def learning(data):
    tr=read(OUT/"training.csv").query("exp=='E4'")
    fig,axs=plt.subplots(3,2,figsize=(8.25,6.9),sharex="col")
    fig.subplots_adjust(hspace=.34,wspace=.22,top=.88,left=.11,bottom=.08,right=.98)
    order=[MLP,FULL,SAFE,DUAL,"MAPPO-GAT-Clip","MAPPO-GAT","PPO-Lagrangian","LyDROO"]
    for j,prefix in enumerate(("","val_")):
        for i,metric in enumerate(["work_pct",*RISK]):
            ax=axs[i,j]
            head(ax,["a   Training","b   Validation"][j] if i==0 else "")
            for k,p in enumerate(order):
                col=prefix+metric
                table=tr[tr.policy==p].pivot(index="episode",columns="seed",values=col).dropna(how="all")
                mu=table.mean(axis=1)
                if j:
                    ax.plot(mu.index,mu,c=(COLS+[DIM,GRAY])[k],marker="o^sDovhP"[k],ms=3.6,
                            lw=1.5 if k<4 else 1.,ls="-" if k<4 else "--",label=SHORT.get(p,p))
                else:
                    ax.plot(mu.index,mu.rolling(5,min_periods=1).mean(),color=(COLS+[DIM,GRAY])[k],
                            ls="-" if k<4 else "--",lw=1.5 if k<4 else 1.,label=SHORT.get(p,p))
            if i:
                ax.axhline([0,2,1][i],color=INK,lw=.9,ls=":")
            if not j:
                ax.set_ylabel(["Work (%)","BV (%)","DV (%)"][i])
            if i==2:
                ax.set_xticks([10,20,30,40,50,60])
                ax.set_xlabel("Episode"+("  ·  trailing 5-episode mean" if not j else "  ·  selection window"))
    fig.legend(*axs[0,1].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.53,1.),ncol=4)
    export(fig,"fig_s1_learning_curves")


def segments():
    fig,ax=plt.subplots(figsize=(7.55,2.4))
    ax.set_xlim(0,10)
    ax.set_ylim(-.1,2.9)
    ax.set_yticks([1.95,.76],["Cell 1","Cell 2"])
    ax.set_xticks([0,1,2,3,4,5,6,7,8,9,10])
    ax.set_xlabel("Within-frame time (ms)  ·  schematic")
    head(ax,"Event-resolved uplink overlap","x")
    ax.axvspan(1.5,2,color="#FFEFCD",zorder=0)
    for y,start,end in [(1.95,.25,2),(.76,1.5,3.15)]:
        for a,b,c in [(0,start,GRAY),(start,end,TEAL),(end,end+.25,BLUE)]:
            ax.barh(y,b-a,left=a,height=.57,color=c,edgecolor="white",lw=.7)
        ax.text((start+end)/2,y,"Uplink",color="white",ha="center",va="center",weight="bold")
    for x in [1.5,2]:
        ax.axvline(x,c=GOLD,ls="--",lw=.9)
    ax.annotate("Mutual interference",(1.75,1.35),(4.6,1.35),ha="left",va="center",color=GOLD,
                arrowprops=dict(arrowstyle="-|>",color=GOLD))
    ax.legend(handles=[Rectangle((0,0),1,1,color=c,label=l) for c,l in
               [(GRAY,"Precharge"),(TEAL,"Uplink"),(BLUE,"Edge processing")]],ncol=1,loc="center right")
    export(fig,"fig_s2_segments")


def supplementary(data):
    fig,axs=plt.subplots(2,2,figsize=(8.2,5.7))
    fig.subplots_adjust(hspace=.5,wspace=.31,top=.85,bottom=.12,left=.095,right=.99)
    for ax,k,title in zip(axs.ravel(),["work_pct","battery_viol_pct","deadline_viol_pct","end_queued_pct"],
                           ["a   Work","b   Battery violations","c   Deadline violations","d   End backlog"]):
        head(ax,title)
        g=data["matched_load"]
        for j,p in enumerate([OPT,FIX,*DRO,STAT]):
            f=g[g.policy==p].sort_values("load")
            err(ax,np.arange(5)+.035*(j-2.5),f,k,COLS[j],"os^Dhv"[j],SHORT[p],"-" if j<2 else "--")
        ax.set_xticks(range(5),[".004",".0125",".025",".05",".08"])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("%",rotation=0)
        if k=="battery_viol_pct":
            ax.set_yscale("symlog",linthresh=2)
            ax.set_yticks([0,1,2,5,10,30,100],["0","1","2","5","10","30","100"])
            ax.set_title("b   BV  ·  linear to 2%, then log",loc="left")
    fig.supxlabel("Expected arrivals per user per slot",y=.015,fontsize=9.3)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc="upper center")
    export(fig,"fig_s3_matched_load")
    fig,axs=plt.subplots(3,2,figsize=(8.3,7),sharex=True,sharey="row")
    fig.subplots_adjust(hspace=.38,wspace=.16,top=.90,left=.10,bottom=.12,right=.98)
    for j,stress in enumerate([False,True]):
        for i,k in enumerate(["work_pct","battery_viol_pct","deadline_viol_pct"]):
            ax=axs[i,j]
            head(ax,("b   Permanent missing reports" if stress else "a   Delayed reports") if i==0 else "")
            for u,key in enumerate(["fixed8","fixed6","none","adaptive"]):
                g=data["buffers"]
                f=g[(g.stress==stress)&(g.condition=="ocv-"+key)].sort_values("delay_b")
                err(ax,np.arange(4)+.045*(u-1.5),f,k,COLS[u],"os^D"[u],
                    ["Fixed 8 µJ","Fixed 6 µJ","No buffer","Adaptive"][u],"-" if u<2 else "--")
            if i:
                ax.axhline([0,2,1][i],lw=.9,ls=":",color=INK)
            if not j:
                ax.set_ylabel(["Work (%)","BV (%)","DV (%)"][i])
            ax.set_xticks(range(4),["0 / 0","1 / 0.5","3 / 1.0","5 / 1.5"])
            if i==0:
                ax.set_ylim(29,42)
            elif i==1:
                ax.set_ylim(-.05,2.1)
            else:
                ax.set_ylim(-.02,1.06)
    fig.supxlabel("Battery feedback delay (slots) / OCV noise standard deviation (µJ)",y=.035,fontsize=9.3)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc="upper center",bbox_to_anchor=(.54,1.))
    export(fig,"fig_s4_ocv")


def render():
    if (BASE/"manifest.json").exists():
        raise FileExistsError("Sealed output")
    data={name:read(TABLES/(name+".csv")) for name in
          ["E1","E2","E3","E4","E6","matched_load","buffers","timing","events_aligned"]}
    architecture()
    fig2(data)
    fig3(data)
    fig4(data)
    fig5(data)
    learning(data)
    segments()
    supplementary(data)


if __name__=="__main__":
    render()
