from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
from settings import ROOT,NAMES,SEEDS,METHODS,TAU,load_data,run_id,stopping,widths
from training import load_run,prediction
METHOD_NAMES=METHODS
COLORS=["#377EB8","#F18727","#299D76","#A05AAA","#D94B59"]
TITLE_SIZE=12
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":True,
 "axes.spines.right":True,"axes.linewidth":.85,"axes.edgecolor":"#303030",
 "pdf.fonttype":42,"figure.facecolor":"white","legend.frameon":False,"text.usetex":False,
 "axes.titlesize":TITLE_SIZE,"axes.titleweight":"bold"})
def mean_sd(a):
    return a.mean(axis=0),a.std(axis=0,ddof=1)
def finish(fig, g, name):
    g["out"].mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(g["out"]/f"{name}.{ext}", dpi=450, bbox_inches="tight", pad_inches=.05)
    plt.show()
    plt.close(fig)

def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE4E7", linewidth=.55)
    ax.tick_params(length=3, width=.65)

def error_panels(g, ex, ylim=None, alpha=.18, width_scale="power"):
    from matplotlib.ticker import FuncFormatter
    fig = plt.figure(figsize=(8.4,5.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=.035, h_pad=.025, wspace=.035, hspace=.025)
    grid = fig.add_gridspec(4, 1, height_ratios=[1, .23, 1,.22])
    top_grid = grid[0].subgridspec(1, 3)
    lower_row = grid[2].subgridspec(1, 3, width_ratios=[1, 12, 1])
    lower_grid = lower_row[0, 1].subgridspec(1, 2, wspace=.08)
    axes = [fig.add_subplot(top_grid[i]) for i in range(3)]
    mean, sd = mean_sd(g["errors"])
    if "tnn_errors" in g:
        trials=g["tnn_errors"]
        mean[2]=trials.mean(axis=0)
        sd[2]=trials.std(axis=0,ddof=1) if len(trials)>1 else np.nan
    n = g["n"]
    xt = sorted({int(n[0]),int(n[-1]),*[k for k in (10,100) if n[0]*1.5<k<n[-1]/1.5]})
    for i, ax in enumerate(axes):
        for j,d in enumerate(g["delta"]):
            c=COLORS[j % len(COLORS)]
            ax.fill_between(n,np.maximum(0,mean[i,j]-sd[i,j]),mean[i,j]+sd[i,j],
                            color=c,linewidth=0,alpha=alpha)
            ax.plot(n,mean[i,j],color=c,lw=1.8,ls="-",label=fr"$δ={d:.3g}$")
        if i < 2:
            for j in range(len(g["delta"])):
                stops=g["stops"][:,i,j]
                ok=np.isfinite(stops)
                wi=np.searchsorted(n,stops[ok])
                points=g["errors"][np.flatnonzero(ok),i,j,wi]
                if ok.any():
                    ax.scatter(stops[ok].mean(),points.mean(),s=68,marker="D",
                               facecolor=COLORS[j%len(COLORS)],
                               edgecolor="white",linewidth=.6,zorder=4)
        ax.margins(y=.07)
        if ylim and ylim.get(METHOD_NAMES[i]) is not None:
            ax.set_ylim(ylim[METHOD_NAMES[i]])
        else:
            lo, hi = ax.get_ylim()
            ax.set_ylim(bottom=-.045*hi if lo <= 0 else lo)
        if width_scale == "power":
            power = .2   # 上传的最新版绘图文件的实际设置
            ax.set_xscale("function", functions=(
                lambda x: np.sign(x)*np.abs(x)**power,
                lambda x: np.sign(x)*np.abs(x)**(1/power)))
        elif width_scale == "log":
            ax.set_xscale("log")
        else:
            raise ValueError("width_scale 取 power 或 log")
        ax.set_xticks(xt,labels=[str(v) for v in xt])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(n[0]/1.12,n[-1]*1.14)
        ax.set_title(METHOD_NAMES[i], fontsize=TITLE_SIZE, fontweight="bold")
        ax.set_xlabel("Network width $n$",fontsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: np.format_float_positional(v,precision=8,trim="-")))
        tidy(ax)
        ax.tick_params(labelsize=10)
        ax.grid(False, which="both")
    axes[0].set_ylabel("Relative $L^2$ error $e_f$",fontsize=11)
    handles,labels=axes[0].get_legend_handles_labels()
    legend_ax=fig.add_subplot(grid[1,:])
    legend_ax.axis("off")
    from matplotlib.lines import Line2D
    circle = Line2D([], [], marker="D", markerfacecolor="#004488", color="#004488",
                    markersize=7, linestyle="none")
    stop_key = legend_ax.legend([circle], ["Mean stopping width"],
                                loc="lower center", fontsize=10.5, borderaxespad=0)
    legend_ax.add_artist(stop_key)
    legend_ax.legend(handles,labels,loc="upper center",borderaxespad=0,ncol=len(labels),fontsize=10.5,
                     handlelength=1.5,columnspacing=1.1)
    bottom_axes=[]
    for i,method in enumerate(METHOD_NAMES[:2]):
        stop_ax=fig.add_subplot(lower_grid[i])
        if i:
            stop_ax.sharey(bottom_axes[0])
        bottom_axes.append(stop_ax)
        stop_plot(g,method,stop_ax)
        if i:
            stop_ax.set_ylabel("")
            stop_ax.tick_params(axis="y", labelleft=False)
    upper = max(bottom_axes[0].get_ylim()[1], 3)
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(2, upper)
    bottom_axes[0].set_yticks([2, *ticks[(ticks > 2 + .08*(upper-2)) & (ticks <= upper)]])
    bottom_axes[0].set_ylim(2-.07/.93*(upper-2), upper)
    for ax in bottom_axes:
        ax.tick_params(labelsize=10)
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)
        ax.grid(False, which="both")
    seed_handles,seed_labels=bottom_axes[-1].get_legend_handles_labels()
    seed_ax=fig.add_subplot(grid[3]);seed_ax.axis("off")
    seed_ax.legend(seed_handles,seed_labels,ncol=6,loc="center",frameon=False,
                   fontsize=10.5,columnspacing=.9,handlelength=1.45)
    finish(fig,g,"errors_and_stopping_widths")

def stop_plot(g, method, ax):
    mi=METHOD_NAMES.index(method)
    d=g["delta"]
    vals=g["stops"][:,mi,:]
    marks=["o","s","^","v","P","X","<",">","h","*"]
    for i,row in enumerate(vals):
        ax.plot(np.arange(len(d)),row,color="#737A80",ls="--",lw=1.05,marker=marks[i],clip_on=False,ms=3.6,mfc="white",label="Individual initializations" if i==0 else "_nolegend_")
    means=[]; sd=[]
    for j,col in enumerate(vals.T):
        valid=col[np.isfinite(col)]
        means.append(valid.mean() if len(valid) else np.nan)
        sd.append(valid.std(ddof=1) if len(valid)>1 else np.nan)
        if len(valid)<len(col):
            ax.text(j,.96,f"{len(valid)}/{len(col)}",transform=ax.get_xaxis_transform(),ha="center",va="top")
    mean_points = ax.errorbar(np.arange(len(d)),means,yerr=sd,fmt="D",ms=7,capsize=4,elinewidth=2,color="#B23E32",zorder=6,label="Mean ± SD")
    mean_points.lines[0].set_clip_on(False)
    ax.set_xticks(np.arange(len(d)),[f"{v:.3g}" for v in d],rotation=0,ha="center")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))

    ax.set(xlabel="Noise level $δ$",ylabel="Stopping width $n(δ)$")
    ax.set_title(method,fontsize=TITLE_SIZE,fontweight="bold")
    tidy(ax)




def reconstruction(g, seed, ex):
    var={1:"s",2:"t"}[ex]
    from matplotlib.lines import Line2D
    si = list(g['seeds']).index(seed)
    j = g['j']
    x, truth, widths = g['x'], g['truth'], g['n']
    styles = [('ENN1', '#C83F49', '--'), ('ENN2', '#188253', (2,(3,2)))]
    if 'records' in g:
        if seed != g['seed']: raise ValueError('请更新 SEED 并重新读取 TNN 结果')
        styles.append(('Tikhonov-NN', '#D9A400', '-.'))
    fig, axs = plt.subplots(2, 3, figsize=(8.4,5.9), sharex=True)
    fig.subplots_adjust(left=.105,right=.98,bottom=.255,top=.91,wspace=.52,hspace=.33)
    for col, title in enumerate(['Initial', 'Selected', 'Largest']):
        top, bot = axs[:,col]
        top.plot(x, truth, color='#666666', lw=1.8)
        bot.update_datalim([(x[0],0)])
        bot.ticklabel_format(axis='y', style='sci', scilimits=(-3,3), useMathText=True)
        labels = []
        for mi,(method,color,ls) in enumerate(styles):
            n = [widths[0], g['stops'][si,0 if mi==2 else mi,j], widths[-1]][col]
            if not np.isfinite(n):
                labels.append(method+(' no reference' if mi==2 else ' did not stop'))
                continue
            idx = list(widths).index(n)
            f = prediction(g['records'][mi], idx)
            err = f-truth
            labels.append(f'{method} {int(n)}')
            top.plot(x,f,color=color,ls=ls,lw=1.8)
            bot.plot(x,err,color=color,ls=ls,lw=1.8)
            print(f'{title:15} {method}  n={int(n):4}  e_f={np.linalg.norm(err)/np.linalg.norm(truth):.5g}')
        nums=[v.split()[-1] for v in labels]
        sub = f'$n={nums[0]}$' if len(set(nums))==1 and nums[0].isdigit() else ', '.join(labels)
        if col != 1 and len(set(nums)) == 1 and nums[0].isdigit():
            heading = f"{title} (n = {nums[0]})"
        else:
            heading = "Selected widths"
            note = "Middle column: " + ",  ".join((v.rsplit(" ",1)[0]+(" $n_{ref}=" if v.startswith("Tikhonov") else " $n=")+v.split()[-1]+"$") if v.split()[-1].isdigit() else v for v in labels)
            fig.text(.5,.125,note,ha="center",fontsize=11)
        top.set_title(heading,fontsize=TITLE_SIZE,fontweight="bold",pad=8)
        bot.set_xlabel(f'${var}$',fontsize=12)
        for ax in (top,bot):
            ax.set_xlim(0,1)
            ax.set_xticks([0,.5,1],['0','0.5','1'])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(labelsize=10)
            ax.margins(y=.12)
            ax.grid(False)
    axs[0,0].set_ylabel(f'Solution $f({var})$',fontsize=11)
    axs[1,0].set_ylabel(rf'$f_n^\delta({var})-f^\dagger({var})$',fontsize=12)
    handles=[Line2D([],[],color='#666666',lw=1.8,label=r'Exact $f^\dagger$')]
    handles += [Line2D([],[],color=c,ls=l,lw=1.8,label=m) for m,c,l in styles]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=len(handles),fontsize=10.5)
    finish(fig,g,f'reconstruction_s{seed}_d{j+1}')


def assemble(ex,seed=1001,pct=.2,tau=TAU):
    data=load_data(ex)
    r=run_id(ex,data)
    ns=widths(ex)
    ds=data["deltas"]
    j0=list(data["pct"]).index(pct)
    errors=np.empty((len(SEEDS),3,len(ds),len(ns)))
    stops=np.full((len(SEEDS),2,len(ds)),np.nan)
    records=[]
    details=[]
    for s,init in enumerate(SEEDS):
        for m,method in enumerate(METHODS):
            for j,d in enumerate(ds):
                z=load_run(ex,init,j,method,data,r,keys=("residual","error_test"))
                errors[s,m,j]=z["error_test"]
                if m<2:
                    hit=stopping(z["residual"],d,tau)
                    if hit is not None: stops[s,m,j]=ns[hit]
                    details.append(dict(example=ex,seed=init,method=method,delta=d,
                                pct=data["pct"][j],actual_pct=data["actual_pct"][j],tau=tau,width=stops[s,m,j],found=hit is not None,
                                error=np.nan if hit is None else z["error_test"][hit],
                                residual=np.nan if hit is None else z["residual"][hit]))
                if init==seed and j==j0:
                    records.append(load_run(ex,init,j,method,data,r,
                              keys=("x","truth","a","b","c","offsets","error_test")))
    if len(records)!=3: raise ValueError("重构种子必须在 SEEDS 中")
    return dict(n=ns,delta=ds,errors=errors,stops=stops,seeds=SEEDS,seed=seed,j=j0,
        x=records[0]["x"],truth=records[0]["truth"],records=records,
        details=pd.DataFrame(details),out=ROOT/"figures"/f"tau{tau:g}"/NAMES[ex])

def eit_maps(g):
    from matplotlib.colors import Normalize
    seed=g["seed"]; j=g["j"]; si=SEEDS.index(seed)
    ns=g["n"]; ref=g["truth"]
    side=int(np.sqrt(ref.size))
    def grid(v): return v.reshape(side,side).T
    axis=np.unique(g["x"][:,0]); h=axis[1]-axis[0]
    extent=[axis[0]-h/2,axis[-1]+h/2]*2
    panels=[]
    for m in range(3):
        selected=g["stops"][si,m if m<2 else 0,j]
        idx=None if np.isnan(selected) else list(ns).index(int(selected))
        panels.append([(k,None if k is None else prediction(g["records"][m],k))
                       for k in (0,idx,len(ns)-1)])
    vals=[v for row in panels for _,v in row if v is not None]
    norm=Normalize(min(a.min() for a in [ref,*vals]),max(a.max() for a in [ref,*vals]))
    fig,axes=plt.subplots(6,4,figsize=(9,12),layout="constrained")
    for ax in axes[:,0]: ax.axis("off")
    def draw(ax,v,cmap,scale):
        img=ax.imshow(grid(v),extent=extent,origin="lower",cmap=cmap,norm=scale)
        ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1])
        return img
    axes[0,0].axis("on")
    im=draw(axes[0,0],ref,"viridis",norm)
    axes[0,0].set_title(r"Exact $f^\dagger$");axes[0,0].set(xlabel="$x$",ylabel="$y$")
    fig.colorbar(im,ax=axes[1,0],location="bottom",label="Conductivity")
    # One symmetric error scale per width column, shared across all methods.
    for c in range(3):
        values=[v-ref for row in panels for k,v in [row[c]] if v is not None]
        amp=max([np.max(np.abs(v)) for v in values]+[1e-15])
        scale=Normalize(-amp,amp)
        err_ax=[]
        for m,method in enumerate(METHODS):
            k,v=panels[m][c]
            ax,bx=axes[2*m:2*m+2,c+1]
            if v is None:
                for a in (ax,bx): a.axis("off");a.text(.5,.5,"No selected width",ha="center",transform=a.transAxes)
                continue
            desc=["Initial","Reference" if m==2 else "Stopping","Largest"][c]
            draw(ax,v,"viridis",norm); ax.set_title(f"{method}\n{desc}  $n={ns[k]}$",fontsize=10)
            errim=draw(bx,v-ref,"RdBu_r",scale);err_ax.append(bx)
            print(method,desc,f"signed error [{(v-ref).min():.5g}, {(v-ref).max():.5g}]")
            if c==0: bx.set_ylabel("Signed error")
        if err_ax: fig.colorbar(errim,ax=axes[-1,c+1],location="bottom",format="%.2g",label="Signed error")
    finish(fig,g,f"reconstruction_s{seed}_d{j+1}")

def summaries(groups):
    rows=pd.concat([g["details"] for g in groups],ignore_index=True)
    stats=(rows.groupby(["example","method","delta","pct"],as_index=False)
           .agg(found=("found","sum"),total=("found","size"),mean=("error","mean"),
                sd=("error","std"),mean_width=("width","mean"),sd_width=("width","std")))
    out=groups[0]["out"].parent if len(groups)==3 else groups[0]["out"]
    out.mkdir(parents=True,exist_ok=True)
    rows.to_csv(out/"individual_stops.csv",index=False)
    stats.to_csv(out/"stop_summary.csv",index=False)
    classical=[]
    for ex in sorted(rows.example.unique()):
        source=ROOT/NAMES[ex]/"classical"/f"summary_tau{rows.tau.iloc[0]:g}.csv"
        if source.exists():
            table=pd.read_csv(source)
            for row in table.itertuples():
                current=load_data(ex)
                idx=list(current["pct"]).index(row.pct)
                np.testing.assert_allclose(current["deltas"][idx],row.delta,rtol=1e-10,atol=1e-14)
            classical.append(table.rename(columns={"error_test":"classical_error","found":"classical_found"}))
    if classical:
        combined=stats.merge(pd.concat(classical)[["example","pct","classical_error","classical_found"]],
                             on=["example","pct"],how="left",validate="many_to_one")
        combined.to_csv(out/"ENN_and_classical.csv",index=False)
    print(rows.to_string(index=False))
    print(stats.to_string(index=False))
    return stats

def vertical(groups,stats):
    fig,axs=plt.subplots(3,1,figsize=(5.2,8.4),layout="constrained")
    for ex,ax in enumerate(axs,1):
        for m,color,mark in [("ENN1","#2059B5","o"),("ENN2","#AF3688","s")]:
            s=stats[(stats.example==ex)&(stats.method==m)]
            ax.plot(s.delta,s["mean"],color=color,marker=mark,mfc="none",ms=8 if m=="ENN1" else 4,lw=1.8,label=m)
            good=s.sd.notna()
            if good.any(): ax.errorbar(s.delta[good],s["mean"][good],yerr=s.sd[good],fmt="none",color=color,capsize=3)
        ax.set_xscale("log");ax.set_xticks(s.delta,[f"{v:.3g}" for v in s.delta],fontsize=8)
        ax.minorticks_off();ax.set(xlabel=r"Noise bound $\delta$",title=f"Example {ex}")
        ax.title.set_fontweight("bold")
        ax.set_ylabel(r"Relative $L^2$ error $e_f$")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.0),ncol=2,frameon=False)
    finish(fig,{"out":groups[0]["out"].parent},"ENN_selected_error_vs_noise_vertical")

def fixed_plot(ex,seed,pct,pairs,tau=TAU):
    from matplotlib.lines import Line2D
    data=load_data(ex); j=list(data["pct"]).index(pct)
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=True)
    fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.30,wspace=.27)
    for method,ax in zip(METHODS,axes):
        z=pairs[method]
        ax.set_xlabel("Cumulative Adam iterations")
        if z is None:
            ax.set_title(method);ax.text(.5,.5,"No stopping width",ha="center",transform=ax.transAxes)
            continue
        ax.set_title(f"{method}   ($n_{{fixed}}={int(z['width'])}$)")
        x=z["steps"]
        ax.plot(x,z["expanding"],"o-",color="#004488",lw=2.35,ms=5)
        ax.plot(x,z["fixed"],"s-",color="#009988",lw=2.35,ms=5,mfc="white")
        ax.set_xticks(x[np.unique(np.linspace(0,len(x)-1,min(4,len(x)),dtype=int))])
    axes[0].set_ylabel(r"Relative $L^2$ error $e_f$")
    fig.legend(handles=[Line2D([],[],color=c,marker=m,lw=2.35,label=l,mfc=fc)
         for c,m,l,fc in [("#004488","o","Expanding width","#004488"),("#009988","s","Fixed width","white")]],
         loc="lower center",ncol=2,fontsize=10.5)
    finish(fig,{"out":ROOT/"figures"/f"tau{tau:g}"/NAMES[ex]},f"matched_s{seed}_d{j+1}")
