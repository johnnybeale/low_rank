"""Draft: lifetime error against R_iso(light-dark), R_iso(dark-dark) and their ratio, one point per quality-grid cell
(qFo-Fo, b <= 50 %, 28 delays). Run from the repository root."""
import json,glob,numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
INP="FoFo maps, q-weighted"; rows=[]
for f in glob.glob("ra_quality_grid/results/*/*.json"):
    j=json.load(open(f)); r=j["inputs"][INP]
    if j["seed"]<0 or j["f"]>0.5 or j["n_delays"]!=28: continue
    L=np.log1p(np.array(r["lifetime_err_pct"])/100); q=j["quality"]
    rows.append(dict(point=j["point"],d=j["d"],e=min(100*(np.exp(np.sqrt(np.mean(L**2)))-1),1000),
                     s=100*q["riso_signal"],n=100*q["riso_noise"]))
c=pd.DataFrame(rows).groupby("point").agg(d=("d","first"),e=("e","median"),s=("s","median"),n=("n","median")).reset_index()
c["r"]=c.s/c.n
COL=dict(zip([1.0,1.5,2.0,2.5,3.0],["#0b3c7d","#2a78d6","#1baf7a","#c98500","#d55181"]))
fig,ax=plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True,sharey=True)
for x,a,lab in [("s",ax[0],"R$_{iso}$(light–dark) (%), error-free"),("n",ax[1],"R$_{iso}$(dark–dark) (%)"),("r",ax[2],"signal-to-noise ratio\nR$_{iso}$(light–dark) / R$_{iso}$(dark–dark)")]:
    for d,col in COL.items():
        s=c[c.d==d]; a.plot(s[x],s.e,"o",ms=3.5,alpha=.75,color=col,label=f"{d:.1f} Å")
    a.set(xscale="log",yscale="log",xlabel=lab); a.axhline(10,ls=":",color="k",lw=.8)
    for sp in ["top","right"]: a.spines[sp].set_visible(False)
ax[2].axvline(1,color="#888",lw=.8)
from matplotlib.ticker import NullFormatter,ScalarFormatter
for a,t in [(ax[0],[1,2,5,10]),(ax[1],[3,5,10,20])]: a.set_xticks(t,[str(v) for v in t]); a.xaxis.set_minor_formatter(NullFormatter())
ax[0].set_ylabel("lifetime error (%), median of cell"); ax[0].legend(fontsize=7,frameon=False)
ax[0].set_title("(a) signal",loc="left"); ax[1].set_title("(b) noise",loc="left"); ax[2].set_title("(c) signal-to-noise ratio",loc="left")
fig.suptitle("Quality grid, qFo–Fo, b ≤ 50 %, 28 delays; one point per grid cell (median of 10 replicates)",x=.01,ha="left",fontsize=9)
fig.savefig("paper/planning/drafts/fig_part2_riso.pdf"); fig.savefig("paper/planning/drafts/fig_part2_riso.png",dpi=150)
c.rename(columns={"s":"riso_signal_pct","n":"riso_noise_pct","r":"ratio","e":"lifetime_err_pct"}).to_csv("paper/planning/drafts/csv/prism_part2_riso_cells.csv",index=False,float_format="%.4g")
for lo,hi in [(0,1),(1,3),(3,100)]:
    s=c[(c.s>=lo)&(c.s<hi)]; print(f"signal {lo}-{hi}%: {len(s)} cells, <=10%: {(s.e<=10).mean():.0%}")
