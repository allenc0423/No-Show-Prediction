# makes the figures/tables for the report from the notebook results
# usage: python plots.py results report
import json, os, sys
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

res, out = sys.argv[1], sys.argv[2]
load = lambda f: [json.loads(l) for l in open(os.path.join(res, f)) if l.strip()]
sk, sp = load("sklearn.jsonl"), load("spark.jsonl")
env = json.load(open(os.path.join(res, "env.json")))

models = ["LR", "LinearSVM", "RF", "GBT"]
names = {"LR": "LR", "LinearSVM": "Linear SVM", "RF": "RF", "GBT": "GBT"}
t = lambda r: mean(r["fit_s"])
S = {(r["model"], r["factor"]): r for r in sk if r["exp"] == "scale"}
P = {(r["model"], r["factor"]): r for r in sp if r["exp"] == "scale"}
ks = sorted(k for k in {k for _, k in S} if all((m, k) in S and (m, k) in P for m in models))
rows = [S[("LR", k)]["n_train"] for k in ks]
speed = {m: [t(S[(m, k)]) / t(P[(m, k)]) for k in ks] for m in models}
part = sorted([r for r in sp if r["exp"] == "partitions"], key=lambda r: r["partitions"])
grid = {e: {(r["trees"], r["depth"]): r for r in recs if r["exp"] == "grid"} for e, recs in (("sklearn", sk), ("spark", sp))}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})

def logaxes(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, alpha=0.3)

fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.4), sharex=True)
for ax, m in zip(axes.flat, models):
    ax.plot(rows, [t(S[(m, k)]) for k in ks], marker="o", label="scikit-learn")
    ax.plot(rows, [t(P[(m, k)]) for k in ks], marker="s", label="Spark MLlib")
    ax.set_title(names[m], fontsize=10)
    logaxes(ax)
for ax in axes[1]:
    ax.set_xlabel("Training rows")
for ax in axes[:, 0]:
    ax.set_ylabel("Fit time (s)")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{out}/fig_engines.pdf")

fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m, mk in zip(models, "os^D"):
    ax.plot(rows, speed[m], marker=mk, label=names[m])
ax.axhline(1, color="k", ls="--", lw=1)
ax.text(rows[0], 0.9, "same speed (Spark faster above)", fontsize=8, va="top")
logaxes(ax)
ax.set_xlabel("Training rows")
ax.set_ylabel(r"Speed-up $S = T_{\mathrm{sklearn}}\,/\,T_{\mathrm{Spark}}$")
ax.set_ylim(top=1.5)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.88))
fig.tight_layout()
fig.savefig(f"{out}/fig_speedup.pdf")

fig, ax = plt.subplots(figsize=(5.2, 3.0))
ps = [r["partitions"] for r in part]
mt = [t(r) for r in part]
ax.errorbar(ps, mt, yerr=[[a - min(r["fit_s"]) for a, r in zip(mt, part)], [max(r["fit_s"]) - a for a, r in zip(mt, part)]],
            marker="o", capsize=3)
ax.set_xscale("log", base=2)
ax.set_xticks(ps)
ax.set_xticklabels([str(p) for p in ps])
ax.set_xlabel("Number of partitions P")
ax.set_ylabel("RF fit time (s)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(f"{out}/fig_partitions.pdf")

f3 = lambda v: f"{v:.3f}"
sec = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"

L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
     "Model & Library & AUC & Sens. & Spec. & $F_1$ & $T_\\mathrm{fit}$ (s) \\\\", "\\midrule"]
for i, m in enumerate(models):
    for lib, D in (("scikit-learn", S), ("Spark MLlib", P)):
        r = D[(m, ks[0])]
        L.append(f"{names[m] if D is S else ''} & {lib} & {f3(r['auc'])} & {f3(r['sensitivity'])} & "
                 f"{f3(r['specificity'])} & {f3(r['f1'])} & {sec(t(r))} \\\\")
    if i < 3:
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_accuracy.tex", "w").write("\n".join(L) + "\n")

L = [f"\\begin{{tabular}}{{@{{}}ll{'r' * len(ks)}@{{}}}}", "\\toprule",
     "Model & & " + " & ".join(f"$\\times${k}" for k in ks) + " \\\\",
     " & ".join(["Rows (M)", ""] + [f"{n / 1e6:.2f}" for n in rows]) + " \\\\", "\\midrule"]
for i, m in enumerate(models):
    L.append(" & ".join([names[m], "sklearn"] + [sec(t(S[(m, k)])) for k in ks]) + " \\\\")
    L.append(" & ".join(["", "Spark"] + [sec(t(P[(m, k)])) for k in ks]) + " \\\\")
    L.append(" & ".join(["", "\\emph{S}"] + [f"\\emph{{{v:.2f}}}" if v >= 0.1 else f"\\emph{{{v:.3f}}}" for v in speed[m]]) + " \\\\")
    if i < 3:
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_runtime.tex", "w").write("\n".join(L) + "\n")

best = {e: max(g.values(), key=lambda r: r["val_auc"]) for e, g in grid.items()}
val = lambda e, r: "\\textbf{" + f3(r["val_auc"]) + "}" if r is best[e] else f3(r["val_auc"])
L = ["\\begin{tabular}{@{}cc|cc|cc@{}}", "\\toprule",
     " & & \\multicolumn{2}{c|}{Validation AUC} & \\multicolumn{2}{c}{$T_\\mathrm{fit}$ (s)} \\\\",
     "Trees & Depth & sklearn & Spark & sklearn & Spark \\\\", "\\midrule"]
for key in sorted(grid["sklearn"]):
    a, b = grid["sklearn"][key], grid["spark"][key]
    L.append(f"{key[0]} & {key[1]} & {val('sklearn', a)} & {val('spark', b)} & {sec(t(a))} & {sec(t(b))} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{out}/tab_grid.tex", "w").write("\n".join(L) + "\n")

nums = {
    "cores": env.get("spark_cores", env.get("cpu_count")),
    "ramgb": env.get("ram_gb"),
    "cpumodel": env.get("cpu_model", "").replace("(R)", "").replace("(TM)", ""),
    "sparkver": env.get("pyspark"),
    "sklearnver": env.get("sklearn"),
    "maxk": ks[-1],
    "factorlist": ", ".join(map(str, ks)),
    "maxrows": f"{rows[-1] / 1e6:.2f}",
    "partk": part[0]["factor"],
}
with open(f"{out}/numbers_final.tex", "w") as f:
    for k, v in nums.items():
        f.write(f"\\newcommand\\{k}{{{v}}}\n")
