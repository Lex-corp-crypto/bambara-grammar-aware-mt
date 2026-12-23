"""Figures du mémoire (écarts en BLOCS de graine, jamais entre sessions). Depuis la racine du projet : python figures.py
Lit les runs.jsonl de results/nllb_ep5_sess, nllb_ep5_dose, nllb_ep5_ctrl (5 époques) et results/nllb_ep1_blocs (1 époque).
Écrit figures/*.png et figures/*.pdf. Un fichier absent est ignoré (la figure correspondante le signale).
  fig1_foret.png          : écart à la baseline de chaque variante d'étiquettes, 3 jeux de test, IC à 95 %, un point par bloc
  fig2_duree.png          : écart à la baseline à 1 époque contre 5 époques (expert et random)
  fig3_dose_reponse.png   : écart à la baseline selon l'accord des étiquettes avec expert (+ lignes const / hashw)"""
import json, re, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F5 = ["results/nllb_ep5_sess/runs.jsonl", "results/nllb_ep5_dose/runs.jsonl", "results/nllb_ep5_ctrl/runs.jsonl"]
F1 = ["results/nllb_ep1_blocs/runs.jsonl"]
SETS = [("test_in", "test_in"), ("test_in_norm", "test_in (normalisé)"), ("test_ood", "test_ood")]
TC = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18,
      13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09}
NOM = {"expert": "expert", "random": "aléatoire", "const": "constante (const)", "hashw": "hachage (hashw)",
       "rules_v1": "règles v1 (65 %)", "noise30": "bruit 30 (50 %)"}
COUL = {"expert": "#0072B2", "random": "#D55E00", "const": "#009E73", "hashw": "#CC79A7", "rules_v1": "#E69F00", "noise30": "#56B4E9"}


def lire(files):
    """-> {fichier: {(variante, jeu): {graine: chrF++}}}"""
    out, vus = {}, {}
    for p in files:
        if not Path(p).exists():
            print("absent :", p); continue
        h = __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()
        if h in vus:
            print(f"ATTENTION : {p} est identique à {vus[h]} (même contenu) : ignoré. Retélécharge le bon runs.jsonl depuis le Drive.")
            continue
        vus[h] = p
        d = defaultdict(dict)
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            m = re.match(r"nllb_fr2bam_(?:none|interleaved-(.+)-none)_f0\.1_s(\d+)$", r["run_id"])
            if m:
                d[(m.group(1) or "B", r["testset"])][int(m.group(2))] = r["chrf"]
        out[p] = d
        print(f"{p} : variantes {sorted({k[0] for k in d})} ; graines {sorted({g for v in d.values() for g in v})}")
    return out


def ecarts(data, a, jeu):
    """écarts a - B, un par bloc (fichier, graine) où a et B existent"""
    d = []
    for p, dd in data.items():
        A, B = dd.get((a, jeu), {}), dd.get(("B", jeu), {})
        d += [A[k] - B[k] for k in sorted(set(A) & set(B))]
    return d


def resume(d):
    n = len(d)
    if n < 2:
        return None
    m, sd = st.mean(d), st.stdev(d)
    return m, TC.get(n - 1, 2.0) * sd / math.sqrt(n), n


def sauver(fig, nom):
    Path("figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        kw = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kw["dpi"] = 400
        fig.savefig(f"figures/{nom}.{ext}", **kw)
    plt.close(fig)
    print("écrit figures/" + nom + ".png / .pdf / .svg")


plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
})
D5, D1 = lire(F5), lire(F1)
LBL_BG = {"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.9}

# ---------- figure 1 : forêt
VAR = ["expert", "random", "const", "hashw", "rules_v1", "noise30"]
ns_by_var = {v: {len(ecarts(D5, v, j)) for j, _ in SETS} for v in VAR}
same_n = all(len(s) == 1 for s in ns_by_var.values())
fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.6), sharey=True)
for idx, (ax, (jeu, titre)) in enumerate(zip(axes, SETS)):
    ax.grid(axis="x", color="#E6E6E6", lw=0.7, zorder=0)
    ax.axvline(0, color="#222222", lw=1.0, zorder=1)
    for i, v in enumerate(VAR):
        d = ecarts(D5, v, jeu); r = resume(d)
        if not r:
            continue
        m, ic, n = r
        y = len(VAR) - 1 - i
        ax.plot(d, [y] * len(d), "o", color=COUL[v], alpha=.42, ms=4.5, zorder=2)
        ax.errorbar(m, y, xerr=ic, fmt="D", color=COUL[v], capsize=3.5, elinewidth=1.8, capthick=1.3, ms=7.2, zorder=3)
        if not same_n or idx == len(SETS) - 1:
            ax.text(1.03, y, f"n={n}", va="center", fontsize=9, color="#444444",
                    transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_title(titre, pad=8)
    ax.set_xlim(-2.1, 2.4)
axes[0].set_yticks(range(len(VAR)))
axes[0].set_yticklabels([NOM[v] for v in reversed(VAR)])
fig.supxlabel("écart à la baseline (chrF++)", fontsize=10.5, y=-0.03)
fig.suptitle("Écart à la baseline par bloc de graine (5 époques, 10 %, fr→bam) : losange = moyenne et IC 95 %, points = blocs",
             fontsize=10.8, fontweight="bold", y=1.04)
plt.subplots_adjust(wspace=.12 if same_n else .32)
sauver(fig, "fig1_foret")

# ---------- figure 2 : durée d'entraînement
if D1:
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.5), sharey=True)
    X_POS = {("expert", 0): 0.0, ("expert", 1): 1.15, ("random", 0): 2.85, ("random", 1): 4.0}
    for ax, (jeu, titre) in zip(axes, SETS):
        ax.grid(axis="y", color="#E6E6E6", lw=0.7, zorder=0)
        ax.axhline(0, color="#222222", lw=1.0, zorder=1)
        for v in ("expert", "random"):
            for k, (dat, lab) in enumerate(((D1, "1 époque"), (D5, "5 époques"))):
                d = ecarts(dat, v, jeu); r = resume(d)
                if not r:
                    continue
                x = X_POS[(v, k)]
                ax.plot([x] * len(d), d, "o", color=COUL[v], alpha=.38, ms=4.5, zorder=2)
                ax.errorbar(x, r[0], yerr=r[1], fmt="D", color=COUL[v], capsize=3.5, elinewidth=1.8, capthick=1.3,
                            ms=7.2, mfc=COUL[v] if k else "white", mew=1.5, zorder=3)
        ax.set_xticks([0.0, 1.15, 2.85, 4.0])
        ax.set_xticklabels(["expert\n1 ép.", "expert\n5 ép.", "aléat.\n1 ép.", "aléat.\n5 ép."], fontsize=8.8)
        ax.set_xlim(-0.65, 4.65)
        ax.set_title(titre, pad=8)
    axes[0].set_ylabel("écart à la baseline (chrF++)")
    fig.suptitle("Le coût du format intercalé s'efface avec la durée d'entraînement (blocs de graine, IC 95 %)",
                 fontsize=10.8, fontweight="bold", y=1.04)
    plt.subplots_adjust(wspace=.12)
    sauver(fig, "fig2_duree")
else:
    print("fig2 non produite : results/nllb_ep1_blocs/runs.jsonl absent")

# ---------- figure 3 : dose-réponse
ACCORD = {"random": 9.0, "noise30": 49.9, "rules_v1": 65.2, "expert": 100.0}
OFF3 = {
    "random": (7, -6, "left"),
    "noise30": (-7, -14, "right"),
    "rules_v1": (7, 10, "left"),
    "expert": (-7, -14, "right"),
}
fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.6), sharey=True)
for ax, (jeu, titre) in zip(axes, SETS):
    ax.grid(True, color="#ECECEC", lw=0.6, zorder=0)
    ax.axhline(0, color="#222222", lw=1.0, zorder=1)
    for v, ls in (("const", "--"), ("hashw", ":")):
        r = resume(ecarts(D5, v, jeu))
        if r:
            ax.axhline(r[0], color=COUL[v], ls=ls, lw=1.6, label=NOM[v], zorder=2)
    for v, x in ACCORD.items():
        r = resume(ecarts(D5, v, jeu))
        if r:
            ax.errorbar(x, r[0], yerr=r[1], fmt="D", color=COUL[v], capsize=3.5, elinewidth=1.8, capthick=1.3, ms=7.2, zorder=3)
            dx, dy, ha = OFF3[v]
            ax.annotate(NOM[v].split(" (")[0], (x, r[0]), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, va="center", fontsize=8.8, bbox=LBL_BG, zorder=4)
    ax.set_xlim(-2, 110)
    ax.set_title(titre, pad=8)
axes[0].set_ylabel("écart à la baseline (chrF++)")
fig.supxlabel("accord des étiquettes avec expert (%)", fontsize=10.5, y=-0.03)
if axes[0].get_legend_handles_labels()[0]:
    axes[0].legend(fontsize=8.5, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")
fig.suptitle("Gain selon la qualité des étiquettes : pas de courbe dose-réponse (blocs de graine, IC 95 %)",
             fontsize=10.8, fontweight="bold", y=1.04)
plt.subplots_adjust(wspace=.12)
sauver(fig, "fig3_dose_reponse")
