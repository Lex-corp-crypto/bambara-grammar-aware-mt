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
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/{nom}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("écrit figures/" + nom + ".png / .pdf")


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
D5, D1 = lire(F5), lire(F1)

# ---------- figure 1 : forêt
VAR = ["expert", "random", "const", "hashw", "rules_v1", "noise30"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (jeu, titre) in zip(axes, SETS):
    for i, v in enumerate(VAR):
        d = ecarts(D5, v, jeu); r = resume(d)
        if not r:
            continue
        m, ic, n = r
        y = len(VAR) - 1 - i
        ax.plot(d, [y] * len(d), "o", color=COUL[v], alpha=.35, ms=4)
        ax.errorbar(m, y, xerr=ic, fmt="D", color=COUL[v], capsize=3, ms=7)
        ax.text(1.02, y, f"n={n}", va="center", fontsize=8, color="gray", transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axvline(0, color="k", lw=.8)
    ax.set_title(titre); ax.set_xlim(-2.2, 2.6); ax.set_xlabel("écart à la baseline (chrF++)")
axes[0].set_yticks(range(len(VAR))); axes[0].set_yticklabels([NOM[v] for v in reversed(VAR)])
fig.suptitle("Écart à la baseline par bloc de graine (5 époques, 10 %, fr→bam) : losange = moyenne et IC 95 %, points = blocs", fontsize=10, y=1.06)
plt.subplots_adjust(wspace=.28)
sauver(fig, "fig1_foret")

# ---------- figure 2 : durée d'entraînement
if D1:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (jeu, titre) in zip(axes, SETS):
        for j, v in enumerate(("expert", "random")):
            for k, (dat, lab) in enumerate(((D1, "1 époque"), (D5, "5 époques"))):
                d = ecarts(dat, v, jeu); r = resume(d)
                if not r:
                    continue
                x = j * 3 + k
                ax.plot([x] * len(d), d, "o", color=COUL[v], alpha=.3, ms=4)
                ax.errorbar(x, r[0], yerr=r[1], fmt="D", color=COUL[v], capsize=3, ms=7, mfc=COUL[v] if k else "white")
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(["expert\n1 ép.", "expert\n5 ép.", "aléatoire\n1 ép.", "aléatoire\n5 ép."], fontsize=8)
        ax.set_title(titre)
    axes[0].set_ylabel("écart à la baseline (chrF++)")
    fig.suptitle("Le coût du format intercalé s'efface avec la durée d'entraînement (blocs de graine, IC 95 %)", fontsize=10, y=1.04)
    sauver(fig, "fig2_duree")
else:
    print("fig2 non produite : results/nllb_ep1_blocs/runs.jsonl absent")

# ---------- figure 3 : dose-réponse
ACCORD = {"random": 9.0, "noise30": 49.9, "rules_v1": 65.2, "expert": 100.0}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (jeu, titre) in zip(axes, SETS):
    for v, x in ACCORD.items():
        r = resume(ecarts(D5, v, jeu))
        if r:
            ax.errorbar(x, r[0], yerr=r[1], fmt="D", color=COUL[v], capsize=3, ms=7)
            dy = {"expert": -22, "rules_v1": 14, "noise30": -22, "random": 14}[v]
            ax.annotate(NOM[v].split(" (")[0], (x, r[0]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8)
    for v, ls in (("const", "--"), ("hashw", ":")):
        r = resume(ecarts(D5, v, jeu))
        if r:
            ax.axhline(r[0], color=COUL[v], ls=ls, lw=1.4, label=NOM[v])
    ax.axhline(0, color="k", lw=.8); ax.set_title(titre); ax.set_xlabel("accord des étiquettes avec expert (%)")
axes[0].set_ylabel("écart à la baseline (chrF++)")
if axes[0].get_legend_handles_labels()[0]:
    axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Gain selon la qualité des étiquettes : pas de courbe dose-réponse (blocs de graine, IC 95 %)", fontsize=10, y=1.04)
sauver(fig, "fig3_dose_reponse")
