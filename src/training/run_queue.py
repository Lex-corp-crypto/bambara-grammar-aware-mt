"""File d'attente des entraînements baseline, reprenable et parallélisable.

Un entraînement est "terminé" quand son run_id figure dans runs.jsonl (écrit
seulement à la fin d'un run). Un run interrompu est donc refait en entier.

Plusieurs terminaux peuvent lancer la MÊME commande en même temps : chaque
entraînement est réservé par un fichier verrou (results/metrics/claims/),
donc deux processus ne font jamais le même.

  python -m src.training.run_queue --dry-run              # voir la file
  python -m src.training.run_queue --threads 1            # un "ouvrier" (à lancer N fois)
  python -m src.training.run_queue --max-hours 8          # ne plus démarrer de run après 8 h
  python -m src.training.run_queue --reset-locks          # après un arrêt brutal (aucun ouvrier actif !)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_id(direction, fraction, seed):
    return f"baseline_{direction}_f{fraction}_s{seed}"


def default_queue(seeds=(0, 1, 2), fractions=(1.0, 0.5, 0.25, 0.1)):
    """Pour chaque graine : fr->bam à toutes les fractions, puis bam->fr à 100 %.
    Une graine entière est finie avant la suivante : on a une image complète
    très tôt, puis on la précise."""
    q = []
    for s in seeds:
        q += [("fr2bam", f, s) for f in fractions]
        q.append(("bam2fr", 1.0, s))
    return q


def done_ids(runs_path):
    p = Path(runs_path)
    if not p.exists():
        return set()
    return {json.loads(l)["run_id"] for l in open(p, encoding="utf-8") if l.strip()}


def pending(queue, done):
    return [q for q in queue if run_id(*q) not in done]


def try_claim(lock_dir, rid):
    """Réserve un entraînement. Retourne False si un autre ouvrier l'a déjà pris.
    O_EXCL rend la création atomique : un seul processus peut réussir."""
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock_dir / f"{rid}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def release(lock_dir, rid):
    (Path(lock_dir) / f"{rid}.lock").unlink(missing_ok=True)


def reset_locks(lock_dir):
    n = 0
    for f in Path(lock_dir).glob("*.lock"):
        f.unlink()
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/metrics/runs.jsonl")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--eval-limit", type=int, default=0, help="0 = jeux de test complets")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reset-locks", action="store_true")
    a = ap.parse_args()
    lock_dir = Path(a.runs).parent / "claims"

    if a.reset_locks:
        print(f"{reset_locks(lock_dir)} verrou(s) supprimé(s)")
        return

    todo = pending(default_queue(), done_ids(a.runs))
    print(f"{len(todo)} entraînements restants :")
    for d, f, s in todo:
        print("  ", run_id(d, f, s))
    if a.dry_run or not todo:
        return

    t0, failed, started = time.time(), [], 0
    try:
        for d, f, s in todo:
            rid = run_id(d, f, s)
            if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
                print(f"budget de {a.max_hours} h atteint : arrêt")
                break
            if rid in done_ids(a.runs):          # un autre ouvrier vient de le finir
                continue
            if not try_claim(lock_dir, rid):     # un autre ouvrier le fait en ce moment
                continue
            started += 1
            print(f"\n=== {rid} (ouvrier {os.getpid()}) ===", flush=True)
            cmd = [sys.executable, "-m", "src.training.train_baseline",
                   "--config", a.config, "--splits", a.splits, "--direction", d,
                   "--fraction", str(f), "--seed", str(s),
                   "--eval-limit", str(a.eval_limit)]
            if a.epochs:
                cmd += ["--epochs", str(a.epochs)]
            if a.threads:
                cmd += ["--threads", str(a.threads)]
            try:
                if subprocess.run(cmd).returncode != 0:
                    failed.append(rid)
                    print("ÉCHEC, on continue avec le suivant", flush=True)
            finally:
                release(lock_dir, rid)
    except KeyboardInterrupt:
        print("\nInterrompu. Relance la même commande pour reprendre.")
    print(f"\nOuvrier terminé : {started} entraînement(s) en {(time.time()-t0)/3600:.1f} h "
          f"| échecs : {failed or 'aucun'}")


if __name__ == "__main__":
    main()
