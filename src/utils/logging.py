"""Journal console + fichier, et enregistrement des runs au format JSONL.

À importer comme `from src.utils.logging import get_logger` (depuis la
racine du projet), jamais en lançant un script depuis src/utils/.
"""
import json
import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:  # évite les doublons si appelé plusieurs fois
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def append_run(record: dict, path: str = "results/metrics/runs.jsonl") -> None:
    """Ajoute un run (config + scores) à la fin du fichier, une ligne par run."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")