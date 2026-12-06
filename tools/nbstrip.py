"""Filtro git "clean" per i notebook: toglie output e contatori di esecuzione prima del commit.

Gli output contengono dati di terzi (prezzi Eurex, spot STOXX, curve BCE/BNS) che non vanno pubblicati. Il file sul
disco resta eseguito; solo la versione nel repository è senza output. Configurazione (una volta, nella cartella):

    git config filter.nbstrip.clean "python tools/nbstrip.py"
    git config filter.nbstrip.smudge cat

con `*.ipynb filter=nbstrip` in `.gitattributes`. Legge il notebook da stdin e lo scrive su stdout.
"""
import json
import sys


def strip(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell.get("metadata", {}).pop("execution", None)
    return nb


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    nb = strip(json.load(sys.stdin))
    sys.stdout.write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
