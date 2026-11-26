"""
Apaga as pastas de resultados geradas por treinar.py e experimentos.py.

Exemplos (rodar na pasta rede_hibrida):
    python scripts/limpar.py              (pede confirmação)
    python scripts/limpar.py --sim        (apaga sem perguntar)
"""
import argparse
import os
import shutil

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTAS = ["resultados", "resultados_experimentos"]


def main():
    ap = argparse.ArgumentParser(description="Apaga as pastas de resultados")
    ap.add_argument("--sim", action="store_true", help="não pedir confirmação")
    a = ap.parse_args()

    alvos = [os.path.join(RAIZ, p) for p in PASTAS if os.path.isdir(os.path.join(RAIZ, p))]
    if not alvos:
        print("Nada para apagar.")
        return

    print("Serão apagadas:\n  " + "\n  ".join(alvos))
    if not a.sim and input("Confirmar? [s/N] ").strip().lower() != "s":
        print("Cancelado.")
        return

    for p in alvos:
        shutil.rmtree(p)
    print("Resultados apagados.")


if __name__ == "__main__":
    main()
