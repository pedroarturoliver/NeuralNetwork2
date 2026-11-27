"""
Vários treinamentos (sementes x neurônios x bases) e um resumo em CSV.

Exemplo (o mesmo desenho das deliberações: 50 sementes, H = 3, 10, 15, 20):
    python scripts/experimentos.py --bases breast steel --neuronios 3 10 15 20 --sementes 50
    python scripts/experimentos.py --dh uniforme ablacao     (3 redes treinadas juntas: 2 híbridas + sigmoide)

Saídas em resultados_experimentos/:
    experimentos.csv   1 linha por (base, H, semente, rede) com EQM e métricas de teste
    resumo.csv         média e desvio por (base, H, rede)
Usa vários processos se --processos > 1.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from dataclasses import replace  # noqa: E402

from redehibrida import Config, carregar_base, treinar, treinar_paralelo  # noqa: E402


def um_experimento(args):
    base, h, s, cfg_dict, modos = args
    D = carregar_base(base)
    cfg = Config(**{**cfg_dict, "n_h": h, "semente": s, "verbose": False})
    if len(modos) == 1:
        resultados = {modos[0]: treinar(D, replace(cfg, distribuicao_dh=modos[0]))}
    else:   # as híbridas e a sigmoide de controle treinadas juntas, a partir dos mesmos pesos iniciais
        resultados = treinar_paralelo(D, cfg, modos)
    linhas = []
    for i, (modo, res) in enumerate(resultados.items()):
        linhas += _linhas(res, cfg, base, h, s, modo, com_controle=(i == 0))   # controle entra uma vez
    return linhas


def _linhas(res, cfg, base, h, s, modo, com_controle):
    linhas = []
    T, M = cfg.num_epocas_troca, cfg.max_epocas
    hist = res.historico.set_index("epoca")
    redes = [(f"principal_{modo}", res.metricas_principal, "eqm_treino", "eqm_val")]
    if com_controle:
        redes.append(("sigmoide_controle", res.metricas_controle,
                      "eqm_treino_sig_controle", "eqm_val_sig_controle"))
    for rede, met, col_tr, col_val in redes:
        principal = rede != "sigmoide_controle"
        lin = {"base": base, "H": h, "semente": s, "rede": rede,
               "camadas": res.principal.L if principal else res.controle.L,
               "divergiu_epoca": res.epoca_divergiu if principal else None}
        for e in range(T, M + 1, T):
            lin[f"eqm_treino_{e}"] = hist.at[e, col_tr]
            lin[f"eqm_val_{e}"] = hist.at[e, col_val]
        lin.update({k: met[k] for k in ("TP", "TN", "FP", "FN", "acuracia", "sensibilidade",
                                        "especificidade", "precisao", "F1_score")})
        lin["eqm_teste"] = met["eqm"]
        linhas.append(lin)
    return linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="+", default=["breast", "steel"])
    ap.add_argument("--neuronios", nargs="+", type=int, default=[3, 10, 15, 20])
    ap.add_argument("--sementes", type=int, default=50, help="usa as sementes 1..N")
    ap.add_argument("--epocas", type=int, default=Config.max_epocas)
    ap.add_argument("--troca", type=int, default=Config.num_epocas_troca)
    ap.add_argument("--dh", nargs="+", choices=["uniforme", "ablacao"], default=[Config.distribuicao_dh],
                    help="distribuição do erro no Dh; com os dois modos treina as duas híbridas")
    ap.add_argument("--processos", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--pasta", default="resultados_experimentos")
    a = ap.parse_args()

    cfg = {"max_epocas": a.epocas, "num_epocas_troca": a.troca}
    modos = list(dict.fromkeys(a.dh))
    tarefas = [(b, h, s, cfg, modos) for b in a.bases for h in a.neuronios for s in range(1, a.sementes + 1)]
    print(f"{len(tarefas)} treinamentos em {a.processos} processo(s)...")
    linhas = []
    if a.processos > 1:
        with ProcessPoolExecutor(a.processos) as ex:
            for i, r in enumerate(ex.map(um_experimento, tarefas), 1):
                linhas += r
                if i % 20 == 0:
                    print(f"  {i}/{len(tarefas)}")
    else:
        for i, t in enumerate(tarefas, 1):
            linhas += um_experimento(t)
            if i % 20 == 0:
                print(f"  {i}/{len(tarefas)}")

    os.makedirs(a.pasta, exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(a.pasta, "experimentos.csv"), index=False)
    cols = [c for c in df.columns if c.startswith("eqm") or c in
            ("acuracia", "sensibilidade", "especificidade", "precisao", "F1_score")]
    resumo = df.groupby(["base", "H", "rede"])[cols].agg(["mean", "std"])
    resumo.columns = [f"{c}_{s}" for c, s in resumo.columns]
    resumo.to_csv(os.path.join(a.pasta, "resumo.csv"))
    pd.set_option("display.width", 200)
    print(df.groupby(["base", "H", "rede"])[["eqm_teste", "acuracia", "F1_score"]].mean().round(4))
    print(f"\nSalvo em {a.pasta}/")


if __name__ == "__main__":
    main()
