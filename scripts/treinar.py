"""
Treina UMA rede com o fluxo do Carlos e salva os resultados.

Exemplos (rodar na pasta rede_hibrida):
    python scripts/treinar.py --base breast
    python scripts/treinar.py --base steel --neuronios 10 --epocas 1500 --troca 300
    python scripts/treinar.py --arquivo meus_dados.csv --sem-camadas
    python scripts/treinar.py --help          (todas as opções)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from redehibrida import Config, carregar_base, preparar_base, resumo_metricas, treinar  # noqa: E402
from redehibrida.salvar import salvar_resultado  # noqa: E402


def main():
    c = Config()
    ap = argparse.ArgumentParser(description="Rede híbrida sigmoide/polinômio (fluxo do Carlos)")
    ap.add_argument("--base", default="breast", help="breast | breast_carlos | steel")
    ap.add_argument("--arquivo", help="usar um .csv/.arff seu em vez de uma base pronta")
    ap.add_argument("--neuronios", type=int, default=c.n_h)
    ap.add_argument("--epocas", type=int, default=c.max_epocas)
    ap.add_argument("--troca", type=int, default=c.num_epocas_troca, help="T: evento a cada T épocas")
    ap.add_argument("--eta-h", type=float, default=c.eta_h)
    ap.add_argument("--eta-o", type=float, default=c.eta_o)
    ap.add_argument("--eta-h-sig", type=float, default=c.eta_h_sig)
    ap.add_argument("--eta-o-sig", type=float, default=c.eta_o_sig)
    ap.add_argument("--razao-eta-h", type=float, default=c.razao_eta_h)
    ap.add_argument("--max-grau", type=int, default=c.max_grau)
    ap.add_argument("--saida", default=c.f_saida, help="ativação da saída: L, S ou U")
    ap.add_argument("--semente", type=int, default=c.semente)
    ap.add_argument("--sem-camadas", action="store_true", help="não inserir novas camadas ocultas")
    ap.add_argument("--max-camadas", type=int, default=None)
    ap.add_argument("--nao-atualizar-polinomio", action="store_true",
                    help="não refazer o polinômio nos eventos depois do primeiro")
    ap.add_argument("--sem-limite-polinomio", action="store_true",
                    help="não limitar a entrada do polinômio à faixa do ajuste")
    ap.add_argument("--pasta", default=None, help="pasta de saída (padrão: resultados/<base>_H<n>_s<semente>)")
    ap.add_argument("--quieto", action="store_true")
    a = ap.parse_args()

    D = preparar_base(a.arquivo, os.path.splitext(os.path.basename(a.arquivo))[0]) if a.arquivo \
        else carregar_base(a.base)
    print(D.resumo())
    cfg = Config(n_h=a.neuronios, max_epocas=a.epocas, num_epocas_troca=a.troca, eta_h=a.eta_h,
                 eta_o=a.eta_o, eta_h_sig=a.eta_h_sig, eta_o_sig=a.eta_o_sig, razao_eta_h=a.razao_eta_h,
                 max_grau=a.max_grau, f_saida=a.saida, semente=a.semente,
                 atualizar_polinomio=not a.nao_atualizar_polinomio, inserir_camadas=not a.sem_camadas,
                 max_camadas=a.max_camadas, limitar_polinomio=not a.sem_limite_polinomio,
                 verbose=not a.quieto)
    res = treinar(D, cfg)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n===== Eventos =====")
    print(res.tabela.round(5).to_string(index=False))
    print("\n===== Teste (época final) =====")
    print(resumo_metricas(res).round(4).to_string())

    pasta = a.pasta or os.path.join("resultados", f"{D.nome}_H{a.neuronios}_s{a.semente}")
    salvar_resultado(res, pasta, f"{D.nome} - H{a.neuronios} - semente {a.semente}")
    print(f"\nResultados salvos em {pasta}")


if __name__ == "__main__":
    main()
