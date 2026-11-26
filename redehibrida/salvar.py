"""Gravação dos resultados de um treinamento."""
from __future__ import annotations

import json
import os

import matplotlib
import numpy as np

from .treino import Resultado, config_como_dict, resumo_metricas


def salvar_resultado(res: Resultado, pasta: str, titulo: str | None = None) -> None:
    """Grava em `pasta`:
        historico.csv   EQM por época (rede principal e sigmoide de controle)
        tabela.csv      1 linha por evento (como a tabela do app)
        metricas.csv    métricas no teste das duas redes
        config.json     hiperparâmetros usados
        rede.npz        pesos e polinômio da rede principal
        grafico.png     curvas de erro
    """
    os.makedirs(pasta, exist_ok=True)
    res.historico.to_csv(os.path.join(pasta, "historico.csv"), index=False)
    res.tabela.to_csv(os.path.join(pasta, "tabela.csv"), index=False)
    resumo_metricas(res).to_csv(os.path.join(pasta, "metricas.csv"))
    with open(os.path.join(pasta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_como_dict(res.config), f, indent=2, ensure_ascii=False)

    r = res.principal
    dados = {f"W{c + 1}": w for c, w in enumerate(r.W)}
    dados.update({f"b{c + 1}": b for c, b in enumerate(r.b)})
    dados.update(Wo=r.Wo, bo=r.bo, modo=r.modo)
    if r.P is not None:
        dados.update(grau=r.P.grau, coeficientes_reais=r.P.coeficientes_reais(),
                     media=r.P.media, desvio=r.P.desvio)
    np.savez(os.path.join(pasta, "rede.npz"), **dados)

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from .graficos import grafico_treinamento
    fig, ax = plt.subplots(figsize=(11, 5.5))
    grafico_treinamento(res, ax, titulo)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "grafico.png"), dpi=150)
    plt.close(fig)
