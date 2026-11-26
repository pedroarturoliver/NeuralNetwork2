"""Gráficos no estilo do app1 do Carlos."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .treino import Resultado

VERMELHO = "#D62728"   # sigmoide
AZUL = "#1F77B4"       # polinômio


def grafico_treinamento(res: Resultado, ax=None, titulo: str | None = None):
    """Erro de treino (cheio) e validação (tracejado) por época.

    Rede principal: vermelho nos trechos com sigmoide, azul nos trechos com polinômio.
    Rede sigmoide de controle: vermelho, a partir da época T.
    """
    h = res.historico
    T = res.config.num_epocas_troca
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5.5))
    ep = h.epoca.to_numpy()
    # trechos contíguos com o mesmo modo
    inicio = 0
    for i in range(1, len(h) + 1):
        if i == len(h) or h.modo.iat[i] != h.modo.iat[inicio]:
            cor = VERMELHO if h.modo.iat[inicio] == "sig" else AZUL
            fim = min(i + 1, len(h))                       # liga ao próximo trecho
            ax.plot(ep[inicio:fim], h.eqm_treino.iloc[inicio:fim], "-", color=cor, lw=2)
            inicio = i
    ax.plot(ep, h.eqm_treino_sig_controle, "-", color=VERMELHO, lw=1.2, alpha=0.75)
    ax.plot(ep, h.eqm_val, "--", color=AZUL, lw=1)
    ax.plot(ep, h.eqm_val_sig_controle, "--", color=VERMELHO, lw=1)
    for ev in res.eventos:
        rot = "Troca das FAs" if ev["k"] == 1 else ("+ camada" if ev.get("acao") == "camada inserida" else "")
        ax.axvline(ev["epoca"], color="k", ls=":", lw=1)
        if rot:
            ax.text(ev["epoca"], 1.0, f" {rot}", transform=ax.get_xaxis_transform(), va="top", fontsize=9)
    leg = [plt.Line2D([], [], color=VERMELHO, lw=2, label="Treino sigmoide"),
           plt.Line2D([], [], color=AZUL, lw=2, label="Treino polinômio"),
           plt.Line2D([], [], color=VERMELHO, ls="--", label="Validação sigmoide"),
           plt.Line2D([], [], color=AZUL, ls="--", label="Validação rede principal")]
    ax.legend(handles=leg, loc="center right")
    ax.set_xlabel("Épocas")
    ax.set_ylabel("Erro Quadrático Médio (EQM)")
    ax.set_title(titulo or "Erro de Treinamento e Validação por Época")
    vals = np.r_[h.eqm_treino.to_numpy(), h.eqm_treino_sig_controle.to_numpy()]
    vals = vals[np.isfinite(vals)]
    ax.set_ylim(0, vals.max() * 1.1)
    ax.grid(True, alpha=0.3)
    return ax


def grafico_polinomio_neuronio(x, Dh, P, j: int, ax=None, yh=None):
    """Nuvem (x, Dh) de um neurônio e o polinômio ajustado a ela."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x[j], Dh[j], s=8, alpha=0.4, label="Dh (alvo de cada amostra)")
    if yh is not None:
        ax.scatter(x[j], yh[j], s=6, alpha=0.4, color=VERMELHO, label="Yh (saída atual)")
    xs = np.linspace(x[j].min(), x[j].max(), 300)
    ys = P.valor(np.tile(xs, (P.n, 1)))[j]
    ax.plot(xs, ys, color="k", lw=2, label=f"polinômio grau {P.grau}")
    ax.set_xlabel("entrada do neurônio (net)")
    ax.set_ylabel("saída")
    ax.set_title(f"Neurônio {j + 1}")
    ax.legend(fontsize=8)
    return ax
