"""
As duas operações que mudam a rede durante o treinamento:

1. `gerar_polinomio` (ajustarRegressaoParcial.m + escolha do grau):
   calcula o Dh com os pesos atuais, ajusta polinômios de grau 1..max_grau
   e escolhe o grau com menor EQM no conjunto de AJUSTE.

2. `inserir_camada` (bloco "Inserir Nova camada oculta" + geraCoeffsReais.m):
   cria uma nova camada oculta com pesos identidade entre a última oculta e a
   saída, e ajusta um NOVO polinômio ao Dh calculado naquele momento. O grau
   é escolhido na própria inserção (graus 1..max_grau, menor EQM no AJUSTE),
   com o mesmo Dh: não fica fixo no grau da época T.

   CORREÇÕES em relação ao original:
   - o Dh é recalculado com os pesos atuais (o original reaproveitava o erro e
     a saída guardados, e o net da 1ª camada de antes da 1ª inserção);
   - o polinômio é ajustado sobre a entrada que a nova última camada
     realmente recebe (xr), e não sobre o net da 1ª camada.
"""
from __future__ import annotations

import numpy as np

from .polinomio import Polinomio, ajustar_polinomio
from .rede import Rede, calcular_dh


def gerar_polinomio(rede: Rede, X, Y, Xa, Ya, max_grau: int, limitar: bool = True,
                    beta=None) -> tuple[Polinomio, int, np.ndarray]:
    """Ajusta polinômios de grau 1..max_grau para a ÚLTIMA camada oculta e devolve
    (polinômio escolhido, grau escolhido, EQM no ajuste de cada grau).

    O Dh é calculado no modo atual da rede (sigmoide ou polinômio), como no original.
    A entrada do polinômio é a mesma que a última camada recebe (net, ou xr com
    várias camadas).
    """
    Dh, ca, _ = calcular_dh(rede, X, Y, beta=beta)
    x = ca.xr if ca.xr is not None else ca.net
    erros = np.full(max_grau, np.inf)
    polis = []
    for g in range(1, max_grau + 1):
        P = ajustar_polinomio(x, Dh, g, limitar)
        polis.append(P)
        erros[g - 1] = rede.eqm(Xa, Ya, modo="pol", P=P)
    g = int(np.nanargmin(erros)) + 1
    return polis[g - 1], g, erros


def inserir_camada(rede: Rede, X, Y, grau: int | None = None, razao_eta_h: float = 10.0,
                   escalar_coeficientes: bool = True, limitar: bool = True, beta=None,
                   Xa=None, Ya=None, max_grau: int = 5) -> dict:
    """Insere uma camada oculta na rede polinomial (altera `rede`). Devolve um resumo.

    O Dh é calculado UMA vez. Com `grau=None`, o grau do novo polinômio é escolhido nesta
    inserção: graus 1..max_grau ajustados ao mesmo Dh, fica o de menor EQM no AJUSTE (Xa, Ya).
    Com `grau` dado, usa esse grau.
    """
    erro_antes = rede.eqm(X, Y)
    Dh, ca, _ = calcular_dh(rede, X, Y, beta=beta)
    x = ca.xr if ca.xr is not None else ca.net              # entrada que a nova última camada vai receber
    n = rede.n_h
    rede.W.append(np.eye(n))
    rede.b.append(np.zeros((n, 1)))
    rede.modo = "pol"
    erros = None
    if grau is None:
        if Xa is None or Ya is None:
            raise ValueError("para escolher o grau na inserção, passe Xa e Ya (conjunto de ajuste)")
        erros = np.full(max_grau, np.inf)
        polis = []
        for g in range(1, max_grau + 1):
            rede.P = ajustar_polinomio(x, Dh, g, limitar)
            polis.append(rede.P)
            erros[g - 1] = rede.eqm(Xa, Ya, modo="pol")
        erros = np.where(np.isfinite(erros), erros, np.inf)
        grau = int(np.argmin(erros)) + 1
        rede.P = polis[grau - 1]
    else:
        rede.P = ajustar_polinomio(x, Dh, grau, limitar)

    a = 1.0
    if escalar_coeficientes:                                # como no original: coef > 1 -> divide,
        a = max(np.max(np.abs(c)) for c in rede.P.coefs)    # e multiplica Woh para a saída não mudar
        if a > 1:
            rede.P.escalar(a)
            rede.Wo = rede.Wo * a
        else:
            a = 1.0
    rede.eta_h = rede.eta_h / (razao_eta_h * 10 ** (rede.L - 1))
    info = {"camadas": rede.L, "erro_antes": erro_antes, "erro_depois": rede.eqm(X, Y),
            "rmse_polinomio": float(np.mean(rede.P.rmse)), "escala": a, "eta_h": rede.eta_h, "grau": grau}
    if erros is not None:
        info["erros_ajuste_por_grau"] = erros.tolist()
    return info


def inserir_camada_sigmoide(rede: Rede, rs: np.random.RandomState) -> None:
    """Na rede sigmoide de controle, a nova camada recebe pesos aleatórios (como no original)."""
    n = rede.n_h
    rede.W.append(rs.random_sample((n, n)) - 0.5)
    rede.b.append(rs.random_sample((n, 1)) - 0.5)
