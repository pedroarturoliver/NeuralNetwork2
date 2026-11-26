"""Métricas de classificação binária (classe positiva = 1), como no avaliarRedeNeural.m."""
from __future__ import annotations

import numpy as np


def classificar(saida: np.ndarray) -> np.ndarray:
    """Arredonda a saída da rede para 0/1. Saída NaN/infinita (rede divergiu) vira 0."""
    s = np.where(np.isfinite(saida), saida, 0.0)
    return np.clip(np.round(s), 0, 1)


def metricas(Y: np.ndarray, saida: np.ndarray) -> dict:
    """TP, TN, FP, FN e as métricas derivadas (entre 0 e 1; acurácia em %)."""
    p = classificar(saida)
    Y = np.asarray(Y).ravel()
    TP = int(np.sum((p == 1) & (Y == 1)))
    TN = int(np.sum((p == 0) & (Y == 0)))
    FP = int(np.sum((p == 1) & (Y == 0)))
    FN = int(np.sum((p == 0) & (Y == 1)))
    div = lambda a, b: a / b if b else 0.0
    sens = div(TP, TP + FN)
    esp = div(TN, TN + FP)
    prec = div(TP, TP + FP)
    return {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "acuracia": 100 * (TP + TN) / len(Y),
        "sensibilidade": sens,
        "especificidade": esp,
        "precisao": prec,
        "F1_score": div(2 * prec * sens, prec + sens),
        "eqm": _eqm(Y, saida),
    }


def _eqm(Y, saida) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.mean((Y - saida) ** 2))


def matriz_confusao(m: dict) -> np.ndarray:
    """[[TN, FP], [FN, TP]]  (linhas = real 0/1, colunas = previsto 0/1)."""
    return np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
