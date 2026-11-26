"""Funções de ativação (ativacao.m) e suas derivadas."""
import numpy as np
from scipy.special import expit


def logsig(x: np.ndarray) -> np.ndarray:
    """Sigmoide logística 1 / (1 + e^-x) (logsig do MATLAB), estável numericamente."""
    return expit(x)


def ativacao_saida(tipo: str, net_o: np.ndarray) -> np.ndarray:
    tipo = tipo.upper()
    if tipo == "L":
        return net_o
    if tipo == "S":
        return logsig(net_o)
    if tipo == "U":
        return np.maximum(0, net_o)
    raise ValueError('Tipo de ativação inválido. Use "L", "S" ou "U".')


def derivada_saida(tipo: str, net_o: np.ndarray, Ys: np.ndarray) -> np.ndarray:
    tipo = tipo.upper()
    if tipo == "L":
        return np.ones_like(net_o)
    if tipo == "S":
        return Ys * (1 - Ys)
    if tipo == "U":
        return (net_o > 0).astype(float)
    raise ValueError('Tipo de ativação inválido. Use "L", "S" ou "U".')
