"""
Função de ativação polinomial: um polinômio por neurônio da camada oculta.

Para cada neurônio j, ajusta-se por mínimos quadrados um polinômio p_j que
leva a entrada do neurônio (x) no valor desejado Dh_j:

    p_j(x) ≈ Dh_j        usando TODAS as amostras de treino ao mesmo tempo

Como no polyfit do MATLAB com 'mu', a entrada é normalizada antes do ajuste:
    xn = (x - média) / desvio          (desvio com N-1, como o MATLAB)
e o polinômio é guardado nesse espaço normalizado.

CORREÇÃO em relação ao código original:
  A derivada em relação a x é  p'(xn) / desvio  (regra da cadeia).
  O CauculaDerivadaRegressao.m usava só p'(xn), sem dividir pelo desvio.

Opcional (padrão ligado): limitar x à faixa vista no ajuste. Fora dessa faixa
um polinômio de grau alto explode (grau 5 cresce como x^5); limitado, ele
fica constante fora da faixa e a derivada lá é 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Polinomio:
    grau: int
    coefs: list = field(default_factory=list)     # coefs[j]: coeficientes (maior grau primeiro), espaço normalizado
    media: np.ndarray = None
    desvio: np.ndarray = None
    xmin: np.ndarray = None
    xmax: np.ndarray = None
    rmse: np.ndarray = None                       # erro do ajuste de cada neurônio
    limitar: bool = True

    @property
    def n(self) -> int:
        return len(self.coefs)

    def _x(self, x):
        """x: (neurônios x amostras). Devolve x limitado e a máscara 'dentro da faixa'."""
        if not self.limitar:
            return x, np.ones_like(x, dtype=bool)
        dentro = (x >= self.xmin[:, None]) & (x <= self.xmax[:, None])
        return np.clip(x, self.xmin[:, None], self.xmax[:, None]), dentro

    def valor(self, x: np.ndarray) -> np.ndarray:
        x, _ = self._x(x)
        out = np.empty_like(x, dtype=float)
        for j in range(self.n):
            xn = (x[j] - self.media[j]) / self.desvio[j]
            out[j] = np.polyval(self.coefs[j], xn)
        return out

    def derivada(self, x: np.ndarray) -> np.ndarray:
        """d p_j / d x  (correta: divide pelo desvio)."""
        xc, dentro = self._x(x)
        out = np.empty_like(xc, dtype=float)
        for j in range(self.n):
            xn = (xc[j] - self.media[j]) / self.desvio[j]
            out[j] = np.polyval(np.polyder(self.coefs[j]), xn) / self.desvio[j]
        return out * dentro

    def escalar(self, a: float) -> None:
        """Divide todos os coeficientes por a (a saída do polinômio fica a vezes menor)."""
        self.coefs = [c / a for c in self.coefs]

    def coeficientes_reais(self) -> np.ndarray:
        """Coeficientes em x (sem normalização), como o geraCoeffsReais.m: (neurônios x grau+1)."""
        out = np.zeros((self.n, self.grau + 1))
        for j in range(self.n):
            base = np.array([1 / self.desvio[j], -self.media[j] / self.desvio[j]])   # (x - m)/s
            termo, c = np.array([1.0]), np.zeros(self.grau + 1)
            p = self.coefs[j]
            for k in range(self.grau + 1):                 # p[grau-k] multiplica xn^k
                t = p[self.grau - k] * termo
                c[len(c) - len(t):] += t
                termo = np.convolve(termo, base)
            out[j] = c
        return out


def ajustar_polinomio(x: np.ndarray, Dh: np.ndarray, grau: int, limitar: bool = True) -> Polinomio:
    """Ajusta um polinômio de grau `grau` por neurônio: p_j(x[j]) ≈ Dh[j].

    x, Dh: (neurônios x amostras)
    """
    n = x.shape[0]
    media = x.mean(axis=1)
    desvio = x.std(axis=1, ddof=1)
    desvio = np.where(desvio < np.finfo(float).eps, 1.0, desvio)   # neurônio com entrada constante
    coefs, rmse = [], np.zeros(n)
    for j in range(n):
        xn = (x[j] - media[j]) / desvio[j]
        p = np.polyfit(xn, Dh[j], grau)
        coefs.append(p)
        rmse[j] = np.sqrt(np.mean((Dh[j] - np.polyval(p, xn)) ** 2))
    return Polinomio(grau=grau, coefs=coefs, media=media, desvio=desvio,
                     xmin=x.min(axis=1), xmax=x.max(axis=1), rmse=rmse, limitar=limitar)
