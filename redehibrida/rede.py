"""
A rede neural híbrida sigmoide/polinômio do Carlos.

Estrutura: entrada -> L camadas ocultas (n neurônios cada) -> saída.
    W[c], b[c]   pesos e bias da camada oculta c (c = 0..L-1)
    Wo, bo       pesos e bias da camada de saída

Modo 'sig': todas as camadas ocultas usam a sigmoide (logsig).

Modo 'pol': decomposição do polinômio em camadas (treino_reg.m / saidaRede.m).
    Para a camada c (contando de 1) e raiz = max(1, c-1):
      c < L : Y = sign(net) * |net|^(c/raiz)            (termos isolados)
      c = L : xr = sign(net) * |net|^(1/raiz) ; Y = p(xr) (polinômio completo)
    Com pesos identidade nas camadas inseridas, o xr da última camada é a
    mesma entrada que a camada polinomial tinha antes de inserir a camada.

Backpropagation (como no código original): só a ÚLTIMA camada oculta e a
camada de saída são atualizadas; as camadas anteriores ficam congeladas.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .ativacoes import ativacao_saida, derivada_saida, logsig
from .polinomio import Polinomio


@dataclass
class Cache:
    """Valores da ÚLTIMA camada oculta guardados no forward (usados no backprop e no Dh)."""
    entrada: np.ndarray      # entrada da última camada oculta (n_anterior x amostras)
    net: np.ndarray          # net da última camada oculta
    xr: np.ndarray | None    # entrada do polinômio (modo 'pol')
    raiz: int
    Yh: np.ndarray           # saída da última camada oculta
    net_o: np.ndarray        # net da camada de saída
    Ys: np.ndarray           # saída da rede (1 x amostras)


@dataclass
class Rede:
    W: list
    b: list
    Wo: np.ndarray
    bo: np.ndarray
    modo: str = "sig"                    # 'sig' ou 'pol'
    P: Polinomio | None = None           # polinômio da última camada oculta (modo 'pol')
    eta_h: float = 1e-3
    eta_o: float = 1e-4
    f_saida: str = "L"                   # 'L' linear, 'S' sigmoide, 'U' ReLU
    eps_raiz: float = 1e-3               # evita derivada infinita de |net|^(1/raiz) perto de 0
    historico_camadas: list = field(default_factory=list)

    # ------------------------------------------------------------------ criação
    @staticmethod
    def aleatoria(n_entradas: int, n_h: int, n_saidas: int = 1, semente: int | None = None,
                  rs: np.random.RandomState | None = None, **kw) -> "Rede":
        """Pesos uniformes em [-0,5; 0,5).

        A ordem e o gerador (Mersenne Twister) são os mesmos do MATLAB:
        rng(semente) + rand(...) no MATLAB dá exatamente os mesmos pesos.
        Passe `rs` para continuar usando o mesmo gerador depois (ex.: nas
        camadas aleatórias da rede sigmoide), como o MATLAB faz.
        """
        rs = rs if rs is not None else np.random.RandomState(semente)
        rand = lambda r, c: rs.random_sample(r * c).reshape(c, r).T   # ordem por colunas, como o MATLAB
        W1 = rand(n_h, n_entradas) - 0.5
        b1 = rand(n_h, 1) - 0.5
        Wo = rand(n_saidas, n_h) - 0.5
        bo = rand(n_saidas, 1) - 0.5
        return Rede(W=[W1], b=[b1], Wo=Wo, bo=bo, **kw)

    def copia(self) -> "Rede":
        return copy.deepcopy(self)

    @property
    def L(self) -> int:
        """Número de camadas ocultas."""
        return len(self.W)

    @property
    def n_h(self) -> int:
        return self.W[-1].shape[0]

    # ------------------------------------------------------------------ forward
    def forward(self, X: np.ndarray, modo: str | None = None, P: Polinomio | None = None) -> Cache:
        """X: (amostras x atributos). `modo`/`P` permitem avaliar a mesma rede
        com outra ativação (ex.: os mesmos pesos com sigmoide)."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # rede divergindo
            return self._forward(X, modo or self.modo, P if P is not None else self.P)

    def _forward(self, X, modo, P) -> Cache:
        Yc = X.T
        raiz = 1
        xr = None
        for c in range(1, self.L + 1):
            entrada = Yc
            net = self.W[c - 1] @ Yc + self.b[c - 1]
            raiz = max(raiz, c - 1)
            if modo == "sig":
                Yh = logsig(net)
            elif c < self.L:
                Yh = np.sign(net) * np.abs(net) ** (c / raiz)
            else:
                xr = np.sign(net) * np.abs(net) ** (1 / raiz)
                Yh = P.valor(xr)
            Yc = Yh
        net_o = self.Wo @ Yc + self.bo
        return Cache(entrada, net, xr, raiz, Yc, net_o, ativacao_saida(self.f_saida, net_o))

    def saida(self, X: np.ndarray, **kw) -> np.ndarray:
        return self.forward(X, **kw).Ys.ravel()

    def eqm(self, X: np.ndarray, Y: np.ndarray, **kw) -> float:
        """Erro quadrático médio (o 'RMSE' das planilhas do Carlos é este valor)."""
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.mean((Y - self.saida(X, **kw)) ** 2))

    # ------------------------------------------------------------------ derivada da camada oculta
    def derivada_oculta(self, ca: Cache, modo: str | None = None) -> np.ndarray:
        """d Yh / d net da última camada oculta (exata, pela regra da cadeia)."""
        modo = modo or self.modo
        if modo == "sig":
            return ca.Yh * (1 - ca.Yh)
        df = self.P.derivada(ca.xr)                        # dp/dxr
        if ca.raiz > 1:                                    # dxr/dnet = (1/raiz)|net|^(1/raiz - 1)
            df = df * (1 / ca.raiz) * np.maximum(np.abs(ca.net), self.eps_raiz) ** (1 / ca.raiz - 1)
        return df

    # ------------------------------------------------------------------ backprop
    def passo(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Uma época de backpropagation (lote inteiro, soma dos gradientes como no original).
        Devolve o EQM do forward desta época (antes da atualização)."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._passo(X, Y)

    def _passo(self, X, Y) -> float:
        ca = self.forward(X)
        E = Y[None, :] - ca.Ys                             # (1 x amostras)
        eqm = float(np.mean(E ** 2))
        if not np.isfinite(eqm):
            return eqm
        d_o = E * derivada_saida(self.f_saida, ca.net_o, ca.Ys)   # CORREÇÃO: o original usava 1 para qualquer saída
        dWo = self.eta_o * d_o @ ca.Yh.T
        dbo = self.eta_o * d_o.sum(axis=1, keepdims=True)
        Eh = -self.Wo.T @ d_o
        df = self.derivada_oculta(ca)
        dW = -self.eta_h * (Eh * df) @ ca.entrada.T
        db = -self.eta_h * (Eh * df).sum(axis=1, keepdims=True)
        self.W[-1] = self.W[-1] + dW
        self.b[-1] = self.b[-1] + db
        self.Wo = self.Wo + dWo
        self.bo = self.bo + dbo
        return eqm


def calcular_dh(rede: Rede, X: np.ndarray, Y: np.ndarray, beta: np.ndarray | None = None,
                modo: str | None = None):
    """Valor desejado da última camada oculta:

        Dh_j = Yh_j + beta_j * E / Woh_j        (beta_j = 1/n: distribuição uniforme)

    Ideia (comentário do código original): a saída é Yo = Woh·Yh e o erro E = D - Yo.
    Procura-se Dh com Woh·Dh = D = Yo + E; repartindo o erro igualmente entre os
    n neurônios, cada um recebe E/(n·Woh_j).

    CORREÇÃO: Yh e E vêm de um forward NOVO, com os pesos atuais (o original usava
    valores guardados de épocas anteriores).
    Devolve Dh, o cache do forward e E.
    """
    ca = rede.forward(X, modo=modo)
    E = (Y[None, :] - ca.Ys).ravel()                       # (amostras,)
    n = ca.Yh.shape[0]
    beta = np.full(n, 1.0 / n) if beta is None else np.asarray(beta, float)
    Woh = rede.Wo[0].copy()
    Woh = np.where(np.abs(Woh) < 1e-6, np.copysign(1e-6, Woh), Woh)   # evita dividir por ~0
    Dh = ca.Yh + (beta / Woh)[:, None] * E[None, :]
    return Dh, ca, E


def importancia_ablacao(rede: Rede, X: np.ndarray, Y: np.ndarray, modo: str | None = None,
                        detalhes: bool = False):
    """Importância de cada neurônio da ÚLTIMA camada oculta por ablação (no estado atual da rede).

        EQM_base = EQM da rede como está
        EQM_j    = EQM com Yh_j = 0 só no cálculo da saída
        I_j      = max(EQM_j - EQM_base, 0)
        beta_j   = 0.9 * I_j / soma(I) + 0.1 / n      (uniforme 1/n se soma(I) = 0)

    Devolve (I, beta); com `detalhes=True`, (I, beta, EQM_base, EQM_j).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        ca = rede.forward(X, modo=modo)
        eqm_base = float(np.mean((Y - ca.Ys.ravel()) ** 2))
        net_sem = ca.net_o[0][None, :] - rede.Wo[0][:, None] * ca.Yh   # linha j: saída sem o neurônio j
        eqm_sem = np.mean((Y[None, :] - ativacao_saida(rede.f_saida, net_sem)) ** 2, axis=1)
    n = len(eqm_sem)
    I = np.maximum(eqm_sem - eqm_base, 0.0)
    soma = I.sum()
    beta = 0.9 * I / soma + 0.1 / n if soma > 0 and np.isfinite(soma) else np.full(n, 1.0 / n)
    assert np.isclose(beta.sum(), 1.0)
    return (I, beta, eqm_base, eqm_sem) if detalhes else (I, beta)
