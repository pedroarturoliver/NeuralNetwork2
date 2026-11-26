"""
Leitura e preparação dos dados.

Cada base é dividida em 4 conjuntos, como no CriaDataset.m do Carlos:
    75% para treino  -> desse pedaço, 10% vira VALIDAÇÃO e 10% vira AJUSTE
    25% para TESTE
e normalizada por min-max usando SÓ os valores do treino.

Duas formas de obter os dados:

1. `carregar_base(nome)`: divisões prontas, geradas no MATLAB (idênticas às
   usadas nos experimentos do TCC). Use estas para comparar com o MATLAB.
       "breast"         -> rng(5), como nos seus experimentos
       "breast_carlos"  -> rng(42), a divisão do CriaDataset.m atual do Carlos
       "steel"          -> rng(5), sem as colunas V28..V33

2. `preparar_base(arquivo, ...)`: lê um .csv ou .arff e divide em Python.
   A divisão é a mesma receita, mas o sorteio do numpy NÃO é igual ao
   randperm do MATLAB, então as amostras de cada conjunto serão outras.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.io as sio

PASTA_DADOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dados")

BASES_PRONTAS = {
    "breast": "breast_split_rng5.mat",
    "breast_carlos": "breast_split_carlos_rng42.mat",
    "steel": "steel_split_rng5_sem_V28-V33.mat",
}


@dataclass
class Dados:
    """Os 4 conjuntos. X: (amostras x atributos). Y: vetor (amostras,) com 0/1."""
    nome: str
    X: np.ndarray
    Y: np.ndarray
    Xv: np.ndarray
    Yv: np.ndarray
    Xa: np.ndarray
    Ya: np.ndarray
    Xt: np.ndarray
    Yt: np.ndarray

    def resumo(self) -> str:
        return (f"[{self.nome}] {self.X.shape[1]} atributos | treino {len(self.Y)}, "
                f"validação {len(self.Yv)}, ajuste {len(self.Ya)}, teste {len(self.Yt)} | "
                f"positivos no treino {100 * self.Y.mean():.1f}%")


def carregar_base(nome: str) -> Dados:
    """Carrega uma divisão pronta (gerada no MATLAB)."""
    if nome not in BASES_PRONTAS:
        raise ValueError(f"Base desconhecida: {nome}. Opções: {list(BASES_PRONTAS)}")
    m = sio.loadmat(os.path.join(PASTA_DADOS, BASES_PRONTAS[nome]))
    v = lambda k: np.asarray(m[k], dtype=float)
    return Dados(nome, v("XTreino"), v("YTreino").ravel(), v("XValidacao"), v("YValidacao").ravel(),
                 v("XAjus"), v("YAjus").ravel(), v("XTeste"), v("YTeste").ravel())


def _ler_arquivo(caminho: str):
    """Lê .csv (com ou sem cabeçalho) ou .arff. Última coluna = classe (texto)."""
    ext = os.path.splitext(caminho)[1].lower()
    if ext == ".arff":
        nomes, linhas, em_dados = [], [], False
        with open(caminho, encoding="utf-8", errors="replace") as f:
            for l in f:
                l = l.strip()
                if not l or l.startswith("%"):
                    continue
                if em_dados:
                    linhas.append([c.strip().strip("'\"") for c in l.split(",")])
                elif l.lower().startswith("@attribute"):
                    nomes.append(l.split()[1].strip("'\""))
                elif l.lower().startswith("@data"):
                    em_dados = True
        X = np.array([[float(c) for c in r[:-1]] for r in linhas])
        rot = np.array([r[-1] for r in linhas])
        return X, rot, nomes[:-1]
    import pandas as pd
    df = pd.read_csv(caminho, header=None)
    if not all(_num(v) for v in df.iloc[0, :-1]):     # 1ª linha com texto = cabeçalho
        df = pd.read_csv(caminho)
    nomes = [str(c) for c in df.columns[:-1]]
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    rot = df.iloc[:, -1].astype(str).str.strip().to_numpy()
    return X, rot, nomes


def preparar_base(caminho: str, nome: str = "base", semente: int = 5,
                  remover_indicadores_steel: bool = True) -> Dados:
    """Lê um arquivo e divide/normaliza como o CriaDataset.m (sorteio do numpy).

    Para o Steel-Plates-Fault (OpenML 1504), a classe positiva é Other_Faults
    e, por padrão, as colunas V28..V33 (as outras 6 falhas) são removidas,
    porque entregam a resposta.
    """
    X, rot, nomes = _ler_arquivo(caminho)
    classes = sorted(set(rot), key=lambda c: (float(c) if _num(c) else np.inf, c))
    if len(classes) != 2:
        raise ValueError(f"A base precisa ter 2 classes (tem {len(classes)}).")
    ind = [i for i, n in enumerate(nomes) if n.upper() in {f"V{k}" for k in range(28, 34)}]
    if len(ind) == 6:                                  # Steel-Plates-Fault
        soma = X[:, ind].sum(axis=1)
        frac0 = [np.mean(soma[rot == c] == 0) for c in classes]
        positiva = classes[int(np.argmax(frac0))]      # Other_Faults: os 6 indicadores = 0
        if remover_indicadores_steel:
            X = np.delete(X, ind, axis=1)
    else:
        positiva = classes[1]                          # ex.: 0/1 -> 1 ; 2/4 -> 4
    y = (rot == positiva).astype(float)
    ok = np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]

    rng = np.random.RandomState(semente)
    idx = rng.permutation(len(y))
    n_tr = round(0.75 * len(y))
    tr, te = idx[:n_tr], idx[n_tr:]
    n_val = round(0.10 * n_tr)
    n_aj = round(0.10 * n_tr)
    n_real = n_tr - n_val - n_aj
    i_tr, i_va, i_aj = tr[:n_real], tr[n_real:n_real + n_val], tr[n_real + n_val:]

    mn, mx = X[i_tr].min(axis=0), X[i_tr].max(axis=0)
    den = np.maximum(mx - mn, np.finfo(float).eps)
    nz = lambda A: (A - mn) / den
    return Dados(nome, nz(X[i_tr]), y[i_tr], nz(X[i_va]), y[i_va], nz(X[i_aj]), y[i_aj], nz(X[te]), y[te])


def _num(s) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
