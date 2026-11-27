"""Testes básicos. Rodar na pasta rede_hibrida:  python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from redehibrida import (Config, Rede, ajustar_polinomio, calcular_dh, carregar_base,  # noqa: E402
                         gerar_polinomio, importancia_ablacao, inserir_camada, metricas,
                         preparar_base, treinar, treinar_paralelo)
from redehibrida.dados import PASTA_DADOS  # noqa: E402


@pytest.fixture(scope="module")
def breast():
    return carregar_base("breast")


def _rede_polinomial(D, sem_limite=False):
    r = Rede.aleatoria(D.X.shape[1], 8, semente=3)
    for _ in range(100):
        r.passo(D.X, D.Y)
    P, g, _ = gerar_polinomio(r, D.X, D.Y, D.Xa, D.Ya, 4, limitar=not sem_limite)
    r.P, r.modo = P, "pol"
    return r, g


def _derivada_numerica(r, D, h=1e-7):
    ca = r.forward(D.X)
    r2 = r.copia()
    r2.b[-1] = r2.b[-1] + h
    return ca, (r2.forward(D.X).Yh - ca.Yh) / h


def test_bases_prontas():
    for nome, (ntr, natr) in {"breast": (410, 9), "breast_carlos": (410, 9), "steel": (1164, 27)}.items():
        D = carregar_base(nome)
        assert D.X.shape == (ntr, natr)
        assert set(np.unique(D.Y)) == {0.0, 1.0}
        assert D.X.min() >= -1e-12 and D.X.max() <= 1 + 1e-12      # treino normalizado em [0, 1]


def test_preparar_base_steel_remove_indicadores():
    D = preparar_base(os.path.join(PASTA_DADOS, "steel-plates-fault.arff"), "steel")
    assert D.X.shape[1] == 27
    assert len(D.Y) + len(D.Yv) + len(D.Ya) + len(D.Yt) == 1941
    D2 = preparar_base(os.path.join(PASTA_DADOS, "bcwn_cleaned.csv"), "breast")
    assert len(D2.Y) + len(D2.Yv) + len(D2.Ya) + len(D2.Yt) == 683


def test_pesos_iguais_ao_matlab():
    # rng(1); rand(2,3) no MATLAB = [0.4170 0.0001 0.1468 ; 0.7203 0.3023 0.0923]
    r = Rede.aleatoria(3, 2, semente=1)
    esperado = np.array([[0.4170, 0.0001, 0.1468], [0.7203, 0.3023, 0.0923]]) - 0.5
    assert np.allclose(r.W[0], esperado, atol=1e-4)


def test_ajuste_polinomio_recupera_curva():
    x = np.linspace(-2, 3, 200)[None, :]
    y = 0.5 * x ** 3 - x + 2
    P = ajustar_polinomio(x, y, 3, limitar=False)
    assert np.allclose(P.valor(x), y, atol=1e-8)
    assert np.allclose(P.derivada(x), 1.5 * x ** 2 - 1, atol=1e-6)
    real = P.coeficientes_reais()[0]
    assert np.allclose(real, [0.5, 0, -1, 2], atol=1e-8)


def test_derivada_exata_uma_camada(breast):
    r, _ = _rede_polinomial(breast, sem_limite=True)
    ca, num = _derivada_numerica(r, breast)
    assert np.max(np.abs(num - r.derivada_oculta(ca))) / np.max(np.abs(num)) < 1e-4


@pytest.mark.parametrize("insercoes", [1, 2, 3])
def test_derivada_exata_varias_camadas(breast, insercoes):
    r, g = _rede_polinomial(breast, sem_limite=True)
    for _ in range(insercoes):
        inserir_camada(r, breast.X, breast.Y, g, limitar=False)
    ca, num = _derivada_numerica(r, breast)
    m = np.abs(ca.net) > 1e-2                        # longe do ponto em que |net|^(1/raiz) não é derivável
    rel = np.abs(num - r.derivada_oculta(ca))[m] / (np.abs(num[m]) + 1e-8)
    assert np.median(rel) < 1e-4


def test_insercao_mantem_entrada_do_polinomio(breast):
    r, g = _rede_polinomial(breast)
    for _ in range(3):
        xr = r.forward(breast.X).xr
        info = inserir_camada(r, breast.X, breast.Y, g)
        assert np.allclose(r.forward(breast.X).xr, xr)
        assert info["erro_depois"] <= info["erro_antes"] * 1.05


def test_dh_formula(breast):
    r = Rede.aleatoria(breast.X.shape[1], 5, semente=2)
    Dh, ca, E = calcular_dh(r, breast.X, breast.Y)
    esperado = ca.Yh + E[None, :] / (5 * r.Wo[0][:, None])
    assert np.allclose(Dh, esperado)
    # Woh·(Dh - Yh) = E  (a correção reparte exatamente o erro)
    assert np.allclose(r.Wo[0] @ (Dh - ca.Yh), E)


def _rede_sigmoide(D, n=8):
    r = Rede.aleatoria(D.X.shape[1], n, semente=3)
    for _ in range(100):
        r.passo(D.X, D.Y)
    return r


@pytest.mark.parametrize("camadas", [0, 1, 2])
def test_ablacao_beta(breast, camadas):
    """Sigmoide (camadas=0) e polinômio com 1, 2 e 3 camadas."""
    r = _rede_sigmoide(breast)
    if camadas:
        r, g = _rede_polinomial(breast)
        for _ in range(camadas - 1):
            inserir_camada(r, breast.X, breast.Y, g)
    I, beta = importancia_ablacao(r, breast.X, breast.Y)
    n = r.n_h
    assert np.all(I >= 0)
    assert beta.sum() == pytest.approx(1.0)
    assert np.all(beta >= 0.1 / n - 1e-12)


def test_dh_formula_ablacao(breast):
    r = _rede_sigmoide(breast)
    _, beta = importancia_ablacao(r, breast.X, breast.Y)
    Dh, ca, E = calcular_dh(r, breast.X, breast.Y, beta=beta)
    assert np.allclose(r.Wo[0] @ (Dh - ca.Yh), E)


def test_ablacao_neuronio_sem_peso(breast):
    r = _rede_sigmoide(breast)
    r.Wo[0, 2] = 0.0
    I, beta = importancia_ablacao(r, breast.X, breast.Y)
    assert I[2] == 0.0
    assert beta[2] == pytest.approx(0.1 / r.n_h)


@pytest.mark.parametrize("modo", ["uniforme", "ablacao"])
def test_log_dh_fluxo_curto(breast, modo):
    cfg = Config(n_h=6, max_epocas=400, num_epocas_troca=100, distribuicao_dh=modo, verbose=False)
    log = treinar(breast, cfg).log_dh
    assert (log.groupby(["epoca", "evento"]).size() == 6).all()
    assert sorted(log.epoca.unique()) == [100, 200, 300]
    assert list(log.groupby("epoca").evento.unique().map(list)) == [["troca"], ["insercao"], ["insercao"]]   # Dh 1x por evento
    assert log.groupby(["epoca", "evento"]).beta.sum().round(10).eq(1).all()
    if modo == "uniforme":
        assert log.importancia.isna().all() and np.allclose(log.beta, 1 / 6)


def test_treino_paralelo_independente(breast):
    """As 3 redes partem dos mesmos pesos e não interferem: cada híbrida treinada junto
    dá os mesmos números que treinada sozinha."""
    cfg = Config(n_h=6, max_epocas=400, num_epocas_troca=100, verbose=False)
    par = treinar_paralelo(breast, cfg)
    assert list(par) == ["uniforme", "ablacao"]
    assert par["uniforme"].controle is par["ablacao"].controle
    for modo, res in par.items():
        so = treinar(breast, Config(**{**cfg.__dict__, "distribuicao_dh": modo}))
        assert np.allclose(res.historico.eqm_treino, so.historico.eqm_treino, equal_nan=True)
        assert res.metricas_principal == so.metricas_principal
    h = par["uniforme"].historico
    assert h.eqm_treino_sig_controle.notna().all()                 # controle treina desde a época 1
    assert h.eqm_treino_sig_controle.iloc[0] == pytest.approx(h.eqm_treino.iloc[0])   # mesmos pesos iniciais
    assert par["uniforme"].controle.L == 3


def test_metricas():
    m = metricas(np.array([1, 1, 0, 0, 1]), np.array([0.9, 0.2, 0.1, 0.7, np.nan]))
    assert (m["TP"], m["TN"], m["FP"], m["FN"]) == (1, 1, 1, 2)
    m2 = metricas(np.array([1, 0]), np.array([np.inf, -np.inf]))        # rede que divergiu
    assert (m2["TP"], m2["TN"], m2["FP"], m2["FN"]) == (0, 1, 0, 1)
    assert m["sensibilidade"] == pytest.approx(1 / 3)
    assert m["especificidade"] == pytest.approx(1 / 2)
    assert m["acuracia"] == pytest.approx(40.0)


def test_fluxo_completo_curto(breast):
    res = treinar(breast, Config(max_epocas=400, num_epocas_troca=100, verbose=False))
    assert list(res.tabela["Época"]) == [100, 200, 300]
    assert list(res.tabela["Nº_Ocultas"]) == [1, 2, 3]
    assert res.historico.eqm_treino.notna().all()
    assert res.principal.L == 3 and res.controle.L == 3
    assert res.metricas_principal["acuracia"] > 85


def test_fase_sigmoide_igual_ao_matlab():
    """Mesmos dados + mesma semente: a fase sigmoide tem que dar os MESMOS números do MATLAB.

    Valores do log do MATLAB 'rng(1) Ablacao.txt' (n_h = 15, eta_h = 1e-3, eta_o = 1e-4),
    gerado com o arquivo tests/dados_matlab/breast_log_matlab.mat.
    """
    import scipy.io as sio
    from redehibrida.dados import Dados
    m = sio.loadmat(os.path.join(os.path.dirname(__file__), "dados_matlab", "breast_log_matlab.mat"))
    v = lambda k: np.asarray(m[k], float)
    D = Dados("log", v("XTreino"), v("YTreino").ravel(), v("XValidacao"), v("YValidacao").ravel(),
              v("XAjus"), v("YAjus").ravel(), v("XTeste"), v("YTeste").ravel())
    r = Rede.aleatoria(D.X.shape[1], 15, semente=1)
    eqm = [r.passo(D.X, D.Y) for _ in range(15)]
    assert eqm[0] == pytest.approx(0.645457, abs=5e-7)
    assert eqm[14] == pytest.approx(0.125304, abs=5e-7)
