"""
O fluxo de treinamento do Carlos (treinarRedeMultiCamadas.m), sem a interface.

REDE PRINCIPAL
  Épocas 1..T            sigmoide.
  Fim da época T         (T = num_epocas_troca)
                         - Dh com os pesos atuais -> polinômios de grau 1..max_grau
                         - grau escolhido pelo menor EQM no conjunto de AJUSTE
                         - decisão: os MESMOS pesos com sigmoide x com polinômio,
                           comparados no ajuste; a ativação com menor erro passa a
                           ser usada nas próximas T épocas.
  Fim de 2T, 3T, ...     (as perguntas do app viram opções da Config)
                         - se `atualizar_polinomio`: refaz polinômio e grau (só com 1 camada)
                         - se `inserir_camadas`: insere uma camada oculta (polinômio
                           decomposto em camadas); a partir daí a rede é sempre polinomial
                         - nova decisão sigmoide x polinômio (só com 1 camada)

REDE SIGMOIDE DE CONTROLE
  Na época T copia a rede principal e continua só com sigmoide (taxas *_sig).
  A cada camada inserida na principal, ela também ganha uma camada (pesos aleatórios).

Não há evento na última época (não haveria épocas para treinar depois dele).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .dados import Dados
from .metricas import metricas
from .operacoes import gerar_polinomio, inserir_camada, inserir_camada_sigmoide
from .rede import Rede


@dataclass
class Config:
    """Hiperparâmetros (padrões = valores padrão do app1 do Carlos)."""
    n_h: int = 15                      # neurônios por camada oculta
    max_epocas: int = 1500
    num_epocas_troca: int = 300        # T: a cada T épocas acontece um evento
    eta_h: float = 1e-3                # taxa da camada oculta (rede principal)
    eta_o: float = 1e-4                # taxa da camada de saída (rede principal)
    eta_h_sig: float = 1e-3            # taxas da rede sigmoide de controle
    eta_o_sig: float = 1e-4
    razao_eta_h: float = 10.0          # eta_h = eta_h / (razao * 10^(L-1)) a cada nova camada
    max_grau: int = 5
    f_saida: str = "L"                 # 'L' linear, 'S' sigmoide, 'U' ReLU
    semente: int = 5                   # pesos iniciais (igual ao rng(semente) do MATLAB)

    # Respostas às perguntas que o app fazia durante o treino
    atualizar_polinomio: bool = True   # "Atualizar o grau e os coeficientes do Polinômio?" (antes de inserir camadas)
    inserir_camadas: bool = True       # "Inserir nova camada oculta decompondo os coeficientes?" (a partir de 2T)
    max_camadas: int | None = None     # limite de camadas ocultas (None = sem limite)

    escalar_coeficientes: bool = True  # coef > 1: divide e multiplica Woh (como o original)
    limitar_polinomio: bool = True     # entrada do polinômio limitada à faixa do ajuste
    eps_raiz: float = 1e-3
    verbose: bool = True


@dataclass
class Resultado:
    config: Config
    principal: Rede
    controle: Rede | None
    historico: pd.DataFrame            # 1 linha por época
    tabela: pd.DataFrame               # 1 linha por evento (a UITable do app)
    eventos: list = field(default_factory=list)
    metricas_principal: dict = field(default_factory=dict)
    metricas_controle: dict = field(default_factory=dict)
    epoca_divergiu: int | None = None


def treinar(D: Dados, cfg: Config | None = None) -> Resultado:
    cfg = cfg or Config()
    T, M = cfg.num_epocas_troca, cfg.max_epocas
    rs = np.random.RandomState(cfg.semente)
    rede = Rede.aleatoria(D.X.shape[1], cfg.n_h, 1, rs=rs, eta_h=cfg.eta_h, eta_o=cfg.eta_o,
                          f_saida=cfg.f_saida, eps_raiz=cfg.eps_raiz)
    controle: Rede | None = None
    grau = None
    bloqueado = False                   # depois da 1ª inserção o polinômio não é mais refeito
    divergiu = None
    hist, tabela, eventos = [], [], []

    def log(*a):
        if cfg.verbose:
            print(*a)

    for epoca in range(1, M + 1):
        modo_epoca = rede.modo
        # ---------------- rede principal ----------------
        if divergiu is None:
            eqm_tr = rede.passo(D.X, D.Y)
            if not np.isfinite(eqm_tr):
                divergiu = epoca
                log(f"! rede principal divergiu (NaN/Inf) na época {epoca}")
        else:
            eqm_tr = np.nan
        eqm_val = rede.eqm(D.Xv, D.Yv) if divergiu is None else np.nan

        # ---------------- rede sigmoide de controle ----------------
        if epoca == T:
            controle = rede.copia()
            controle.modo, controle.P = "sig", None
            controle.eta_h, controle.eta_o = cfg.eta_h_sig, cfg.eta_o_sig
        tr_c = val_c = np.nan
        if controle is not None:
            tr_c = controle.passo(D.X, D.Y)
            val_c = controle.eqm(D.Xv, D.Yv)

        hist.append({"epoca": epoca, "modo": modo_epoca, "camadas": rede.L, "eqm_treino": eqm_tr,
                     "eqm_val": eqm_val, "eqm_treino_sig_controle": tr_c, "eqm_val_sig_controle": val_c})
        if cfg.verbose and epoca % 100 == 0:
            print(f"Época {epoca}/{M} | {modo_epoca} | camadas {rede.L} | EQM treino {eqm_tr:.6f} | "
                  f"val {eqm_val:.6f} | sigmoide controle: treino {tr_c:.6f} val {val_c:.6f}")

        # ---------------- evento a cada T épocas ----------------
        if epoca % T != 0 or epoca >= M or divergiu is not None:
            continue
        k = epoca // T
        ev = {"epoca": epoca, "k": k}

        # Erro no AJUSTE dos mesmos pesos com sigmoide (critério de troca do original)
        ajuste_sig = rede.eqm(D.Xa, D.Ya, modo="sig") if rede.L == 1 else np.nan

        if rede.L == 1 and not bloqueado and (k == 1 or cfg.atualizar_polinomio):
            P, grau, erros = gerar_polinomio(rede, D.X, D.Y, D.Xa, D.Ya, cfg.max_grau, cfg.limitar_polinomio)
            rede.P = P
            ev.update(acao="polinômio gerado", erros_ajuste_por_grau=erros.tolist())
            log(f"\n=== Época {epoca}: polinômio gerado | EQM no ajuste por grau: "
                + ", ".join(f"g{g + 1}={e:.5f}" for g, e in enumerate(erros)) + f" -> grau {grau}")

        if k >= 2 and cfg.inserir_camadas and (cfg.max_camadas is None or rede.L < cfg.max_camadas):
            info = inserir_camada(rede, D.X, D.Y, grau, cfg.razao_eta_h, cfg.escalar_coeficientes,
                                  cfg.limitar_polinomio)
            if controle is not None:
                inserir_camada_sigmoide(controle, rs)
            bloqueado = True
            ev.update(acao="camada inserida", **info)
            log(f"\n=== Época {epoca}: nova camada oculta -> {rede.L} camadas | EQM treino "
                f"{info['erro_antes']:.6f} -> {info['erro_depois']:.6f} | novo eta_h {info['eta_h']:.1e}")

        ajuste_pol = rede.eqm(D.Xa, D.Ya, modo="pol") if rede.P is not None else np.nan
        if rede.L > 1:
            rede.modo = "pol"
        else:
            rede.modo = "pol" if ajuste_pol < ajuste_sig else "sig"
        ev.update(ajuste_sig=ajuste_sig, ajuste_pol=ajuste_pol, modo=rede.modo, grau=grau, camadas=rede.L)
        eventos.append(ev)

        linha = {
            "Época": epoca,
            "EQM_Treino_Sig": tr_c,                       # rede sigmoide de controle
            "EQM_Treino_Pol": rede.eqm(D.X, D.Y),         # rede principal logo após o evento
            "EQM_Val_Sig": val_c,
            "EQM_Val_Pol": rede.eqm(D.Xv, D.Yv),
            "EQM_Ajust_Sig": ajuste_sig,
            "EQM_Ajust_Pol": ajuste_pol,
            "FA_Atual": "polinômio" if rede.modo == "pol" else "sigmoide",
            "Melhor_Grau": grau,
            "Nº_Ocultas": rede.L,
        }
        tabela.append(linha)
        log(f"    ajuste: sigmoide {ajuste_sig:.6f} x polinômio {ajuste_pol:.6f} -> "
            f"FA para as próximas {T} épocas: {linha['FA_Atual']}")

    res = Resultado(cfg, rede, controle, pd.DataFrame(hist), pd.DataFrame(tabela), eventos,
                    epoca_divergiu=divergiu)
    res.metricas_principal = metricas(D.Yt, rede.saida(D.Xt))
    if controle is not None:
        res.metricas_controle = metricas(D.Yt, controle.saida(D.Xt))
    return res


def resumo_metricas(res: Resultado) -> pd.DataFrame:
    """Tabela com as métricas no teste das duas redes."""
    linhas = {"Rede principal (híbrida)": res.metricas_principal}
    if res.metricas_controle:
        linhas["Sigmoide de controle"] = res.metricas_controle
    return pd.DataFrame(linhas).T[["TP", "TN", "FP", "FN", "acuracia", "sensibilidade",
                                   "especificidade", "precisao", "F1_score", "eqm"]]


def config_como_dict(cfg: Config) -> dict:
    return asdict(cfg)
