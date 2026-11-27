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
                         - se `inserir_camadas`: Dh calculado UMA vez -> insere uma camada
                           oculta e escolhe o grau do novo polinômio nessa inserção
                           (graus 1..max_grau, menor EQM no AJUSTE); a partir daí a rede
                           é sempre polinomial
                         - sem inserção, se `atualizar_polinomio`: refaz polinômio e grau
                           (só com 1 camada)
                         - nova decisão sigmoide x polinômio (só com 1 camada)

REDE SIGMOIDE DE CONTROLE
  Na época T copia a rede principal e continua só com sigmoide (taxas *_sig).
  A cada camada inserida na principal, ela também ganha uma camada (pesos aleatórios).

Não há evento na última época (não haveria épocas para treinar depois dele).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from .dados import Dados
from .metricas import metricas
from .operacoes import gerar_polinomio, inserir_camada, inserir_camada_sigmoide
from .rede import Rede, calcular_dh, importancia_ablacao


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
    atualizar_polinomio: bool = True   # "Atualizar o grau e os coeficientes do Polinômio?" (só nos eventos sem inserção)
    inserir_camadas: bool = True       # "Inserir nova camada oculta decompondo os coeficientes?" (a partir de 2T)
    max_camadas: int | None = None     # limite de camadas ocultas (None = sem limite)

    escalar_coeficientes: bool = True  # coef > 1: divide e multiplica Woh (como o original)
    limitar_polinomio: bool = True     # entrada do polinômio limitada à faixa do ajuste
    eps_raiz: float = 1e-3
    distribuicao_dh: str = "uniforme"  # beta do Dh: "uniforme" (1/n) ou "ablacao" (importância de cada neurônio)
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
    log_dh: pd.DataFrame = field(default_factory=pd.DataFrame)   # 1 linha por neurônio em cada evento de Dh


def _preparar_dh(rede: Rede, X, Y, cfg: Config, epoca: int, evento: str):
    """Calcula o beta do Dh no estado atual da rede (pesos desta época) e as linhas do log.
    Devolve (beta para calcular_dh, linhas do log). Com "uniforme", beta = None (comportamento original)."""
    n = rede.n_h
    if cfg.distribuicao_dh == "ablacao":
        I, beta, eqm_base, eqm_sem = importancia_ablacao(rede, X, Y, detalhes=True)
        beta_dh = beta
    else:
        I = eqm_sem = np.full(n, np.nan)
        beta, beta_dh, eqm_base = np.full(n, 1.0 / n), None, rede.eqm(X, Y)
    Dh, ca, _ = calcular_dh(rede, X, Y, beta=beta_dh)
    corr = Dh - ca.Yh                                       # beta_j * E / Woh_j
    linhas = [{"epoca": epoca, "evento": evento, "n_camadas": rede.L, "neuronio": j + 1,
               "EQM_base": eqm_base, "EQM_sem_neuronio": eqm_sem[j], "importancia": I[j],
               "beta": beta[j], "Woh": rede.Wo[0, j],
               "correcao_media": corr[j].mean(), "correcao_abs_media": np.abs(corr[j]).mean(),
               "correcao_max_abs": np.abs(corr[j]).max(), "Yh_media": ca.Yh[j].mean(),
               "Dh_media": Dh[j].mean(), "Dh_min": Dh[j].min(), "Dh_max": Dh[j].max(),
               "rmse_polinomio": np.nan} for j in range(n)]
    return beta_dh, linhas, (Dh, rede.Wo[0].copy())


def _anotar_depois(linhas: list, rede: Rede, X, Y, antes) -> list:
    """Depois do ajuste do polinômio ao Dh: quanto do desajuste de cada neurônio chega à saída.

    Por construção  sum_j Woh_j * Dh_j + bo = Y.  Com o polinômio novo p_j:
        c_j = Wo_j * p_j(x) - Woh_j * Dh_j      e   erro de saída  e = sum_j c_j
    (exato com saída linear; Wo e p_j já incluem a escala da inserção, que se cancela).
        erro_saida_rms      = RMS de c_j             (tamanho do erro que o neurônio j leva à saída)
        parcela_eqm_depois  = média(c_j * e) / média(e^2)   (fração do EQM depois do evento; soma 1)
    """
    Dh, Woh = antes
    with np.errstate(over="ignore", invalid="ignore"):
        Yh = rede.forward(X, modo="pol").Yh
        c = rede.Wo[0][:, None] * Yh - Woh[:, None] * Dh
        e = c.sum(axis=0)
        eqm_e = float(np.mean(e ** 2))
        eqm_depois = rede.eqm(X, Y, modo="pol")
    for lin in linhas:
        j = lin["neuronio"] - 1
        lin["rmse_polinomio"] = float(rede.P.rmse[j])
        lin["erro_saida_rms"] = float(np.sqrt(np.mean(c[j] ** 2)))
        lin["parcela_eqm_depois"] = float(np.mean(c[j] * e) / eqm_e) if eqm_e > 0 else np.nan
        lin["EQM_depois"] = eqm_depois
    return linhas


class _Hibrida:
    """Estado de UMA rede principal (híbrida) durante o treino."""

    def __init__(self, rede: Rede, cfg: Config, rotulo: str = ""):
        self.rede, self.cfg, self.rotulo = rede, cfg, rotulo
        self.grau = None
        self.bloqueado = False             # depois da 1ª inserção o polinômio não é mais refeito
        self.divergiu = None
        self.hist, self.tabela, self.eventos, self.log_dh = [], [], [], []

    def log(self, *a):
        if self.cfg.verbose:
            print(*a)

    def passo(self, D: Dados, epoca: int):
        rede = self.rede
        modo_epoca = rede.modo
        if self.divergiu is None:
            eqm_tr = rede.passo(D.X, D.Y)
            if not np.isfinite(eqm_tr):
                self.divergiu = epoca
                self.log(f"! rede principal{self.rotulo} divergiu (NaN/Inf) na época {epoca}")
        else:
            eqm_tr = np.nan
        eqm_val = rede.eqm(D.Xv, D.Yv) if self.divergiu is None else np.nan
        return modo_epoca, eqm_tr, eqm_val

    def evento(self, D: Dados, epoca: int, tr_c: float, val_c: float) -> bool:
        """Evento da época `epoca` (múltipla de T). Devolve True se inseriu uma camada."""
        cfg, rede, T = self.cfg, self.rede, self.cfg.num_epocas_troca
        k = epoca // T
        ev = {"epoca": epoca, "k": k}
        inseriu = False

        # Erro no AJUSTE dos mesmos pesos com sigmoide (critério de troca do original)
        ajuste_sig = rede.eqm(D.Xa, D.Ya, modo="sig") if rede.L == 1 else np.nan

        vai_inserir = k >= 2 and cfg.inserir_camadas and (cfg.max_camadas is None or rede.L < cfg.max_camadas)

        # Com inserção, o Dh é calculado uma vez só (na inserção, que escolhe o grau).
        if rede.L == 1 and not self.bloqueado and (k == 1 or (cfg.atualizar_polinomio and not vai_inserir)):
            beta, linhas, antes = _preparar_dh(rede, D.X, D.Y, cfg, epoca, "troca" if k == 1 else "recalculo")
            P, self.grau, erros = gerar_polinomio(rede, D.X, D.Y, D.Xa, D.Ya, cfg.max_grau,
                                                  cfg.limitar_polinomio, beta=beta)
            rede.P = P
            self.log_dh += _anotar_depois(linhas, rede, D.X, D.Y, antes)
            ev.update(acao="polinômio gerado", erros_ajuste_por_grau=erros.tolist())
            self.log(f"\n=== Época {epoca}{self.rotulo}: polinômio gerado | EQM no ajuste por grau: "
                     + ", ".join(f"g{g + 1}={e:.5f}" for g, e in enumerate(erros)) + f" -> grau {self.grau}")

        if vai_inserir:
            beta, linhas, antes = _preparar_dh(rede, D.X, D.Y, cfg, epoca, "insercao")
            info = inserir_camada(rede, D.X, D.Y, None, cfg.razao_eta_h, cfg.escalar_coeficientes,
                                  cfg.limitar_polinomio, beta=beta, Xa=D.Xa, Ya=D.Ya, max_grau=cfg.max_grau)
            self.grau = info["grau"]
            self.log_dh += _anotar_depois(linhas, rede, D.X, D.Y, antes)
            self.bloqueado = inseriu = True
            ev.update(acao="camada inserida", **info)
            self.log(f"\n=== Época {epoca}{self.rotulo}: nova camada oculta -> {rede.L} camadas | EQM no ajuste "
                     "por grau: " + ", ".join(f"g{g + 1}={e:.5f}" for g, e in enumerate(info["erros_ajuste_por_grau"]))
                     + f" -> grau {self.grau} | EQM treino {info['erro_antes']:.6f} -> {info['erro_depois']:.6f}"
                     f" | novo eta_h {info['eta_h']:.1e}")

        ajuste_pol = rede.eqm(D.Xa, D.Ya, modo="pol") if rede.P is not None else np.nan
        if rede.L > 1:
            rede.modo = "pol"
        else:
            rede.modo = "pol" if ajuste_pol < ajuste_sig else "sig"
        ev.update(ajuste_sig=ajuste_sig, ajuste_pol=ajuste_pol, modo=rede.modo, grau=self.grau,
                  camadas=rede.L)
        self.eventos.append(ev)

        linha = {
            "Época": epoca,
            "EQM_Treino_Sig": tr_c,                       # rede sigmoide de controle
            "EQM_Treino_Pol": rede.eqm(D.X, D.Y),         # rede principal logo após o evento
            "EQM_Val_Sig": val_c,
            "EQM_Val_Pol": rede.eqm(D.Xv, D.Yv),
            "EQM_Ajust_Sig": ajuste_sig,
            "EQM_Ajust_Pol": ajuste_pol,
            "FA_Atual": "polinômio" if rede.modo == "pol" else "sigmoide",
            "Melhor_Grau": self.grau,
            "Nº_Ocultas": rede.L,
        }
        self.tabela.append(linha)
        self.log(f"    ajuste{self.rotulo}: sigmoide {ajuste_sig:.6f} x polinômio {ajuste_pol:.6f} -> "
                 f"FA para as próximas {T} épocas: {linha['FA_Atual']}")
        return inseriu


def _nova_controle(rede: Rede, cfg: Config) -> Rede:
    controle = rede.copia()
    controle.modo, controle.P = "sig", None
    controle.eta_h, controle.eta_o = cfg.eta_h_sig, cfg.eta_o_sig
    return controle


def _treinar(D: Dados, cfgs: list, controle_desde_inicio: bool) -> list:
    """Treina, no MESMO laço de épocas, uma híbrida por Config de `cfgs` e uma sigmoide de controle.
    Todas partem dos mesmos pesos iniciais; os pesos de uma não interferem nas outras."""
    for c in cfgs:
        if c.distribuicao_dh not in ("uniforme", "ablacao"):
            raise ValueError('distribuicao_dh deve ser "uniforme" ou "ablacao"')
    cfg = cfgs[0]
    T, M = cfg.num_epocas_troca, cfg.max_epocas
    rs = np.random.RandomState(cfg.semente)
    inicial = Rede.aleatoria(D.X.shape[1], cfg.n_h, 1, rs=rs, eta_h=cfg.eta_h, eta_o=cfg.eta_o,
                             f_saida=cfg.f_saida, eps_raiz=cfg.eps_raiz)
    varias = len(cfgs) > 1
    hibridas = [_Hibrida(inicial.copia() if varias else inicial, c,
                         f" [Dh {c.distribuicao_dh}]" if varias else "") for c in cfgs]
    controle: Rede | None = _nova_controle(inicial, cfg) if controle_desde_inicio else None

    for epoca in range(1, M + 1):
        passos = [h.passo(D, epoca) for h in hibridas]

        # ---------------- rede sigmoide de controle ----------------
        if controle is None and epoca == T:
            controle = _nova_controle(hibridas[0].rede, cfg)
        tr_c = val_c = np.nan
        if controle is not None:
            tr_c = controle.passo(D.X, D.Y)
            val_c = controle.eqm(D.Xv, D.Yv)

        for h, (modo_epoca, eqm_tr, eqm_val) in zip(hibridas, passos):
            h.hist.append({"epoca": epoca, "modo": modo_epoca, "camadas": h.rede.L, "eqm_treino": eqm_tr,
                           "eqm_val": eqm_val, "eqm_treino_sig_controle": tr_c, "eqm_val_sig_controle": val_c})
            if cfg.verbose and epoca % 100 == 0:
                print(f"Época {epoca}/{M}{h.rotulo} | {modo_epoca} | camadas {h.rede.L} | EQM treino "
                      f"{eqm_tr:.6f} | val {eqm_val:.6f} | sigmoide controle: treino {tr_c:.6f} val {val_c:.6f}")

        # ---------------- evento a cada T épocas ----------------
        if epoca % T != 0 or epoca >= M:
            continue
        inseriu = [h.evento(D, epoca, tr_c, val_c) for h in hibridas if h.divergiu is None]
        if any(inseriu) and controle is not None:      # a controle ganha UMA camada (pesos aleatórios)
            inserir_camada_sigmoide(controle, rs)

    met_controle = metricas(D.Yt, controle.saida(D.Xt)) if controle is not None else {}
    resultados = []
    for h in hibridas:
        res = Resultado(h.cfg, h.rede, controle, pd.DataFrame(h.hist), pd.DataFrame(h.tabela), h.eventos,
                        epoca_divergiu=h.divergiu, log_dh=pd.DataFrame(h.log_dh))
        res.metricas_principal = metricas(D.Yt, h.rede.saida(D.Xt))
        res.metricas_controle = met_controle
        resultados.append(res)
    return resultados


def treinar(D: Dados, cfg: Config | None = None) -> Resultado:
    """Uma rede híbrida + a sigmoide de controle (copiada da principal na época T)."""
    return _treinar(D, [cfg or Config()], controle_desde_inicio=False)[0]


def treinar_paralelo(D: Dados, cfg: Config | None = None,
                     modos: tuple = ("uniforme", "ablacao")) -> dict:
    """Treina SIMULTANEAMENTE, no mesmo laço de épocas, uma híbrida por modo de Dh e a sigmoide
    de controle. Todas começam com os mesmos pesos iniciais e são independentes.
    Devolve {modo: Resultado}; os Resultados compartilham a mesma rede de controle."""
    cfg = cfg or Config()
    cfgs = [replace(cfg, distribuicao_dh=m) for m in dict.fromkeys(modos)]
    return {c.distribuicao_dh: r for c, r in zip(cfgs, _treinar(D, cfgs, controle_desde_inicio=True))}


def resumo_metricas(res: Resultado) -> pd.DataFrame:
    """Tabela com as métricas no teste das duas redes."""
    linhas = {"Rede principal (híbrida)": res.metricas_principal}
    if res.metricas_controle:
        linhas["Sigmoide de controle"] = res.metricas_controle
    return pd.DataFrame(linhas).T[["TP", "TN", "FP", "FN", "acuracia", "sensibilidade",
                                   "especificidade", "precisao", "F1_score", "eqm"]]


def config_como_dict(cfg: Config) -> dict:
    return asdict(cfg)
