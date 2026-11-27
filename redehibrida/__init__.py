"""
redehibrida - rede neural MLP com função de ativação híbrida sigmoide/polinômio
(port em Python do fluxo do treinarRedeMultiCamadas.m de Carlos Eduardo Cajado).

Uso rápido:
    from redehibrida import carregar_base, Config, treinar
    D = carregar_base("breast")
    res = treinar(D, Config(max_epocas=1500, num_epocas_troca=300))
    print(res.tabela)
"""
from .dados import Dados, carregar_base, preparar_base
from .metricas import matriz_confusao, metricas
from .operacoes import gerar_polinomio, inserir_camada, inserir_camada_sigmoide
from .polinomio import Polinomio, ajustar_polinomio
from .rede import Rede, calcular_dh, importancia_ablacao
from .treino import Config, Resultado, resumo_metricas, treinar, treinar_paralelo

__all__ = ["Dados", "carregar_base", "preparar_base", "metricas", "matriz_confusao",
           "gerar_polinomio", "inserir_camada", "inserir_camada_sigmoide", "Polinomio",
           "ajustar_polinomio", "Rede", "calcular_dh", "importancia_ablacao", "Config", "Resultado", "resumo_metricas",
           "treinar", "treinar_paralelo"]
