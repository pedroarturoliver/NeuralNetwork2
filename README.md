# Rede híbrida sigmoide/polinômio em Python

Port em Python do fluxo do `treinarRedeMultiCamadas.m` (Carlos Eduardo Cajado):
uma MLP que começa com sigmoide, troca a ativação da camada oculta por um
**polinômio ajustado por neurônio** e cresce inserindo **novas camadas ocultas**.

## Instalação

Precisa de Python 3.10 ou mais novo.

```bash
pip install -r requirements.txt
```

## Como usar

**1. Estudar passo a passo:** abra `notebooks/estudo_fluxo.ipynb` (Jupyter ou VS Code).
Cada etapa do fluxo aparece separada e explicada, já com os resultados.

**2. Treinar uma rede** (na pasta `rede_hibrida`):

```bash
python scripts/treinar.py --base breast
python scripts/treinar.py --base steel --neuronios 10
python scripts/treinar.py --arquivo meus_dados.csv --sem-camadas
python scripts/treinar.py --help
```

Os resultados vão para `resultados/<base>_H<n>_s<semente>/`: `tabela.csv` (uma linha
por evento, como a tabela do app), `historico.csv` (EQM por época), `metricas.csv`
(teste), `grafico.png`, `config.json` e `rede.npz` (pesos e polinômio).

**3. Muitos experimentos** (sementes × neurônios × bases):

```bash
python scripts/experimentos.py --bases breast steel --neuronios 3 10 15 20 --sementes 50
```

Gera `resultados_experimentos/experimentos.csv` e `resumo.csv`.

**4. Dentro do seu código:**

```python
from redehibrida import carregar_base, Config, treinar, resumo_metricas
D = carregar_base("steel")
res = treinar(D, Config(n_h=15, max_epocas=1500, num_epocas_troca=300, semente=5))
print(res.tabela)              # eventos
print(resumo_metricas(res))    # teste
```

## O fluxo

| Época | Rede principal | Sigmoide de controle |
|---|---|---|
| 1 … T | sigmoide | — |
| T | Dh com os pesos atuais → polinômios grau 1…`max_grau` → grau pelo menor EQM no **ajuste** → os mesmos pesos com sigmoide × polinômio no ajuste: o menor erro define a ativação das próximas T épocas | começa: cópia da principal, só sigmoide |
| 2T, 3T, … | Dh calculado **uma vez** com os pesos atuais → **insere uma camada** e escolhe o grau do novo polinômio nessa inserção (grau 1…`max_grau`, menor EQM no ajuste). Daí em diante, sempre polinômio | também ganha uma camada (pesos aleatórios) |

O valor desejado de cada neurônio oculto j é `Dh_j = Yh_j + E / (n · Woh_j)` (erro repartido
igualmente). As perguntas que o app fazia durante o treino viram opções da `Config`:
`atualizar_polinomio` (só vale nos eventos sem inserção), `inserir_camadas` e `max_camadas`.

## Dados

| `carregar_base(...)` | Divisão | Observação |
|---|---|---|
| `"breast"` | rng(5) do MATLAB | a dos seus experimentos |
| `"breast_carlos"` | rng(42) do MATLAB | a do `CriaDataset.m` atual do Carlos |
| `"steel"` | rng(5) do MATLAB | sem V28–V33 (as 6 colunas que entregam a resposta) |

Treino / validação / ajuste / teste = 60% / 7,5% / 7,5% / 25%, normalização min-max pelo treino.
`preparar_base(arquivo)` faz a mesma divisão em Python para qualquer .csv/.arff, mas o sorteio
do numpy não é igual ao `randperm` do MATLAB.

Os pesos iniciais **são** iguais aos do MATLAB: `Config(semente=s)` equivale a `rng(s)`.

## O que foi corrigido em relação ao código MATLAB

| Ponto | Original | Aqui |
|---|---|---|
| Derivada do polinômio com 1 camada oculta | `p'(xn)`, sem a regra da cadeia (`CauculaDerivadaRegressao.m`, linha 17). Com 2 camadas estava certa, porque usa os coeficientes reais | `p'(xn) / desvio` (o `polyfit` normaliza x) |
| Dh nos eventos | erro e saídas guardados de épocas anteriores | forward novo com os pesos atuais |
| Inserção de camada | polinômio ajustado sobre o net da 1ª camada, de antes da 1ª inserção | ajustado sobre a entrada real da nova camada (`xr`) |
| Derivada com 3+ camadas | expoentes inteiros (aproximada) | regra da cadeia exata |
| Derivada da saída | sempre 1, mesmo com saída sigmoide/ReLU | a derivada da ativação escolhida |
| Grau depois da 1ª camada | podia mudar para um grau com erro antigo guardado | escolhido em cada inserção, com o Dh daquela inserção |
| Extrapolação do polinômio | sem limite (explode no teste) | entrada limitada à faixa do ajuste (`limitar_polinomio`) |

Comparando a derivada corrigida com a original em 20 sementes (H10 e H20), os resultados
foram praticamente iguais; no Steel a rede divergiu 3 vezes em 40 com a corrigida e 1 com
a original (mais uma execução que explodiu sem virar NaN).

**Divergência:** com o Dh uniforme, um neurônio com `Woh` quase zero recebe uma correção
enorme e a rede pode divergir (acontece às vezes no Steel). Quando isso acontece, o treino da
rede principal para, `epoca_divergiu` registra a época, o EQM fica NaN/infinito e, nas
métricas, a rede conta como "tudo classe 0".

## Testes

```bash
python -m pytest -q
```

Conferem, entre outras coisas: as derivadas contra diferença finita (1 a 4 camadas), que a
inserção preserva a entrada do polinômio, a fórmula do Dh, as métricas, os pesos iguais ao MATLAB
e que a fase sigmoide reproduz um log real do MATLAB até a 6ª casa decimal
(`tests/dados_matlab/breast_log_matlab.mat`, semente 1: EQM 0,645457 na época 1).

## Estrutura

```
redehibrida/   dados.py  polinomio.py  rede.py  operacoes.py  treino.py  metricas.py  graficos.py  salvar.py
scripts/       treinar.py  experimentos.py
notebooks/     estudo_fluxo.ipynb
dados/         divisões .mat prontas + bcwn_cleaned.csv + steel-plates-fault.arff
tests/         test_redehibrida.py
```
