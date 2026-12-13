# Regressão quantílica vs. MSE para estimar incerteza em dados tabulares

O projeto compara a perda quantílica com o erro quadrático médio (MSE) na estimativa
de incerteza, em dados tabulares. Tem duas partes:

- **Projeto original** — notebook [`src/projeto_final_v3.ipynb`](src/projeto_final_v3.ipynb):
  pergunta do projeto, protocolo experimental e comparação entre modelos lineares e
  LightGBM nos dados do Porto (ruído urbano e habitação) e no controlo sintético.
- **Casos de estudo** — branch `casos-estudo-portugal`, notebook
  `projeto_quantis_portugal.ipynb`: regressão quantílica aplicada a dois problemas com
  consequência prática:
  - **Carga elétrica nacional** (E-REDES, 15 minutos, 2023→2026). Prever a carga
    horária em MW com bandas P10/P90: reserva de capacidade e carga mínima.
  - **Rendas de habitação na Área Metropolitana do Porto** (INE 0014773 e 0012254).
    Prever a renda mediana de novos contratos (€/m²) por freguesia e ano.

Os datasets e os modelos originais continuam no projeto e a correr. Os dois casos de
estudo entram por cima, sem apagar nada, e as funções novas ficam no fim de cada
módulo, para o merge ser simples.

## Dados

- **Ruído urbano no Porto.** Previsão horária de LAeq em sensores da Porto Digital, com
  observações de 2024. [Excel de 2024](https://dadosabertos.cm-porto.pt/dataset/7b90bcb4-9e19-11f1-84ed-6abdb6d5cf34/resource/46c8acc0-8b34-4861-b273-4cf2056a8873/download/noiselevel_2024.xlsx) · [Fonte e licença CC0](https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level)
- **Habitação no Porto.** Preço pedido em anúncios datados de apartamentos e moradias
  do concelho. [ZIP v165](https://www.kaggle.com/api/v1/datasets/download/luvathoms/portugal-real-estate-2024?datasetVersionNumber=165) · [Fonte e licença](https://www.kaggle.com/datasets/luvathoms/portugal-real-estate-2024)
- **Controlo sintético.** Dados gerados com heterocedasticidade e quantis conhecidos.
- **E-REDES, Consumo Total Nacional** — CC BY 4.0 —
  <https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/>
- **INE**, indicadores 0014773 (rendas) e 0012254 (venda de habitação) — CC BY 4.0 —
  <https://www.ine.pt/>

## Modelos comparados

| Modelo | Ideia |
|---|---|
| Dummy | quantis empíricos do treino, ignora X |
| MSE + sigma global | média por regressão linear, banda simétrica constante |
| MSE + sigma(x) | média linear, variância prevista por um segundo modelo |
| QR linear | regressão quantílica exata (solver HiGHS), um ajuste por quantil |
| LightGBM quantile | um modelo por quantil, `objective="quantile"` |
| LightGBM MSE sigma(x) | média e variância em árvores, banda gaussiana: a comparação justa com a perda quantílica |
| **CatBoost MultiQuantile** | um só modelo para os 19 quantis (CPU) |
| CatBoost Quantile | um modelo por quantil, para comparar com o anterior |

Métricas em `src/metrics.py`: pinball loss, CRPS aproximado, cobertura e largura do
intervalo de 80%, interval score de Winkler e contagem de quantis cruzados. A
calibração por quantil (CQR) também vive ali.

## Utilidade prática no notebook de casos de estudo

O notebook mostra, com contas feitas sobre os resultados reais, para que serve a
regressão quantílica em cada dataset:

- **Seção 1.1** — tabela problema → quantil → decisão (pico, vale, aviso ao operador;
  plausibilidade da renda, pressão de mercado) e porque é que a média não chega: no P90
  errar por baixo custa 9 vezes mais do que errar por cima.
- **Seção 4** — o erro convertido em custo: reserva a 10 €/MWh contra energia não
  servida a 300 €/MWh. A ordem dos modelos muda, e há um teste de sensibilidade ao
  preço da falta.
- **Onde está o risco (fim da secção 4)** — o efeito de cada variável por quantil:
  num feriado a carga mínima desce 656 MW e o pico só 318 MW. É a pergunta que nenhum
  modelo de média responde.
- **Seção 5** — a banda como triagem de rendas (`acima` / `dentro` / `abaixo` do
  intervalo), com a ressalva de que no Porto a baixa cobertura torna o sinal frágil.

## Como correr

Na raiz do repositório, com Python 3 e acesso à Internet:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python src/main.py                 # treina os dois casos, os efeitos e guarda as tabelas
python src/main.py energia         # só a carga elétrica
python src/main.py porto           # só as rendas
python src/main.py efeitos         # só a tabela de efeitos por quantil
python src/main.py menu            # menu dos datasets originais

python -m jupyter lab src/projeto_final_v3.ipynb   # projeto original
python -m jupyter lab projeto_quantis_portugal.ipynb  # casos de estudo
```

No JupyterLab escolhe o kernel do `.venv` e usa **Kernel → Restart Kernel and Run
All Cells**.

O projeto original descarrega o Excel de ruído e o ZIP de habitação para
`~/.cache/porto-quantile-regression/`. Para executar offline com os arquivos originais,
coloca nessa pasta o Excel com o nome `noiselevel_2024.xlsx` e o ZIP v165 com o nome
`porto-housing-v165.zip`. A célula `an.run(N_RUNS)` treina os modelos em três janelas
por dataset. O ajuste quantílico do ruído é a etapa mais demorada.

Os casos de estudo descarregam cerca de 40 MB da E-REDES e as tabelas do INE na
primeira execução; ficam em `data/` e não voltam a ser pedidas.

Tempos medidos nesta máquina (CPU): linha de base e MSE em menos de 1 s; QR linear
cerca de 1,5 min; LightGBM quantílico cerca de 1,5 min; CatBoost `MultiQuantile` cerca
de 30 s; CatBoost por quantil alguns minutos.

## Estrutura

Os ficheiros dos colegas ficam como estavam e as funções dos casos de estudo são
acrescidas no fim do mesmo módulo:

```
src/data.py           datasets originais + descarga e cache (E-REDES, INE), variáveis e corte temporal
src/dummy.py          linha de base: quantis do treino
src/mse.py            MSE com sigma global e com sigma(x) (versão original e a dos casos de estudo)
src/gbm.py            LightGBM original + LightGBM afinado e CatBoost (MultiQuantile e por quantil)
src/quant_reg.py      regressão quantílica linear (statsmodels e HiGHS) e os quantis usados (TAUS)
src/metrics.py        pinball, cobertura, largura, Winkler, CRPS, calibração
src/main.py           registo dos modelos e datasets originais e dos dois casos de estudo
src/analise.py        análise original + tabelas e gráficos dos casos de estudo (figuras/)
src/porto_noise.py    descarga e preparação do ruído urbano do Porto
src/porto_housing.py  descarga e preparação da habitação do Porto
```

## Limitações

- Sem temperatura (IPMA) nem calendário escolar; são os principais explicadores em falta.
- O teste dos casos de estudo cobre cerca de um ano, o que não permite separar o erro por estação.
- O painel do Porto tem poucas centenas de observações e não inclui alojamento local
  nem licenciamento municipal.
