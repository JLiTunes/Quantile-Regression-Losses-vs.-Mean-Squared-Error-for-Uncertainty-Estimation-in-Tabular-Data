# Regressão quantílica vs. MSE para estimar incerteza em dados tabulares

O projeto compara a perda quantílica com o erro quadrático médio (MSE) na estimativa
de incerteza, em dados tabulares. O notebook `projeto_quantis_portugal.ipynb` aplica o
método a dois casos com consequência prática:

- **Carga elétrica nacional** (E-REDES, 15 minutos, 2023→2026). Prever a carga horária
  em MW com bandas P10/P90 e mostrar três decisões: reserva de capacidade, volume de
  compra no mercado diário e leitura do risco por quantil.
- **Rendas de habitação na Área Metropolitana do Porto** (INE 0014773 e 0012254).
  Prever a renda mediana de novos contratos (€/m²) por freguesia e ano, e usar a banda
  como triagem.

O foco do projeto são os dois casos de estudo. Os datasets e os modelos antigos (ruído e
habitação do Porto, e controlo sintético) continuam a correr pelo `main.py`, com as
teclas 1 a 3. As funções novas ficam no fim dos módulos de dados e de modelos, e a
análise dos casos de estudo tem um módulo próprio. O relatório em PDF
(`projeto_quantis_portugal.pdf`) é gerado do notebook.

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

## O que o notebook mostra

O notebook mostra, com contas feitas sobre os resultados reais, para que serve a
regressão quantílica em cada dataset:

- **Seção 1.1** — tabela problema → quantil → decisão (pico, vale, aviso ao operador;
  plausibilidade da renda, pressão de mercado) e porque é que a média não chega: no P90
  errar por baixo custa 9 vezes mais do que errar por cima.
- **Seção 4** — o erro convertido em custo: reserva a 10 €/MWh contra energia não
  servida a 300 €/MWh. A ordem dos modelos muda, e há um teste de sensibilidade ao
  preço da falta.
- **Seção 4 (decisão de compra)** — o custo de faltar é 30 vezes o de sobrar, por isso
  o volume ótimo é um quantil perto do P97 e não a média. No MSE em árvores, comprar a
  média custa 26 211 €/h e comprar o P95 custa 6 851 €/h. Com o P95 fixo, os modelos
  ficam perto: o ganho vem do quantil, não do modelo.
- **Seção 4 (teste de custo)** — um bootstrap por dias mostra que o MSE em árvores
  custa 1 121 €/h mais do que o LightGBM quantílico na reserva (IC95% 568 a 1 715), e
  que a diferença na compra, 250 €/h, não se distingue (IC95% −162 a 642).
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
python src/main.py 2               # um dataset antigo (1 Porto, 2 ruído, 3 sintético)
python src/main.py menu            # menu dos datasets e modelos antigos

python -m jupyter lab projeto_quantis_portugal.ipynb
```

No JupyterLab escolhe o kernel do `.venv` e usa **Kernel → Restart Kernel and Run
All Cells**.

Os casos de estudo descarregam cerca de 40 MB da E-REDES e as tabelas do INE na
primeira execução; ficam em `data/` e não voltam a ser pedidas.

Os datasets antigos descarregam o Excel de ruído e o ZIP de habitação para
`~/.cache/porto-quantile-regression/`. Para executar offline com os arquivos originais,
coloca nessa pasta o Excel com o nome `noiselevel_2024.xlsx` e o ZIP v165 com o nome
`porto-housing-v165.zip`.

Tempos medidos nesta máquina (CPU): linha de base e MSE em menos de 1 s; QR linear
cerca de 1,5 min; LightGBM quantílico cerca de 1,5 min; CatBoost `MultiQuantile` cerca
de 30 s; CatBoost por quantil alguns minutos.

## Estrutura

Os módulos de dados e de modelos guardam o código antigo e recebem o código novo no
fim. O `analise.py` tem só a análise dos casos de estudo:

```
src/data.py           datasets originais + descarga e cache (E-REDES, INE), variáveis e corte temporal
src/dummy.py          linha de base: quantis do treino
src/mse.py            MSE com sigma global e com sigma(x) (versão original e a dos casos de estudo)
src/gbm.py            LightGBM original + LightGBM afinado e CatBoost (MultiQuantile e por quantil)
src/quant_reg.py      regressão quantílica linear (statsmodels e HiGHS) e os quantis usados (TAUS)
src/metrics.py        pinball, cobertura, largura, Winkler, CRPS, calibração
src/main.py           registo dos modelos e datasets antigos e dos dois casos de estudo
src/analise.py        tabelas, gráficos e custos dos casos de estudo (figuras/)
src/porto_noise.py    descarga e preparação do ruído urbano do Porto
src/porto_housing.py  descarga e preparação da habitação do Porto
```

## Limitações

- Sem temperatura (IPMA) nem calendário escolar; são os principais explicadores em falta.
- O teste dos casos de estudo cobre cerca de um ano, o que não permite separar o erro por estação.
- O painel do Porto tem poucas centenas de observações e não inclui alojamento local
  nem licenciamento municipal.
