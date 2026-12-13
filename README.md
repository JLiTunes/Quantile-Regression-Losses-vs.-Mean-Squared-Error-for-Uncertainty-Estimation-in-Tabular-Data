# Previsão por quantis com dados reais de Portugal

Regressão quantílica aplicada a dois problemas com consequência prática, em vez de
datasets genéricos:

- **Carga elétrica nacional** (E-REDES, 15 minutos, 2023→2026). Prever a carga
  horária em MW com bandas P10/P90: reserva de capacidade e carga mínima.
- **Rendas de habitação na Área Metropolitana do Porto** (INE 0014773 e 0012254).
  Prever a renda mediana de novos contratos (€/m²) por freguesia e ano.

O notebook principal é **`projeto_quantis_portugal.ipynb`**. Esta branch
(`casos-estudo-portugal`) parte do código dos colegas: os datasets e os modelos
originais (California, Bike Sharing e sintético) continuam no projeto e a correr, e
os dois casos de estudo entram por cima, sem apagar nada. Um merge posterior é só
juntar código novo.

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

## Utilidade prática no notebook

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

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python src/main.py                 # treina os dois casos, os efeitos e guarda as tabelas
python src/main.py energia         # só a carga elétrica
python src/main.py porto           # só as rendas
python src/main.py california      # um dataset original (menu: python src/main.py menu)
python -m jupyter lab projeto_quantis_portugal.ipynb
```

No JupyterLab escolhe o kernel do `.venv` e usa **Kernel → Restart Kernel and Run
All Cells**. A primeira execução descarrega cerca de 40 MB da E-REDES e as tabelas do
INE; ficam em `data/` e não voltam a ser pedidas.

Tempos medidos nesta máquina (CPU): linha de base e MSE em menos de 1 s; QR linear
cerca de 1,5 min; LightGBM quantílico cerca de 1,5 min; CatBoost `MultiQuantile` cerca
de 30 s; CatBoost por quantil alguns minutos.

## Estrutura

A estrutura é a do projeto original. Os ficheiros dos colegas ficam como estavam e
as funções novas são acrescentadas no fim do mesmo módulo, para o merge ser simples:

```
src/data.py       datasets originais + descarga e cache (E-REDES, INE), variáveis e corte temporal
src/dummy.py      linha de base: quantis do treino
src/mse.py        MSE com sigma global e com sigma(x) (versão original e a dos casos de estudo)
src/gbm.py        LightGBM original + LightGBM afinado e CatBoost (MultiQuantile e por quantil)
src/quant_reg.py  regressão quantílica linear (statsmodels e HiGHS) e os quantis usados (TAUS)
src/metrics.py    pinball, cobertura, largura, Winkler, CRPS, calibração
src/main.py       registo dos modelos e datasets originais e dos dois casos de estudo
src/analise.py    análise original + tabelas e gráficos dos casos de estudo (figuras/)
```

## Fontes e licenças

- E-REDES, *Consumo Total Nacional* — CC BY 4.0 —
  <https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/>
- INE, indicadores 0014773 (rendas) e 0012254 (venda de habitação) — CC BY 4.0 —
  <https://www.ine.pt/>

## Limitações

- Sem temperatura (IPMA) nem calendário escolar; são os principais explicadores em falta.
- O teste cobre cerca de um ano, o que não permite separar o erro por estação.
- O painel do Porto tem poucas centenas de observações e não inclui alojamento local
  nem licenciamento municipal.
