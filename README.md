# Quando vale a pena prever quantis?

[Notebook executado](projeto_quantis_portugal.ipynb) · [Relatório em PDF](report/estudo.pdf) · [Fonte LaTeX](report/estudo.tex) · [Resultados por janela](report/folds.csv)

O estudo compara nove quantis estimados diretamente com intervalos gaussianos derivados de MSE. O foco é o ruído urbano e o preço pedido em anúncios no Porto. A carga elétrica nacional, as rendas da Área Metropolitana do Porto e três controlos sintéticos mostram em que condições os resultados se repetem.

## Reproduzir em CPU

Na raiz do repositório, com Python 3.11 ou superior e acesso à Internet na primeira execução, usa um ambiente virtual.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab projeto_quantis_portugal.ipynb
~~~

Escolhe o kernel do ambiente e executa **Restart Kernel and Run All Cells**. O notebook treina os modelos e volta a criar as duas figuras e o CSV em `report/`. A execução completa demora alguns minutos. O PDF regista os resultados da execução de 16 de dezembro de 2026. A compilação usa as figuras e as tabelas da versão escrita. Uma nova execução pode exigir a revisão dos valores do texto, sobretudo dos tempos.

~~~bash
python -m pip install pytest
python -m pytest -q
tectonic report/estudo.tex
~~~

## Dados e protocolo

- [Porto Digital, ruído de 2024](https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level) · CC0. LAeq horário por sensor com duas horas anteriores completas ou quase completas.
- [Thomas Gaehtgens, anúncios v165](https://www.kaggle.com/datasets/luvathoms/portugal-real-estate-2024) · MIT indicado na ficha. Preço pedido em anúncios datados de apartamentos e moradias do concelho.
- [E-REDES, consumo nacional](https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/) · CC BY 4.0. Histórico horário até dezembro de 2025.
- INE, [rendas](https://www.ine.pt/xurl/indx/0014773/PT) e [vendas](https://www.ine.pt/xurl/indx/0012254/PT) · mediana de novos contratos por freguesia com atributos do ano anterior.

O Excel de ruído e o ZIP de anúncios ficam em `~/.cache/porto-quantile-regression/`. E-REDES e INE ficam em `data/`. Séries públicas podem sofrer revisões. Os dados brutos não fazem parte do repositório.

O [protocolo](src/benchmark.py) usa janelas temporais com dias inteiros, até 10 000 exemplos de treino por janela, calibração independente e sementes de 0 a 4. Compara regressão linear, florestas, LightGBM, CatBoost e MLP. A experiência de rendas usa uma única divisão anual e duas famílias. [Análise emparelhada e figuras](src/comparison.py) · [Métricas](src/metrics.py)

O CSV contém uma linha por caso, modelo e janela. PB é a pinball média nos nove quantis. C e W medem cobertura e largura nos níveis indicados. IS é a pontuação de intervalo. O sufixo cal indica a correção da banda exterior. A coluna oracle aplica-se aos controlos simulados. Os tempos dos dois modelos de referência são registados como zero por convenção.

## Experiências complementares

A [demo PyTorch para Colab](demo/porto_neural_quantiles.ipynb) explora NO₂ em três quantis. O notebook principal integra a arquitetura ordenada em nove quantis nos mesmos casos e partições que os restantes modelos. [Guia da demo](demo/README.md)

A interface histórica continua disponível com `python src/main.py menu` e os comandos `energia`, `porto` e `efeitos`. Esses comandos conservam o protocolo exploratório anterior, com uma grelha de 19 quantis.
