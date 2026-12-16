# Demo de redes neuronais com dados do Porto

Abre [porto_neural_quantiles.ipynb](./porto_neural_quantiles.ipynb) no Google Colab com **File → Upload notebook**. Em seguida, usa **Runtime → Run all**. Em CPU, o notebook descarrega o CSV de 2019 (~96 MB) da rede de sensores da Porto Digital. Para executar sobre uma cópia local do mesmo CSV, carrega-a na aba **Files** e indica o caminho em `local_csv`. Para experimentar sem descarregar dados, muda `MODE` para `"synthetic"`. [Fonte municipal e licença CC0](https://dadosabertos.cm-porto.pt/dataset/urban-platform-air-quality)

Para correr localmente, instala as dependências do projeto e o PyTorch, de preferência num ambiente virtual, e abre o notebook no Jupyter.

```bash
python -m pip install -r requirements.txt torch
python -m jupyter notebook demo/porto_neural_quantiles.ipynb
```

## Primeira execução local

O ensaio com a semente 42 obteve 38 787 exemplos horários de cinco estações e reservou 2 786 exemplos de 25 de novembro a 30 de dezembro de 2019 para teste. Os intervalos têm cobertura nominal de 80%.

| Método | MAE | Pinball média | Cobertura | Largura média | *Interval score* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistência | **6,17** | 2,37 | 87,7% | 28,67 | 40,19 |
| Rede MSE | 7,36 | 2,55 | 84,9% | 26,76 | 37,56 |
| Rede pinball | 6,44 | **2,22** | 83,9% | **24,14** | **34,45** |
| Rede gaussiana | 6,91 | 2,35 | 89,4% | 27,91 | 35,82 |

O ajuste com o bloco de calibração calculou uma expansão de zero para os quatro métodos, pelo que as métricas dos intervalos brutos e calibrados coincidiram. O modo sintético também foi executado de ponta a ponta num kernel Jupyter local.

A persistência teve o menor MAE neste teste. A rede pinball teve o menor *interval score* e a sua cobertura variou entre 78,9% e 93,0% nas cinco estações. O notebook mostra essa variação e a relação entre a largura do intervalo e o último nível observado de NO₂. Para avaliar a estabilidade da diferença, repete o protocolo em vários blocos de teste futuros e acrescenta os modelos LightGBM do projeto às mesmas partições.
