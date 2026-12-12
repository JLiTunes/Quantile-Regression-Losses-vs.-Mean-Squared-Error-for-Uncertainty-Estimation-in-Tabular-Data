# Regressão quantílica vs. MSE para estimar incerteza em dados tabulares

O [notebook principal](src/projeto_final_v3.ipynb) apresenta a pergunta do projeto, o protocolo experimental e a comparação entre modelos lineares e LightGBM.

## Executar o notebook

Na raiz do repositório, com Python 3 e acesso à Internet:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab src/projeto_final_v3.ipynb
```

No JupyterLab, seleciona o kernel **Python 3** do ambiente `.venv` e usa **Kernel → Restart Kernel and Run All Cells**. A primeira execução descarrega o Excel de ruído e o ZIP de habitação para `~/.cache/porto-quantile-regression/`. Para executar offline com os arquivos originais, coloca nessa pasta o Excel com o nome `noiselevel_2024.xlsx` e o ZIP v165 com o nome `porto-housing-v165.zip`.

A célula `an.run(N_RUNS)` treina os modelos em três janelas por dataset. O ajuste quantílico do ruído é a etapa mais demorada. A secção 2 explora a variação do erro entre horas e tipos de dia. A secção 4 mostra as comparações de modelos e a cobertura dos intervalos de 80% por hora.

- **Ruído urbano no Porto.** Previsão horária de LAeq em sensores da Porto Digital, usando observações de 2024. [Excel de 2024](https://dadosabertos.cm-porto.pt/dataset/7b90bcb4-9e19-11f1-84ed-6abdb6d5cf34/resource/46c8acc0-8b34-4861-b273-4cf2056a8873/download/noiselevel_2024.xlsx) · [Fonte e licença CC0](https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level)
- **Habitação no Porto.** Preço pedido em anúncios datados de apartamentos e moradias do concelho. [ZIP v165](https://www.kaggle.com/api/v1/datasets/download/luvathoms/portugal-real-estate-2024?datasetVersionNumber=165) · [Fonte e licença](https://www.kaggle.com/datasets/luvathoms/portugal-real-estate-2024)
- **Controlo sintético.** Dados gerados com heterocedasticidade e quantis conhecidos.
