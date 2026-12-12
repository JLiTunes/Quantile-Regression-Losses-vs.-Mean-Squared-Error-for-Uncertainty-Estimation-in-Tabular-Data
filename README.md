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

No JupyterLab, seleciona o kernel **Python 3** do ambiente `.venv` e usa **Kernel → Restart Kernel and Run All Cells**. A primeira execução precisa de descarregar os dados de California Housing e Bike Sharing. A célula `an.run()` treina sete modelos em cinco divisões de cada um dos três datasets. O `statsmodels` pode emitir avisos de convergência durante os ajustes de regressão quantílica linear, uma limitação já descrita no notebook.

As tabelas de comparação estão na secção 6. Para os intervalos de 80%, consulta também os gráficos de cobertura e largura e de calibração por quantil nas secções 6.2 e 6.3.
