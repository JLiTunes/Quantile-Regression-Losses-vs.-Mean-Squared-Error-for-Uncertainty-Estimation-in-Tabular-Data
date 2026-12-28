# Regressão quantílica vs. MSE — Projeto de APC

O projeto compara duas formas de estimar a incerteza em previsões com dados tabulares temporais. Os modelos ajustados com erro quadrático médio (MSE) estimam a média condicional e usam uma banda gaussiana para obter quantis a partir da dispersão dos resíduos. A regressão quantílica estima os quantis diretamente com perda *pinball* ou, no caso das florestas quantílicas, a partir da distribuição empírica das observações nas folhas.

## Dados

| Caso | Alvo da previsão | Treino | Calibração | Teste |
| --- | --- | ---: | ---: | ---: |
| [Carga elétrica nacional][carga] | Potência média horária (MW), de janeiro de 2023 a 10 de dezembro de 2026 | 20 829 | 3 676 | 8 169 |
| [Ruído urbano no Porto][ruido] | Nível sonoro equivalente horário (dB) em 11 sensores, em 2024 | 53 022 | 9 359 | 20 801 |
| [Atendimentos em urgências][urgencias] | Número mensal de atendimentos por Unidade Local de Saúde (ULS), com dados de origem de 2013 a setembro de 2026 | 4 800 | 480 | 840 |

Os ficheiros em [`inputs/`](inputs/) são os recortes usados na experiência. As partições são cronológicas. Na carga e no ruído, aproximadamente 25% das observações finais ficam para teste e 15% do período anterior serve para calibração. Nas urgências, o treino termina em 2023, a calibração usa 2024 e o teste vai de janeiro de 2025 a setembro de 2026.

## Modelos e avaliação

São comparadas 12 variantes, incluindo a referência empírica que devolve os mesmos quantis do treino para todas as observações.

| Família | MSE com banda gaussiana | Estimação direta de quantis |
| --- | --- | --- |
| Linear | Dispersão constante ou estimada por *histogram gradient boosting* | Regressão quantílica linear |
| Florestas | Random Forest com dispersão estimada a partir de resíduos *out-of-bag* | Quantile Regression Forest (QRF) |
| *Boosting* | LightGBM com dispersão estimada a partir de resíduos fora da amostra em blocos temporais | LightGBM e CatBoost por quantil, e CatBoost MultiQuantile |
| Redes neuronais | MLP com dispersão estimada a partir de resíduos fora da amostra em blocos temporais | MLP com 19 saídas, uma por quantil |

Todos os modelos produzem 19 quantis de P05 a P95. Os quantis são ordenados antes e depois da calibração por nível. No teste, medem-se a perda *pinball* média, a cobertura e a largura do intervalo P10–P90 e o seu *interval score* de Winkler. O programa também calcula diagnósticos de cobertura, cruzamentos nas previsões brutas, tempos e intervalos de confiança por *bootstrap* de dias ou meses.

Na carga, são avaliados os custos de uma política fixa de reserva e de compra de energia. Nas urgências, compara-se o custo de planear para diferentes razões entre o custo de falta e o custo de sobra. Na compra de energia e no planeamento das urgências, usa-se o quantil disponível mais próximo do ótimo teórico.

## Resultados principais

- **Carga elétrica.** A passagem do modelo linear para o LightGBM reduziu a perda *pinball* em cerca de 23 MW. Dentro do LightGBM, a diferença entre as variantes gaussiana e quantílica foi de cerca de 1,3 MW, com um intervalo de confiança que inclui zero. A MLP multi-quantil obteve o menor valor de *pinball*.
- **Ruído urbano.** As variantes quantílicas melhoraram a perda *pinball* nas três comparações não lineares. No LightGBM, a melhoria foi maior durante a noite.
- **Urgências.** O CatBoost MultiQuantile obteve o menor valor de *pinball*. No cenário ilustrativo em que a falta custa nove vezes mais do que a sobra, o LightGBM quantílico reduziu o custo médio de planeamento em cerca de 37% face ao LightGBM gaussiano.
- **Calibração.** A cobertura no teste ficou abaixo dos 80% nominais na carga e acima desse valor na maioria dos modelos de urgências.

## Reproduzir as experiências

Na raiz do repositório, crie e ative o ambiente virtual.

**Linux ou macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

No Windows, se a ativação for bloqueada pela política de execução, use `.\.venv\Scripts\python.exe` em vez de `python` nos comandos seguintes. Para guardar a saída num ficheiro, defina antes `$env:PYTHONUTF8=1`, por exemplo `$env:PYTHONUTF8=1; python src/main.py > resultados.txt`; sem isso, o símbolo σ provoca um `UnicodeEncodeError`.

Com o ambiente ativo, instale as dependências, execute os testes unitários e corra a experiência completa.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python src/main.py
```

O último comando treina os modelos nos três casos, imprime as tabelas no terminal, guarda as previsões em `data/` e regenera as imagens em [`figuras/`](figuras/). Use `python src/main.py Carga` para treinar só a carga e guardar a sua cache. Depois de criar a cache dos três casos, `python src/main.py --figuras` volta a imprimir as tabelas e a gerar as imagens sem repetir o treino.

A execução principal cobre a comparação de modelos e as decisões de custo. A tabela da dispersão baseada em resíduos absolutos (LightGBM com σ(x) ajustado a √(π/2)|y − μ|) também é impressa pelo `main.py`. O código desta versão não inclui a análise de sensibilidade a hiperparâmetros.

[carga]: https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/
[ruido]: https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level
[urgencias]: https://transparencia.sns.gov.pt/explore/dataset/atendimentos-por-tipo-de-urgencia-hospitalar-link/
