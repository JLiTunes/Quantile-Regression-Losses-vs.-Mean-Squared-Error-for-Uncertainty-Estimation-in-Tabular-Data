# Quando é que estimar quantis compensa?

[Notebook executado](projeto_quantis_portugal.ipynb) · [Relatório](report/estudo.pdf) · [Fonte LaTeX](report/estudo.tex)

Comparamos oito modelos de previsão em quatro casos portugueses. O notebook mostra os resultados e o relatório explica os métodos, os limites das comparações e as decisões de compra e reserva de energia.

Usamos o **CRPS aproximado** em 19 quantis de P05 a P95. Para o intervalo P10–P90, medimos cobertura (PICP), largura média (MPIW) e *interval score* (IS). Os valores devem ser comparados dentro de cada caso.

## Reproduzir

Na raiz do repositório, com Python 3.11 ou superior, cria o ambiente e abre o notebook.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab projeto_quantis_portugal.ipynb
```

Seleciona o kernel do ambiente e executa todas as células por ordem. O treino em CPU demora alguns minutos. Os quatro ficheiros em `inputs/` permitem correr a experiência sem descarregar dados.

Para executar pelo terminal e recompilar o PDF com Tectonic, usa os comandos seguintes. O notebook gera as tabelas e figuras em `report/generated/`. Se alterares os dados ou os modelos, revê também os valores citados no texto do relatório.

```bash
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 projeto_quantis_portugal.ipynb
tectonic report/estudo.tex
```

## Dados

- [E-REDES, consumo total nacional](https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/) · CC BY 4.0. Agregação horária de quatro leituras de 15 minutos, de janeiro de 2023 a dezembro de 2026.
- INE, [rendas](https://www.ine.pt/xurl/indx/0014773/PT) e [vendas](https://www.ine.pt/xurl/indx/0012254/PT) · CC BY 4.0. Medianas por geografia e ano na Área Metropolitana do Porto. A estimativa de renda usa o preço de venda do próprio ano.
- [Porto Digital, ruído urbano de 2024](https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level) · CC0. Nível sonoro equivalente por hora e sensor, com duas horas consecutivas de histórico.
- [SNS, atendimentos em urgência hospitalar](https://transparencia.sns.gov.pt/explore/dataset/atendimentos-por-tipo-de-urgencia-hospitalar-link/). Atendimentos mensais por ULS, de janeiro de 2013 a setembro de 2026. O portal publica totais acumulados no ano e os hospitais anteriores a 2024 são ligados à ULS que os integrou.

Opcionalmente, `.venv/bin/python src/data.py` substitui os recortes em `inputs/` a partir dos originais em `data/` e `~/.cache/porto-quantile-regression/`, descarregando os que faltarem. As fontes podem rever as séries.

## Testes

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```
