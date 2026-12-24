# Regressão quantílica vs. MSE — Projeto de APC

Comparação entre estimação de incerteza por regressão quantílica (perda *pinball* / QRF) e por bandas gaussianas a partir do MSE ($\hat{\mu}(x) + z_\tau \hat{\sigma}(x)$) em três casos portugueses: carga elétrica nacional (E-REDES), ruído urbano no Porto (CMP) e atendimentos em urgências (SNS).

## Estrutura

- `inputs/`: recortes compactos (`.csv.gz`) usados na experiência.
- `src/`:
  - `data.py`: carregamento, engenharia de atributos e partição temporal.
  - `models.py`: implementação dos 12 modelos (Linear, RF/QRF, LightGBM, CatBoost, MLP) e calibração.
  - `metrics.py`: perda *pinball*, cobertura, largura, *interval score* (Winkler), testes de Kupiec e Christoffersen, *bootstrap* por blocos e funções de custo.
  - `main.py`: treino em 1 núcleo de CPU, tabelas para o relatório e geração das figuras.
- `figuras/`: figuras finais (`.png`) usadas no relatório.
- `tests/`: testes unitários.

## Reproduzir

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\main.py            # treina tudo, imprime tabelas e gera figuras/
.venv\Scripts\python.exe src\main.py --figuras  # reutiliza cache em data/
.venv\Scripts\python.exe -m pytest -q
```

## Fontes de dados

- [E-REDES — Consumo Total Nacional](https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/)
- [Câmara Municipal do Porto — Ruído (2024)](https://dadosabertos.cm-porto.pt/dataset/urban-platform-noise-level)
- [SNS — Atendimentos por tipo de urgência hospitalar](https://transparencia.sns.gov.pt/explore/dataset/atendimentos-por-tipo-de-urgencia-hospitalar-link/)
