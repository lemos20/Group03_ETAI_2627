# ETAI | Ponto de partida comum: classificadores sem tuning

Esta branch (`feature/shared-models-untuned-baseline`) serve como base de trabalho para os quatro membros. Foi criada a partir de `feature/xgboost-classification-tuning` para preservar a integração existente de XGBoost, AdaBoost e Gradient Boosting, **sem fazer merge em `main`**.

## Modelos de trabalho (4 famílias)

| Responsável (a acordar) | Chave no `config.yaml` | Implementação |
| --- | --- | --- |
| A | `gradient_boosting` | `GradientBoostingClassifier` |
| B | `hist_gradient_boosting` | `HistGradientBoostingClassifier` |
| C | `adaboost` | `AdaBoostClassifier` com `DecisionTreeClassifier` |
| D | `xgboost` | `XGBClassifier` |

Os outros quatro modelos já configurados — `dummy`, `logistic_regression`, `decision_tree` e `random_forest` — **continuam disponíveis como referências** para cumprir e contextualizar a comparação global.

Os valores em `classification.baselines.*.params` são configurações iniciais fixas. **Não são resultados de otimização**. `tuning.enabled: false` mantém a execução `--cv` sem tuning. A infraestrutura de Optuna foi preservada para a fase seguinte, mas não é utilizada pela execução abaixo.

## Primeiro passo: obter a mesma baseline

Na raiz do projeto, em PowerShell ou terminal:

```bash
git fetch origin
git switch --track origin/feature/shared-models-untuned-baseline
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --baseline-cv
```

O último comando executa **todos os modelos configurados, sem tuning**, nos mesmos seis folds temporais e com os mesmos 90 dias de maturação de labels. A configuração partilhada já mantém a janela final de 2024 Q4 reservada. **Agora `python main.py` sem flags também executa as baselines temporais sem tuning**; `--cv` respeita `tuning.enabled`, enquanto `--baseline-cv` força sempre a comparação sem tuning. A avaliação final do holdout requer a opção explícita `python main.py --holdout` e não deve ser utilizada durante o desenvolvimento.

Não reportar resultados de experiências sintéticas nem inferir melhoria sem executar o pipeline nos dados do projeto.

## Segundo passo: experiências individuais (sem contaminar a comparação)

1. Cada colega cria uma branch a partir desta base, por exemplo `feature/gb-experiments`, `feature/hgb-experiments`, `feature/adaboost-experiments` ou `feature/xgb-experiments`.
2. Começa com o seu classificador e a baseline partilhada; regista os resultados por fold e a média/desvio-padrão.
3. Testa hipóteses fundamentadas: imputação (numérica/categórica, indicadores), escalamento quando fizer sentido, tratamento/seleção de features e parâmetros de complexidade. **Não fazer uma grelha combinatória enorme**.
4. Utiliza `build_pipeline` e `preprocessing_overrides` no `model_config` para experiências específicas sem alterar a configuração global dos restantes modelos.
5. Nunca ajustar imputers, encoders, scalers ou seletores sobre todos os dados antes da CV. Qualquer seleção de features aprendida tem de fazer parte do `Pipeline` e ser ajustada dentro do treino de cada fold.
6. Quando começarem a escolher configurações (incluindo preprocessing e feature selection), usar validação **interna temporal**. Manter as janelas exteriores para avaliar o procedimento escolhido e o holdout reservado.
7. Criar PRs com testes e relatório de experiências, dirigidos à branch partilhada, para revisão do grupo antes de integrar.

## Código da professora: o que foi aproveitado e o que ficou de fora

A fábrica central de estimadores, a função auxiliar de AdaBoost e `prep -> model` já estão presentes no repositório. **Não copiámos a fábrica inteira da professora**: o Oblique Random Forest tinha sido explicitamente removido do projeto; Gaussian Naive Bayes não faz parte das quatro famílias pedidas.

O `VoteSelector` e o passo opcional `select` do exemplo da professora **ainda não foram integrados nesta branch**. São candidatos a uma contribuição posterior e devem ser avaliados com testes e validação temporal, sem fuga de informação. Não é necessário implementá-los para estabelecer as baselines sem tuning.

## Formato mínimo do relatório de cada experiência

`commit | modelo | folds | pré-processamento | features/seleção | parâmetros | ROC-AUC média±dp | PR-AUC média±dp | F1 média±dp | tempo | observações`

A mesma versão dos dados, os mesmos folds e a mesma métrica principal devem ser usados em todas as comparações.
