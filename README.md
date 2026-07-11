# 🛡️ Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning para identificar transações fraudulentas em um dataset real de cartão de crédito, com **desbalanceamento severo entre as classes** (apenas 0,17% das transações são fraude). Desenvolvido como parte da especialização em Data Science (Hashtag Treinamentos) e adaptado como peça de portfólio.

> 📊 Este projeto inclui um dashboard interativo (Streamlit) com a análise completa — veja a seção [Como reproduzir](#como-reproduzir) para rodá-lo localmente.

---

## O problema

Em um dataset com 284.807 transações, apenas 492 são fraudulentas — uma proporção de **578 transações normais para cada 1 fraude**. Esse desbalanceamento severo torna métricas comuns (como acurácia) praticamente inúteis: um modelo que nunca prevê fraude já acerta 99,6% das vezes, e ainda assim é completamente inútil.

O projeto percorre todo o ciclo de um problema de classificação desbalanceada:

1. **Análise exploratória** — entender a distribuição das variáveis e o tamanho real do desbalanceamento;
2. **Seleção estatística de variáveis** — teste de Mann-Whitney para descartar variáveis pouco informativas;
3. **Tratamento de outliers** — removidos apenas na classe majoritária, preservando os raros exemplos de fraude;
4. **Modelagem com peso de classe** — comparação entre 6 modelos, ajuste fino do melhor (XGBoost);
5. **Modelagem com undersampling (RUS)** — mesma comparação, agora balanceando via amostragem, para entender o trade-off entre as duas abordagens.

## Principais resultados

| Modelo | AUPRC | Precision | Recall | F1 |
|---|---|---|---|---|
| DummyClassifier (referência) | 0,002 | – | – | – |
| LogisticRegression | 0,713 | 0,082 | 0,919 | 0,150 |
| DecisionTreeClassifier | 0,611 | 0,798 | 0,764 | 0,781 |
| LGBMClassifier | 0,033 | 0,037 | 0,868 | 0,070 |
| KNeighborsClassifier | 0,819 | 0,946 | 0,764 | 0,845 |
| **XGBClassifier (vencedor)** | **0,890** | **0,950** | **0,848** | **0,895** |

- Com apenas **9 das 26 variáveis** (selecionadas por permutation importance), o modelo manteve quase a mesma performance (AUPRC 0,872 vs. 0,890) — uma versão mais simples e rápida, com perda mínima.
- **Undersampling (RUS)** aumentou o recall (84,8% → 93,7%), mas a precisão despencou (95,0% → 5,5%) e o AUPRC caiu de 0,890 para 0,764 — para este problema, **dar peso às classes funcionou melhor que descartar dados**.

Detalhes completos de cada etapa estão comentados nos notebooks e visualizados no dashboard.

## Estrutura do repositório

```
.
├── README.md
├── LICENSE
├── ambiente.yml
├── notebooks/
│   ├── 01-eg-eda.ipynb                    # análise exploratória e tratamento dos dados
│   ├── 02-eg-modelos.ipynb               # modelagem com peso de classe
│   ├── 03-eg-modelos-rus.ipynb           # modelagem com undersampling (RUS)
│   └── src/
│       ├── config.py                     # caminhos dos arquivos de dados
│       ├── models.py                     # funções de treino/validação (peso de classe)
│       ├── models_rus.py                 # funções de treino/validação (RUS)
│       ├── graficos.py                   # funções de visualização reutilizáveis
│       └── auxiliares.py
├── referencias/
│   └── 01_dicionario_de_dados.md         # descrição das colunas do dataset
├── dashboard/
│   ├── home.py                           # dashboard interativo (Streamlit)
│   └── requirements.txt
└── dados/                                 # não versionado — ver instruções abaixo
```

## Como reproduzir

**1. Clone o repositório e crie o ambiente:**
```bash
git clone https://github.com/enrikgomes/deteccao-fraude-cartao-credito.git
cd deteccao-fraude-cartao-credito
conda env create -f ambiente.yml
conda activate machine_learning
```

**2. Baixe os dados:**

Baixe o dataset no [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) e salve o `.zip` em `dados/`.

**3. Execute os notebooks, na ordem:**

Abra o JupyterLab a partir da pasta `notebooks/` (os notebooks importam funções de `src/` usando esse diretório como base) e execute, na ordem:

`01-eg-eda.ipynb` → `02-eg-modelos.ipynb` → `03-eg-modelos-rus.ipynb`

**4. Rode o dashboard:**
```bash
cd dashboard
pip install -r requirements.txt
streamlit run home.py
```

## Fonte dos dados

[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)

## Autor

**Enrik Gomes** — [GitHub](https://github.com/enrikgomes)

## Licença

Este projeto está sob a licença MIT — veja [LICENSE](LICENSE) para mais detalhes.
