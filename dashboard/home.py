"""
Dashboard do projeto de Detecção de Fraude em Cartão de Crédito.

Este app é totalmente autocontido: os números exibidos são os resultados reais,
obtidos nos notebooks do projeto (EDA, modelagem e teste com undersampling).
Não é necessário o dataset bruto nem o pipeline treinado para executar o app.
"""

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO DA PÁGINA
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Detecção de Fraude • Cartão de Crédito",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# PALETA, TIPOGRAFIA E ESTILO  (modo escuro)
# ---------------------------------------------------------------------------
TEAL_DARK = "#5FE0CE"
TEAL = "#3FCBB8"
TEAL_LIGHT = "#3E8C82"
TEAL_PALE = "#15302B"
CORAL = "#FF7A5C"
CORAL_DARK = "#FF9478"
CORAL_PALE = "#3A2018"
INK = "#E9F2EF"
MUTED = "#93A6A1"
BG = "#0E1614"
CARD = "#162420"
BORDER = "#273933"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: {INK};
    }}
    .stApp {{
        background-color: {BG};
    }}
    h1, h2, h3 {{
        font-family: 'Sora', sans-serif !important;
        color: {TEAL_DARK} !important;
        font-weight: 700 !important;
    }}
    p, li, span, label {{
        color: {INK};
    }}
    .block-container {{
        padding-top: 2rem;
        max-width: 1180px;
    }}

    /* Abas */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
        border-bottom: 1px solid {BORDER};
    }}
    .stTabs [data-baseweb="tab"] {{
        font-family: 'Sora', sans-serif;
        font-weight: 600;
        font-size: 0.92rem;
        color: {MUTED};
        padding: 10px 16px;
    }}
    .stTabs [aria-selected="true"] {{
        color: {TEAL_DARK} !important;
        border-bottom: 2px solid {TEAL_DARK} !important;
    }}

    /* Caixas de destaque */
    .info-box {{
        background: {TEAL_PALE};
        border-left: 4px solid {TEAL};
        border-radius: 10px;
        padding: 16px 20px;
        margin: 12px 0 20px 0;
        font-size: 0.95rem;
    }}
    .alert-box {{
        background: {CORAL_PALE};
        border-left: 4px solid {CORAL};
        border-radius: 10px;
        padding: 16px 20px;
        margin: 12px 0 20px 0;
        font-size: 0.95rem;
    }}
    .pill {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        background: {TEAL_PALE};
        color: {TEAL_DARK};
        border: 1px solid {TEAL_LIGHT};
        border-radius: 999px;
        padding: 4px 12px;
        margin: 3px 4px 3px 0;
    }}
    hr {{
        border-color: {BORDER};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# HELPERS DE FORMATAÇÃO (padrão brasileiro)
# ---------------------------------------------------------------------------
def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def fmt_num(x: float, decimals: int = 3) -> str:
    return f"{x:.{decimals}f}".replace(".", ",")


def fmt_pct(x: float, decimals: int = 2) -> str:
    return f"{x * 100:.{decimals}f}".replace(".", ",") + "%"


def metric_card(label: str, value: str, sublabel: str = "", color: str = TEAL_DARK):
    html = (
        f'<div style="background:{CARD}; border:1px solid {BORDER}; border-radius:14px; '
        f'padding:16px 18px; height:100%;">'
        f'<div style="font-family:\'Inter\'; font-size:0.74rem; color:{MUTED}; '
        f'text-transform:uppercase; letter-spacing:0.05em;">{label}</div>'
        f'<div style="font-family:\'JetBrains Mono\'; font-size:1.7rem; font-weight:700; '
        f'color:{color}; margin-top:4px; line-height:1.1;">{value}</div>'
        f'<div style="font-family:\'Inter\'; font-size:0.8rem; color:{MUTED}; margin-top:4px;">{sublabel}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def base_layout(fig: go.Figure, height: int = 420):
    fig.update_layout(
        height=height,
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        font_family="Inter",
        font_color=INK,
        margin=dict(l=10, r=10, t=50, b=10),
        title_font_family="Sora",
        title_font_color=TEAL_DARK,
        title_font_size=18,
    )
    fig.update_xaxes(linecolor=BORDER, zerolinecolor=BORDER, tickfont_color=MUTED)
    fig.update_yaxes(linecolor=BORDER, zerolinecolor=BORDER, tickfont_color=MUTED)
    return fig


# ---------------------------------------------------------------------------
# DADOS DO PROJETO (resultados reais extraídos dos notebooks)
# ---------------------------------------------------------------------------
N_TOTAL = 284_807
N_NORMAL = 284_315
N_FRAUDE = 492
PCT_FRAUDE = N_FRAUDE / N_TOTAL
RAZAO = round(N_NORMAL / N_FRAUDE)  # ~578 transações normais para 1 fraude

# EDA / tratamento dos dados
VARS_REMOVIDAS_MW = ["V13", "V15", "V22", "V25"]
N_LINHAS_ANTES = 284_807
N_LINHAS_DEPOIS = 256_580
N_NORMAL_ANTES = 284_315
N_NORMAL_DEPOIS = 256_088
N_FRAUDE_DEPOIS = 492  # nenhuma fraude removida
N_COLUNAS_DEPOIS = 26  # variáveis preditoras (sem contar o target)

# Comparação de modelos (5-fold StratifiedKFold, sem amostragem — peso de classe)
MODELOS = {
    "DummyClassifier": dict(auprc=0.0019, precision=0.0, recall=0.0, f1=0.0, accuracy=0.9962),
    "LGBMClassifier": dict(auprc=0.0330, precision=0.0370, recall=0.8678, f1=0.0696, accuracy=0.9307),
    "DecisionTreeClassifier": dict(auprc=0.6109, precision=0.7985, recall=0.7642, f1=0.7808, accuracy=0.9992),
    "LogisticRegression": dict(auprc=0.7132, precision=0.0816, recall=0.9187, f1=0.1497, accuracy=0.9798),
    "KNeighborsClassifier": dict(auprc=0.8188, precision=0.9455, recall=0.7642, f1=0.8445, accuracy=0.9995),
    "XGBClassifier": dict(auprc=0.8900, precision=0.9498, recall=0.8476, f1=0.8953, accuracy=0.9996),
}
MODELO_VENCEDOR = "XGBClassifier"

# Redução de variáveis via permutation importance
N_VARS_TOTAL = 26
N_VARS_REDUZIDO = 9
VARS_MANTIDAS = ["V3", "V4", "V10", "V11", "V12", "V14", "V26", "V28", "Amount"]
AUPRC_26_VARS = 0.8900
AUPRC_9_VARS = 0.8723

# GridSearchCV (sobre o modelo com 9 variáveis)
GRID_BEST_PARAMS = {
    "max_depth": 10,
    "subsample": 1.0,
    "colsample_bytree": 0.8,
    "reg_lambda": 2,
    "reg_alpha": 0,
}
GRID_RESULT = dict(auprc=0.8808, precision=0.9276, recall=0.8313, f1=0.8762, accuracy=0.9996)

# Comparação com / sem RUS (mesmo modelo XGBoost, 26 variáveis, sem tuning)
SEM_RUS = dict(auprc=0.8900, precision=0.9498, recall=0.8476, f1=0.8953)
COM_RUS = dict(auprc=0.7642, precision=0.0547, recall=0.9370, f1=0.1033)


# ---------------------------------------------------------------------------
# CABEÇALHO / HERO
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom:0;">
        <span style="font-size:1.6rem;">🛡️</span>
        <span style="font-family:'Sora'; font-size:0.85rem; font-weight:600; color:{TEAL};
                     letter-spacing:0.08em; text-transform:uppercase;">
            Projeto de Machine Learning · Classificação
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("# Detecção de Fraude em Cartão de Crédito")
st.markdown(
    f"""
    <p style="font-size:1.05rem; color:{MUTED}; max-width:760px; margin-top:-6px;">
        Um modelo de Machine Learning para encontrar as poucas transações fraudulentas
        escondidas em meio a centenas de milhares de transações legítimas — o desafio
        central deste projeto é o <b>desbalanceamento severo</b> entre as classes.
    </p>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
with col_a:
    metric_card("Transações analisadas", fmt_int(N_TOTAL), "no dataset original")
with col_b:
    metric_card("Transações fraudulentas", fmt_int(N_FRAUDE), fmt_pct(PCT_FRAUDE) + " do total", color=CORAL_DARK)
with col_c:
    metric_card("Proporção", f"{RAZAO} : 1", "transações normais para cada 1 fraude", color=TEAL_DARK)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# ABAS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🧭  O Problema",
        "🔬  Tratamento dos Dados",
        "🤖  Modelos & Resultados",
        "⚖️  Testando o Undersampling (RUS)",
        "📌  Conclusões",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1 — O PROBLEMA
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("### Por que detectar fraude é mais difícil do que parece")
    st.markdown(
        """
        O dataset usado é uma base pública e bastante conhecida ([Kaggle —
        Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)),
        com transações realizadas por cartão de crédito ao longo de dois dias.
        À primeira vista, parece um problema de classificação como qualquer outro —
        só que **menos de 2 em cada 1.000 transações são fraude**.
        """
    )

    col1, col2 = st.columns([1.3, 1])
    with col1:
        fig = go.Figure()
        fig.add_bar(
            x=["Transações normais", "Transações fraudulentas"],
            y=[N_NORMAL, N_FRAUDE],
            marker_color=[TEAL, CORAL],
            text=[
                f"{fmt_int(N_NORMAL)}  ({fmt_pct(1 - PCT_FRAUDE)})",
                f"{fmt_int(N_FRAUDE)}  ({fmt_pct(PCT_FRAUDE)})",
            ],
            textposition="outside",
            textfont=dict(family="JetBrains Mono", size=13),
        )
        fig.update_yaxes(type="log", title="Quantidade (escala logarítmica)", gridcolor=BORDER)
        fig.update_xaxes(title=None)
        fig.update_layout(title="Distribuição das classes", showlegend=False)
        base_layout(fig, height=380)
        st.plotly_chart(fig, width='stretch')
        st.caption(
            "Escala logarítmica no eixo Y — em escala normal, a barra de fraude "
            "seria praticamente invisível ao lado da barra de transações normais."
        )

    with col2:
        st.markdown(
            f"""
            <div class="alert-box">
                <b>⚠️ A armadilha da acurácia</b><br><br>
                Um modelo "burro" que <b>nunca prevê fraude</b> (chamado de
                <code>DummyClassifier</code>) já acerta <b>{fmt_pct(MODELOS['DummyClassifier']['accuracy'])}</b>
                das vezes — simplesmente porque a grande maioria das transações
                realmente não é fraude.<br><br>
                Esse modelo, porém, é completamente inútil: ele nunca identifica
                uma fraude real. É por isso que <b>acurácia não é uma métrica confiável
                aqui</b> — usamos outras, explicadas abaixo.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Métricas que realmente importam num cenário como esse")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            f"""
            <div class="info-box" style="min-height:150px;">
            <b>Precision (Precisão)</b><br>
            Das transações que o modelo <i>aponta</i> como fraude, quantas
            realmente são? Precisão baixa = muitos falsos alarmes.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            f"""
            <div class="info-box" style="min-height:150px;">
            <b>Recall (Sensibilidade)</b><br>
            Das fraudes que realmente aconteceram, quantas o modelo
            conseguiu identificar? Recall baixo = fraudes passando despercebidas.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            f"""
            <div class="info-box" style="min-height:150px;">
            <b>AUPRC (Área sob a curva Precision-Recall)</b><br>
            Resume o equilíbrio entre as duas métricas acima. É a métrica
            principal usada neste projeto para comparar os modelos.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# TAB 2 — TRATAMENTO DOS DADOS
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("### Como os dados foram preparados")
    st.markdown(
        """
        Por confidencialidade, a maior parte das colunas originais não é
        disponibilizada — em vez disso, temos `V1` a `V28`, resultado de uma
        transformação estatística (PCA) sobre as variáveis originais. Isso
        significa que não sabemos exatamente o que cada uma representa, mas
        ainda podemos usá-las para identificar padrões.
        """
    )

    st.markdown("#### 1. Removendo variáveis que não ajudam a diferenciar fraude")
    st.markdown(
        f"""
        <div class="info-box">
        Foi aplicado um teste estatístico (Mann-Whitney) comparando, para cada
        variável, como ela se distribui entre transações normais e fraudulentas.
        Quatro variáveis mostraram distribuição praticamente igual nas duas
        classes — ou seja, <b>não ajudavam o modelo a diferenciar uma coisa da outra</b>
        — e foram descartadas:
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "".join(f'<span class="pill">{v}</span>' for v in VARS_REMOVIDAS_MW),
        unsafe_allow_html=True,
    )

    st.markdown("#### 2. Removendo valores atípicos — só do lado seguro")
    st.markdown(
        """
        Valores muito fora do padrão (outliers) foram removidos — mas
        **apenas entre as transações normais**. Se o mesmo filtro fosse
        aplicado às fraudes, o projeto perderia exemplos raros e valiosos
        da própria coisa que o modelo precisa aprender a reconhecer.
        """
    )

    col1, col2 = st.columns([1.3, 1])
    with col1:
        fig = go.Figure()
        fig.add_bar(
            name="Antes",
            x=["Normais", "Fraudulentas"],
            y=[N_NORMAL_ANTES, N_FRAUDE],
            marker_color=TEAL_LIGHT,
            text=[fmt_int(N_NORMAL_ANTES), fmt_int(N_FRAUDE)],
            textposition="outside",
        )
        fig.add_bar(
            name="Depois",
            x=["Normais", "Fraudulentas"],
            y=[N_NORMAL_DEPOIS, N_FRAUDE_DEPOIS],
            marker_color=TEAL_DARK,
            text=[fmt_int(N_NORMAL_DEPOIS), fmt_int(N_FRAUDE_DEPOIS)],
            textposition="outside",
        )
        fig.update_layout(
            title="Linhas antes x depois da remoção de outliers",
            barmode="group",
            legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
        )
        fig.update_yaxes(gridcolor=BORDER, title="Quantidade de linhas")
        base_layout(fig, height=380)
        fig.update_layout(margin=dict(b=70))
        st.plotly_chart(fig, width='stretch')
    with col2:
        metric_card(
            "Transações normais removidas",
            fmt_int(N_NORMAL_ANTES - N_NORMAL_DEPOIS),
            f"≈ {fmt_pct((N_NORMAL_ANTES - N_NORMAL_DEPOIS) / N_NORMAL_ANTES)} da classe majoritária",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        metric_card(
            "Fraudes removidas",
            "0",
            "todas as 492 fraudes foram preservadas",
            color=CORAL_DARK,
        )

    st.markdown("#### Dataset final")
    metric_card(
        "Linhas × Colunas após o tratamento",
        f"{fmt_int(N_LINHAS_DEPOIS)} × {N_COLUNAS_DEPOIS + 1}",
        f"{N_COLUNAS_DEPOIS} variáveis preditoras + 1 variável-alvo (Class)",
    )

# ---------------------------------------------------------------------------
# TAB 3 — MODELOS & RESULTADOS
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("### Como o desbalanceamento foi tratado nos modelos")
    st.markdown(
        """
        Em vez de duplicar ou remover dados, a estratégia principal foi dar
        **mais peso aos erros cometidos na classe rara** (fraude) durante o
        treinamento — assim o modelo é "punido" com mais força quando erra
        uma fraude do que quando erra uma transação normal. A validação foi
        feita com **5 divisões estratificadas** (StratifiedKFold), garantindo
        que a proporção de fraudes fosse mantida em cada divisão.
        """
    )

    st.markdown("#### Comparando 6 modelos diferentes")
    ordenado = sorted(MODELOS.items(), key=lambda kv: kv[1]["auprc"])
    nomes = [k.replace("Classifier", "") for k, _ in ordenado]
    valores = [v["auprc"] for _, v in ordenado]
    cores = [TEAL_DARK if k == MODELO_VENCEDOR else TEAL_LIGHT for k, _ in ordenado]

    fig = go.Figure(
        go.Bar(
            x=valores,
            y=nomes,
            orientation="h",
            marker_color=cores,
            text=[fmt_num(v, 3) for v in valores],
            textposition="outside",
            textfont=dict(family="JetBrains Mono"),
        )
    )
    fig.update_layout(title="AUPRC por modelo (maior é melhor)")
    fig.update_xaxes(range=[0, 1], gridcolor=BORDER, title="AUPRC")
    base_layout(fig, height=380)
    st.plotly_chart(fig, width='stretch')
    st.caption(
        "XGBoost (em destaque) teve o melhor equilíbrio entre identificar fraudes "
        "e evitar falsos alarmes."
    )

    st.markdown(f"#### Modelo vencedor: `{MODELO_VENCEDOR}`")
    m = MODELOS[MODELO_VENCEDOR]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("AUPRC", fmt_num(m["auprc"]), "métrica principal")
    with c2:
        metric_card("Precision", fmt_pct(m["precision"]), "acertos entre os alertas")
    with c3:
        metric_card("Recall", fmt_pct(m["recall"]), "fraudes capturadas")
    with c4:
        metric_card("F1-score", fmt_num(m["f1"]), "equilíbrio precision/recall")

    st.markdown("---")
    st.markdown("#### Simplificando o modelo: quantas variáveis são realmente necessárias?")
    st.markdown(
        """
        Usando uma técnica chamada *permutation importance* — que mede o quanto
        a performance cai quando cada variável é embaralhada — foi possível
        identificar quais delas o modelo realmente usa para decidir.
        """
    )
    col1, col2 = st.columns([1, 1.2])
    with col1:
        fig = go.Figure(
            go.Bar(
                x=["26 variáveis\n(todas)", "9 variáveis\n(selecionadas)"],
                y=[AUPRC_26_VARS, AUPRC_9_VARS],
                marker_color=[TEAL_LIGHT, TEAL_DARK],
                text=[fmt_num(AUPRC_26_VARS), fmt_num(AUPRC_9_VARS)],
                textposition="outside",
                textfont=dict(family="JetBrains Mono"),
            )
        )
        fig.update_layout(title="AUPRC: todas x apenas as mais importantes", showlegend=False)
        fig.update_yaxes(range=[0, 1], gridcolor=BORDER)
        base_layout(fig, height=350)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown(
            f"""
            <div class="info-box">
            Com apenas <b>{N_VARS_REDUZIDO} das {N_VARS_TOTAL} variáveis</b>, o modelo manteve
            quase a mesma performance (AUPRC {fmt_num(AUPRC_9_VARS)} vs. {fmt_num(AUPRC_26_VARS)}) —
            um modelo mais simples, mais rápido de treinar e mais fácil de explicar,
            com uma perda de performance mínima.
            </div>
            <b>Variáveis mantidas:</b><br>
            {''.join(f'<span class="pill">{v}</span>' for v in VARS_MANTIDAS)}
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### Ajuste fino (GridSearchCV)")
    st.markdown(
        """
        Por fim, foi feita uma busca por combinações de parâmetros do XGBoost
        (243 combinações testadas, 1.215 treinamentos no total) usando o modelo
        já simplificado com 9 variáveis, otimizando diretamente para o AUPRC.
        """
    )
    col1, col2 = st.columns([1, 1])
    with col1:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("AUPRC", fmt_num(GRID_RESULT["auprc"]))
        with c2:
            metric_card("Precision", fmt_pct(GRID_RESULT["precision"]))
        with c3:
            metric_card("Recall", fmt_pct(GRID_RESULT["recall"]))
        with c4:
            metric_card("F1-score", fmt_num(GRID_RESULT["f1"]))
    with col2:
        st.markdown(
            "<b>Melhores parâmetros encontrados:</b>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "".join(f'<span class="pill">{k} = {v}</span>' for k, v in GRID_BEST_PARAMS.items()),
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# TAB 4 — RUS
# ---------------------------------------------------------------------------
with tab4:
    st.markdown("### E se balanceássemos os dados em vez de usar pesos?")
    st.markdown(
        """
        Como exercício de comparação, o mesmo modelo (XGBoost) foi testado com
        outra estratégia de desbalanceamento: o **RandomUnderSampler (RUS)**.
        Em vez de dar mais peso aos erros na classe rara, essa técnica
        **descarta aleatoriamente** transações normais até equilibrar as
        proporções entre as classes em cada validação.
        """
    )

    metricas = ["AUPRC", "Precision", "Recall", "F1-score"]
    sem_rus_vals = [SEM_RUS["auprc"], SEM_RUS["precision"], SEM_RUS["recall"], SEM_RUS["f1"]]
    com_rus_vals = [COM_RUS["auprc"], COM_RUS["precision"], COM_RUS["recall"], COM_RUS["f1"]]

    fig = go.Figure()
    fig.add_bar(
        name="Com peso de classe (sem RUS)",
        x=metricas,
        y=sem_rus_vals,
        marker_color=TEAL_DARK,
        text=[fmt_num(v) for v in sem_rus_vals],
        textposition="outside",
        textfont=dict(family="JetBrains Mono"),
    )
    fig.add_bar(
        name="Com RUS (undersampling)",
        x=metricas,
        y=com_rus_vals,
        marker_color=CORAL,
        text=[fmt_num(v) for v in com_rus_vals],
        textposition="outside",
        textfont=dict(family="JetBrains Mono"),
    )
    fig.update_layout(
        title="XGBoost: com peso de classe x com undersampling",
        barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
    )
    fig.update_yaxes(range=[0, 1.05], gridcolor=BORDER)
    base_layout(fig, height=420)
    fig.update_layout(margin=dict(b=70))
    st.plotly_chart(fig, width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="info-box">
            <b>O que melhorou:</b> o recall subiu de
            {fmt_pct(SEM_RUS['recall'])} para {fmt_pct(COM_RUS['recall'])} — o modelo
            passou a capturar quase todas as fraudes.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="alert-box">
            <b>O que piorou bastante:</b> a precisão despencou de
            {fmt_pct(SEM_RUS['precision'])} para {fmt_pct(COM_RUS['precision'])} —
            ou seja, a enorme maioria dos alertas de fraude passou a ser falso alarme.
            O AUPRC, nossa métrica principal, caiu de {fmt_num(SEM_RUS['auprc'])} para
            {fmt_num(COM_RUS['auprc'])}.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        **Conclusão do experimento:** descartar tantas transações normais faz o
        modelo perder informação valiosa sobre como uma transação legítima se
        comporta — o que prejudica sua capacidade de diferenciar as duas classes
        de forma equilibrada. Para este problema específico, **dar peso às
        classes (sem descartar dados) funcionou melhor** do que balancear via
        amostragem.
        """
    )

# ---------------------------------------------------------------------------
# TAB 5 — CONCLUSÕES
# ---------------------------------------------------------------------------
with tab5:
    st.markdown("### O que este projeto mostrou")
    st.markdown(
        f"""
        - O dataset tem um desbalanceamento severo (apenas {fmt_pct(PCT_FRAUDE)} das
          transações são fraude) — métricas como **AUPRC** são essenciais nesse
          cenário, já que acurácia esconde o problema real.
        - Um teste estatístico simples já ajuda a descartar variáveis que não
          contribuem para diferenciar as classes.
        - Tratar outliers **somente na classe majoritária** preserva os raros
          exemplos de fraude, que são justamente o que o modelo precisa aprender.
        - **XGBoost com peso de classe** foi o modelo com melhor equilíbrio
          entre precisão e recall (AUPRC ≈ {fmt_num(AUPRC_26_VARS)}).
        - É possível simplificar o modelo para **9 variáveis** com perda de
          performance mínima — útil para interpretabilidade e velocidade.
        - **Undersampling (RUS)** aumenta o recall, mas o custo em precisão e
          AUPRC foi alto demais para este problema — dar peso às classes
          funcionou melhor.
        """
    )

    st.markdown("#### Possíveis próximos passos")
    st.markdown(
        """
        - Testar técnicas de oversampling como **SMOTE**, que cria exemplos
          sintéticos da classe minoritária em vez de descartar dados.
        - Explorar modelos de **detecção de anomalias** (não supervisionados),
          já que fraude pode ser vista como um desvio do padrão normal.
        - Ajustar o **limiar de decisão** (threshold) do modelo para equilibrar
          melhor o custo de um falso positivo x um falso negativo no negócio real.
        - Simular **monitoramento contínuo**, já que padrões de fraude tendem a
          mudar com o tempo (concept drift).
        """
    )

    st.markdown("---")
    st.markdown(
        f"""
        <p style="color:{MUTED}; font-size:0.88rem;">
        Dataset: <a href="https://www.kaggle.com/mlg-ulb/creditcardfraud" target="_blank">
        Kaggle — Credit Card Fraud Detection</a> · Projeto e notebooks completos em
        <a href="https://github.com/enrikgomes" target="_blank">github.com/enrikgomes</a>
        </p>
        """,
        unsafe_allow_html=True,
    )
