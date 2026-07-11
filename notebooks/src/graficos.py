import matplotlib.pyplot as plt
import seaborn as sns

# Paleta de cores do projeto (mesma identidade visual usada no dashboard em Streamlit
# e nos demais notebooks)
TEAL_FORTE = "#0B5E59"
TEAL = "#137A72"
CORAL = "#E2614B"
AMBAR = "#F2B134"  # usado só no marcador de média, pra não se confundir com as caixas
AMBAR_ESCURO = "#8A5A12"

sns.set_theme(style="whitegrid", palette=[TEAL, CORAL])

PALETTE = "coolwarm"
SCATTER_ALPHA = 0.2


def plot_coeficientes(df_coefs, tituto="Coeficientes"):
    df_coefs.plot.barh(figsize=(10, 15), color=TEAL, legend=False)
    plt.title(tituto)
    plt.axvline(x=0, color=CORAL)
    plt.xlabel("Coeficientes")
    plt.show()


def plot_comparar_metricas_modelos(df_resultados):
    fig, axs = plt.subplots(4, 2, figsize=(9, 9), sharex=True)

    comparar_metricas = [
        "time_seconds",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_roc_auc",
        "test_average_precision",
    ]

    nomes_metricas = [
        "Tempo (s)",
        "Acurácia",
        "Acurácia balanceada",
        "F1",
        "Precisão",
        "Recall",
        "AUROC",
        "AUPRC",
    ]

    for ax, metrica, nome in zip(axs.flatten(), comparar_metricas, nomes_metricas):
        sns.boxplot(
            x="model",
            y=metrica,
            data=df_resultados,
            ax=ax,
            showmeans=True,
            color=TEAL,
            medianprops=dict(color="white"),
            meanprops=dict(
                marker="D",
                markerfacecolor=AMBAR,
                markeredgecolor=AMBAR_ESCURO,
                markersize=6,
            ),
            boxprops=dict(edgecolor=TEAL_FORTE),
            whiskerprops=dict(color=TEAL_FORTE),
            capprops=dict(color=TEAL_FORTE),
            flierprops=dict(markeredgecolor=CORAL),
        )
        ax.set_title(nome)
        ax.set_ylabel(nome)
        ax.tick_params(axis="x", rotation=90)

    plt.tight_layout()

    plt.show()
