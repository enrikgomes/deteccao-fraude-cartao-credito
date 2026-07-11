from pathlib import Path


PASTA_PROJETO = Path(__file__).resolve().parents[2]

PASTA_DADOS = PASTA_PROJETO / "dados"

DADOS_ORIGINAIS = PASTA_DADOS / "creditcard.zip"
DADOS_TRATADOS = PASTA_DADOS / "creditcard.parquet"
