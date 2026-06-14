import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="Ranking de Custo-Benefício — OLX PB",
    page_icon="🏆",
    layout="wide",
)

TIPOS_VALIDOS = ["Apartamento", "Casa", "Chácara", "Cobertura", "Galpão", "Kitnet", "Loft", "Loja"]

TIPO_KEYWORDS = {
    "Apartamento": ["apartamento", "apto", " ap ", "flat", "studio"],
    "Casa":        ["casa", "sobrado", "residência", "chalé", "bangalô"],
    "Chácara":     ["chácara", "sítio", "fazenda", "haras"],
    "Cobertura":   ["cobertura", "penthouse", "pent haus", "pent-haus"],
    "Galpão":      ["galpão", "armazém", "depósito", "barracão"],
    "Kitnet":      ["kitnet", "quitinete", "kit net"],
    "Loft":        ["loft"],
    "Loja":        ["loja", "ponto comercial", "sala comercial", "consultório"],
}

def inferir_tipo(texto: str) -> str:
    t = texto.lower()
    for tipo, palavras in TIPO_KEYWORDS.items():
        if any(p in t for p in palavras):
            return tipo
    return ""

BAIRROS_PB = [
    "Manaíra", "Tambaú", "Cabo Branco", "Bessa", "Jardim Oceania", "Intermares",
    "Bancários", "Altiplano", "Miramar", "Aeroclube", "Tambauzinho", "Portal do Sol",
    "Estados", "João Paulo II", "Muçumagro", "Jardim Camboinha", "Mangabeira",
    "Castelo Branco", "Funcionários", "Torre", "Cristo", "Expedicionários", "Brisamar",
    "Água Fria", "Valentina", "Roger", "Mandacaru", "Rangel", "Grotão", "Anatólia",
    "Planalto da Boa Esperança", "Centro", "Jardim 13 de Maio", "Jardim Luna",
    "Costa e Silva", "Penha", "Varjão", "Colinas do Sul", "Paratibe", "Jardim São Paulo",
    "Trincheiras", "Jaguaribe", "Ilha do Bispo", "Padre Zé", "Cuiá", "Mata do Buraquinho",
    "Catolé", "Alto Branco", "Centenário", "Liberdade", "Mirante", "Bodocongó",
    "Palmeira", "Cruzeiro", "Dinamérica", "Sandra Cavalcante",
    "Ponta de Campina", "Camboinha",
]
BAIRROS_PB.sort(key=len, reverse=True)

def extrair_bairro_titulo(titulo: str) -> str:
    t = titulo.lower()
    for bairro in BAIRROS_PB:
        if bairro.lower() in t:
            return bairro
    return ""


_DATA = Path(__file__).parent.parent / "data" / "dataset_olx_raw.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(_DATA, encoding="utf-8-sig")
    df.columns = [c.lstrip("﻿").strip() for c in df.columns]

    for col in ["preco", "area_m2", "quartos", "banheiros", "garagens"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["titulo", "descricao", "tipo", "bairro", "cidade"]:
        df[col] = df[col].fillna("").str.strip()

    mask_imovel = df["tipo"] == "Imóvel"
    texto = df.loc[mask_imovel, "titulo"] + " " + df.loc[mask_imovel, "descricao"]
    df.loc[mask_imovel, "tipo"] = texto.apply(inferir_tipo)
    df = df[df["tipo"].isin(TIPOS_VALIDOS)].copy()

    mask_sem_cidade = df["cidade"] == ""
    partes = df.loc[mask_sem_cidade, "bairro"].str.split(",")
    df.loc[mask_sem_cidade, "cidade"] = partes.str[0].str.split("Hoje").str[0].str.strip()
    df.loc[mask_sem_cidade, "bairro"] = (
        partes.str[1].str.split("Hoje").str[0].str.strip()
        if partes.str.len().gt(1).any() else ""
    )
    df["cidade"] = df["cidade"].str.split("Hoje").str[0].str.strip()
    df["bairro"] = df["bairro"].str.split("Hoje").str[0].str.strip()

    cidade_valida = df["cidade"].str.match(
        r"^[A-Za-záàãâéêíóôõúüçÁÀÃÂÉÊÍÓÔÕÚÜÇ][A-Za-záàãâéêíóôõúüçÁÀÃÂÉÊÍÓÔÕÚÜÇ\s]{2,}$", na=False
    )
    df.loc[~cidade_valida, "cidade"] = ""

    bairro_valido = df["bairro"].str.match(
        r"^[A-Za-záàãâéêíóôõúüçÁÀÃÂÉÊÍÓÔÕÚÜÇ][A-Za-záàãâéêíóôõúüçÁÀÃÂÉÊÍÓÔÕÚÜÇ\s\d°º]{2,}$", na=False
    )
    df.loc[~bairro_valido, "bairro"] = ""

    def normalizar_bairro(b):
        if not b:
            return ""
        b_low = b.lower()
        for bairro in BAIRROS_PB:
            if bairro.lower() in b_low:
                return bairro
        return b
    df["bairro"] = df["bairro"].apply(normalizar_bairro)

    mask_sem_bairro = df["bairro"] == ""
    df.loc[mask_sem_bairro, "bairro"] = (
        df.loc[mask_sem_bairro, "titulo"].apply(extrair_bairro_titulo)
    )

    texto_completo = df["titulo"].str.lower() + " " + df["descricao"].str.lower()
    df = df[~texto_completo.str.contains("repasse", na=False)]

    df = df[df["preco"].between(50_000, 20_000_000)]
    df = df[df["quartos"].fillna(0).between(0, 15)]
    df = df[df["banheiros"].fillna(0).between(0, 15)]
    df = df[df["garagens"].fillna(0).between(0, 10)]
    df = df[df["area_m2"].fillna(50).between(5, 2_000)]

    return df


df = load_data()


@st.cache_data
def calcular_ranking(cidade: str, tipo: str) -> pd.DataFrame:
    d = df[["tipo", "cidade", "bairro", "preco", "area_m2"]].copy()
    d = d.dropna(subset=["preco", "area_m2"])
    d = d[(d["area_m2"] > 0) & (d["bairro"] != "")]

    if cidade != "Todas":
        d = d[d["cidade"] == cidade]
    if tipo != "Todos":
        d = d[d["tipo"] == tipo]

    if len(d) < 10:
        return pd.DataFrame()

    d = d.copy()
    d["preco_m2"] = d["preco"] / d["area_m2"]

    # Isolation Forest remove anúncios com comportamento atípico antes do ranking
    X = d[["preco", "preco_m2", "area_m2"]].values
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    d["anomalia"] = iso.fit_predict(X)
    d_limpo = d[d["anomalia"] == 1].copy()

    # Mediana do preço/m² por bairro — ranking de custo-benefício
    ranking = (
        d_limpo.groupby("bairro")
        .agg(
            n_imoveis=("preco", "count"),
            preco_mediano=("preco", "median"),
            area_mediana=("area_m2", "median"),
            preco_m2_mediano=("preco_m2", "median"),
        )
        .reset_index()
    )
    ranking = ranking[ranking["n_imoveis"] >= 3].sort_values("preco_m2_mediano").reset_index(drop=True)

    if len(ranking) < 2:
        return pd.DataFrame()

    ranking.index = range(1, len(ranking) + 1)
    ranking.index.name = "Rank"
    return ranking


# ── Interface ──────────────────────────────────────────────────────────────────

st.title("🏆 Ranking de Custo-Benefício por Bairro")
st.markdown(
    "Cruza **preço mediano** com **área mediana** por bairro e ranqueia onde se compra "
    "**mais m² por real gasto**. Anomalias removidas pelo Isolation Forest antes do cálculo."
)
st.divider()

# Filtros
st.sidebar.header("Configurações")
cidades_disp = sorted([c for c in df["cidade"].dropna().unique() if c])
default_idx  = cidades_disp.index("João Pessoa") if "João Pessoa" in cidades_disp else 0
cidade_sel   = st.sidebar.selectbox("Cidade", cidades_disp, index=default_idx)
tipo_sel     = st.sidebar.selectbox("Tipo de imóvel", ["Todos"] + sorted(TIPOS_VALIDOS))

with st.spinner("Calculando ranking..."):
    ranking = calcular_ranking(cidade_sel, tipo_sel)

if ranking.empty:
    st.warning("Dados insuficientes para gerar o ranking com os filtros selecionados.")
    st.stop()

# Métricas
melhor = ranking.iloc[0]
pior   = ranking.iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Bairros ranqueados", len(ranking))
c2.metric(
    "🥇 Melhor custo-benefício",
    melhor["bairro"],
    f"R$ {melhor['preco_m2_mediano']:,.0f}/m²",
)
c3.metric(
    "🔴 Maior preço por m²",
    pior["bairro"],
    f"R$ {pior['preco_m2_mediano']:,.0f}/m²",
    delta_color="inverse",
)

st.divider()

# Gráfico de barras horizontal
titulo_graf = f"Preço mediano por m² — {cidade_sel}"
if tipo_sel != "Todos":
    titulo_graf += f" — {tipo_sel}"

fig = px.bar(
    ranking.reset_index(),
    y="bairro",
    x="preco_m2_mediano",
    orientation="h",
    color="preco_m2_mediano",
    color_continuous_scale=["#4fc3f7", "#ffb74d", "#ef5350"],
    labels={
        "bairro": "Bairro",
        "preco_m2_mediano": "Preço mediano por m² (R$)",
    },
    title=titulo_graf,
    text="preco_m2_mediano",
)
fig.update_traces(texttemplate="R$ %{text:,.0f}", textposition="outside")
fig.update_layout(
    yaxis=dict(autorange="reversed"),
    coloraxis_showscale=False,
    height=max(420, len(ranking) * 30),
    margin=dict(l=10, r=90, t=40, b=20),
)
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Tabela completa do ranking")
st.caption("Menor preço por m² = melhor custo-benefício (mais área por real investido).")

tabela = ranking.reset_index()[[
    "Rank", "bairro", "n_imoveis", "area_mediana", "preco_mediano", "preco_m2_mediano"
]].copy()
tabela.columns = ["Rank", "Bairro", "Imóveis", "Área Mediana", "Preço Mediano", "R$/m² Mediano"]
tabela["Área Mediana"]  = tabela["Área Mediana"].apply(lambda x: f"{x:.0f} m²")
tabela["Preço Mediano"] = tabela["Preço Mediano"].apply(lambda x: f"R$ {x:,.0f}")
tabela["R$/m² Mediano"] = tabela["R$/m² Mediano"].apply(lambda x: f"R$ {x:,.0f}")

st.dataframe(tabela, use_container_width=True, hide_index=True)
