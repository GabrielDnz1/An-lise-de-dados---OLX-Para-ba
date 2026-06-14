import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="Detecção de Anomalias — OLX PB",
    page_icon="🚨",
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

CORES_CLASS = {
    "Oportunidade":     "#4fc3f7",
    "Mercado":          "#bdbdbd",
    "Sobrepreço":       "#ffb74d",
    "Forte sobrepreço": "#ef5350",
}


@st.cache_resource
def detectar():
    d = df[["tipo", "cidade", "bairro", "preco", "area_m2", "quartos", "banheiros", "garagens"]].copy()
    d = d.dropna(subset=["preco", "area_m2", "quartos", "banheiros", "garagens"])
    d = d[d["area_m2"] > 0].copy()
    d["bairro"] = d["bairro"].replace("", "(não identificado)")

    d["preco_m2"] = d["preco"] / d["area_m2"]

    # Desvio em relação à mediana do grupo (tipo + cidade)
    med_grupo = d.groupby(["tipo", "cidade"])["preco_m2"].transform("median")
    d["desvio_pct"] = (d["preco_m2"] - med_grupo) / med_grupo * 100

    # Isolation Forest detecta comportamento incomum em relação aos demais
    X = d[["preco", "preco_m2", "area_m2", "quartos", "banheiros", "garagens"]].values
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42)
    d["anomalia"] = iso.fit_predict(X)  # -1 = anômalo

    # Classificação combinada: desvio de mercado + sinal do Isolation Forest
    d["classificacao"] = "Mercado"
    d.loc[d["desvio_pct"] <= -20, "classificacao"] = "Oportunidade"
    d.loc[d["desvio_pct"] >= 25,  "classificacao"] = "Sobrepreço"
    d.loc[(d["desvio_pct"] >= 35) & (d["anomalia"] == -1), "classificacao"] = "Forte sobrepreço"

    return d


df_anom = detectar()


# ── Interface ──────────────────────────────────────────────────────────────────

st.title("🚨 Detecção de Anomalias de Preço")
st.markdown(
    "O **Isolation Forest** identifica imóveis com preço fora do padrão do mercado, "
    "gerando alertas de **oportunidade de compra** ou **sobrepreço**."
)
st.divider()

contagens = df_anom["classificacao"].value_counts()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total analisado", f"{len(df_anom):,}")
m2.metric("🔵 Oportunidade",     f"{contagens.get('Oportunidade', 0):,}")
m3.metric("🟡 Sobrepreço",       f"{contagens.get('Sobrepreço', 0):,}")
m4.metric("🔴 Forte sobrepreço", f"{contagens.get('Forte sobrepreço', 0):,}")

st.divider()

# Filtros
st.sidebar.header("Filtros")
cidades_disp = sorted([c for c in df_anom["cidade"].dropna().unique() if c])
cidade_f = st.sidebar.selectbox("Cidade", ["Todas"] + cidades_disp)
tipos_disp = sorted([t for t in df_anom["tipo"].dropna().unique() if t])
tipo_f = st.sidebar.selectbox("Tipo de imóvel", ["Todos"] + tipos_disp)
apenas_anom = st.sidebar.checkbox("Apenas anomalias (Isolation Forest)")
classes_f = st.sidebar.multiselect(
    "Classificação",
    list(CORES_CLASS.keys()),
    default=list(CORES_CLASS.keys()),
)

filtro = df_anom.copy()
if cidade_f != "Todas":
    filtro = filtro[filtro["cidade"] == cidade_f]
if tipo_f != "Todos":
    filtro = filtro[filtro["tipo"] == tipo_f]
if apenas_anom:
    filtro = filtro[filtro["anomalia"] == -1]
if classes_f:
    filtro = filtro[filtro["classificacao"].isin(classes_f)]

st.subheader(f"Mapa de preços — {len(filtro):,} imóveis")

fig = px.scatter(
    filtro[filtro["preco"] <= 3_500_000],
    x="area_m2",
    y="preco",
    color="classificacao",
    color_discrete_map=CORES_CLASS,
    hover_data=["tipo", "cidade", "bairro", "preco_m2", "desvio_pct"],
    labels={
        "area_m2": "Área (m²)",
        "preco": "Preço (R$)",
        "classificacao": "Classificação",
        "preco_m2": "Preço/m²",
        "desvio_pct": "Desvio da mediana (%)",
    },
    opacity=0.65,
    category_orders={"classificacao": list(CORES_CLASS.keys())},
)
fig.update_traces(marker=dict(size=5))
fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02))
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Imóveis classificados")

tabela = filtro[[
    "tipo", "cidade", "bairro", "area_m2", "quartos",
    "preco", "preco_m2", "desvio_pct", "classificacao",
]].copy().rename(columns={
    "tipo":          "Tipo",
    "cidade":        "Cidade",
    "bairro":        "Bairro",
    "area_m2":       "Área (m²)",
    "quartos":       "Quartos",
    "preco":         "Preço (R$)",
    "preco_m2":      "Preço/m²",
    "desvio_pct":    "Desvio (%)",
    "classificacao": "Classificação",
})
tabela["Preço (R$)"] = tabela["Preço (R$)"].apply(lambda x: f"R$ {x:,.0f}")
tabela["Preço/m²"]   = tabela["Preço/m²"].apply(lambda x: f"R$ {x:,.0f}")
tabela["Desvio (%)"] = tabela["Desvio (%)"].apply(lambda x: f"{x:+.1f}%")
tabela["Área (m²)"]  = tabela["Área (m²)"].apply(lambda x: f"{x:.0f} m²")

st.dataframe(tabela.reset_index(drop=True).head(300), use_container_width=True)
