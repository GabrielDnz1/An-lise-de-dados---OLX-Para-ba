import streamlit as st
from pathlib import Path
import pandas as pd

st.set_page_config(
    page_title="Análise OLX Paraíba",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 Análise do Mercado Imobiliário — OLX Paraíba")
st.markdown(
    "Coleta, limpeza e modelagem de **4.944 anúncios** da OLX Paraíba, "
    "transformando dados brutos em inteligência acionável para compra, venda e investimento."
)

st.divider()

# Estatísticas rápidas do dataset
_DATA = Path(__file__).parent / "data" / "dataset_olx_raw.csv"

@st.cache_data
def stats():
    df = pd.read_csv(_DATA, encoding="utf-8-sig")
    df.columns = [c.lstrip("﻿").strip() for c in df.columns]
    df["preco"]   = pd.to_numeric(df["preco"],   errors="coerce")
    df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
    return (
        len(df),
        df["preco"].dropna().median(),
        df["area_m2"].dropna().median(),
        df["cidade"].nunique() if "cidade" in df.columns else 0,
    )

total, med_preco, med_area, n_cidades = stats()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Anúncios coletados",  f"{total:,}")
c2.metric("Preço mediano",       f"R$ {med_preco:,.0f}")
c3.metric("Área mediana",        f"{med_area:.0f} m²")
c4.metric("Cidades",             n_cidades)

st.divider()

# Cards das análises
st.subheader("Análises disponíveis")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.markdown("#### 📈 Previsão de Preço")
        st.markdown(
            "Modelo **Gradient Boosting** que estima o valor de mercado de um imóvel "
            "com base em tipo, cidade, bairro, área e quantidade de cômodos."
        )
        st.caption("Análise preditiva · 7 features · R² > 0.80")

    with st.container(border=True):
        st.markdown("#### 🏘️ Segmentação de Mercado")
        st.markdown(
            "**K-Means** agrupa automaticamente os imóveis em perfis "
            "**Popular, Médio, Alto Padrão e Luxo** — sem rotulação manual."
        )
        st.caption("Análise preditiva · 4 clusters · StandardScaler")

    with st.container(border=True):
        st.markdown("#### 💰 Recomendação de Preço")
        st.markdown(
            "Calculadora que indica o **preço ideal de anúncio** com base na mediana "
            "do mercado local por tipo e cidade, refinada por Gradient Boosting."
        )
        st.caption("Análise prescritiva · faixa ±15%")

with col2:
    with st.container(border=True):
        st.markdown("#### 🚨 Detecção de Anomalias")
        st.markdown(
            "**Isolation Forest** identifica imóveis com preço fora do padrão, "
            "gerando alertas de *oportunidade de compra* ou *sobrepreço*."
        )
        st.caption("Análise prescritiva · 4 categorias")

    with st.container(border=True):
        st.markdown("#### 🏆 Ranking de Custo-Benefício")
        st.markdown(
            "Cruza preço mediano com área mediana por bairro em João Pessoa e "
            "ranqueia onde se compra **mais m² por real gasto**."
        )
        st.caption("Análise prescritiva · Isolation Forest + mediana por bairro")

st.divider()
st.caption("Ciência de Dados — Ian Antônio Soares dos Santos · Gabriel Augusto Diniz Barbosa · Gabriel Pedrosa Castro")
