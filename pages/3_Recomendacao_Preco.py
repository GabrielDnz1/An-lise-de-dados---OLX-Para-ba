import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(
    page_title="Recomendação de Preço — OLX PB",
    page_icon="💰",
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


@st.cache_resource
def treinar():
    d = df[["tipo", "cidade", "bairro", "quartos", "banheiros", "garagens", "area_m2", "preco"]].copy()
    d = d.dropna(subset=["tipo", "cidade", "preco"])
    d = d[(d["tipo"] != "") & (d["cidade"] != "")]

    d["bairro"] = d["bairro"].replace("", "Desconhecido")
    for col in ["quartos", "banheiros", "garagens", "area_m2"]:
        d[col] = d[col].fillna(-1)

    le_t, le_c = LabelEncoder(), LabelEncoder()
    d["te"] = le_t.fit_transform(d["tipo"])
    d["ce"] = le_c.fit_transform(d["cidade"])

    enc_bairro = d.groupby("bairro")["preco"].median()
    d["be"] = d["bairro"].map(enc_bairro).fillna(d["preco"].median())

    X = d[["te", "ce", "be", "quartos", "banheiros", "garagens", "area_m2"]].values
    y = d["preco"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=0.1,
        monotonic_cst=[0, 0, 1, 1, 1, 1, 1],
        random_state=42,
    )
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, y_pred)
    r2  = r2_score(y_te, y_pred)

    return model, le_t, le_c, enc_bairro, float(d["preco"].median()), mae, r2


model, le_t, le_c, enc_bairro, mediana_global, mae, r2 = treinar()


# ── Interface ──────────────────────────────────────────────────────────────────

st.title("💰 Recomendação de Preço de Anúncio")
st.markdown(
    "Informe as características do seu imóvel e o modelo estima o **preço ideal para anunciar** "
    "com base nos padrões reais de mercado da OLX Paraíba."
)
st.divider()

m1, m2, m3 = st.columns(3)
m1.metric("Imóveis analisados", f"{len(df):,}")
m2.metric("Erro médio do modelo (MAE)", f"R$ {mae:,.0f}")
m3.metric("R² do modelo", f"{r2:.2%}")

st.divider()
st.subheader("Características do imóvel")

c1, c2, c3 = st.columns(3)
tipo   = c1.selectbox("Tipo", sorted(TIPOS_VALIDOS))
cidades_disp = sorted([c for c in df["cidade"].dropna().unique() if c])
cidade = c2.selectbox("Cidade", cidades_disp)
bairros_disp = sorted([b for b in df[df["cidade"] == cidade]["bairro"].dropna().unique() if b])
bairro = c3.selectbox("Bairro", ["(não informado)"] + bairros_disp)

c4, c5, c6, c7 = st.columns(4)
area      = c4.number_input("Área (m²)", min_value=10, max_value=2_000, value=80)
quartos   = c5.slider("Quartos",   0, 10, 2)
banheiros = c6.slider("Banheiros", 0, 10, 1)
garagens  = c7.slider("Garagens",  0,  6, 1)

if st.button("Calcular preço recomendado →", type="primary"):
    tipo_enc   = int(le_t.transform([tipo])[0]) if tipo in le_t.classes_ else 0
    cidade_enc = int(le_c.transform([cidade])[0]) if cidade in le_c.classes_ else 0
    bairro_key = bairro if bairro != "(não informado)" else "Desconhecido"
    bairro_enc = float(enc_bairro.get(bairro_key, mediana_global))

    X_in = np.array([[tipo_enc, cidade_enc, bairro_enc, quartos, banheiros, garagens, area]])
    preco_pred = float(model.predict(X_in)[0])
    faixa_min  = preco_pred * 0.85
    faixa_max  = preco_pred * 1.15

    st.divider()
    st.success("Recomendação calculada com base nos padrões reais do mercado local.")

    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.metric("Preço recomendado", f"R$ {preco_pred:,.0f}")
        st.markdown("**Faixa sugerida para anúncio (±15%):**")
        st.markdown(f"**R$ {faixa_min:,.0f}  —  R$ {faixa_max:,.0f}**")

        grupo = df[(df["tipo"] == tipo) & (df["cidade"] == cidade)]
        if len(grupo) > 3:
            med_grupo = float(grupo["preco"].median())
            med_m2    = float((grupo["preco"] / grupo["area_m2"]).median())
            st.divider()
            st.caption(f"Mediana de mercado — {tipo} em {cidade}")
            st.markdown(f"**Preço mediano:** R$ {med_grupo:,.0f}")
            st.markdown(f"**Preço/m² mediano:** R$ {med_m2:,.0f}/m²")
            st.markdown(f"**Referência para {area} m²:** R$ {med_m2 * area:,.0f}")

            fig_bar = go.Figure()
            fig_bar.add_bar(
                x=["Mediana do mercado", "Modelo (GBR)"],
                y=[med_grupo, preco_pred],
                marker_color=["#64b5f6", "#ffb74d"],
                text=[f"R$ {med_grupo:,.0f}", f"R$ {preco_pred:,.0f}"],
                textposition="outside",
            )
            fig_bar.update_layout(
                showlegend=False,
                yaxis=dict(title="Preço (R$)"),
                margin=dict(t=10, b=10, l=10, r=10),
                height=240,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        comparaveis = df[
            (df["tipo"] == tipo) &
            (df["cidade"] == cidade) &
            (df["area_m2"].between(area * 0.6, area * 1.6))
        ].copy()

        if len(comparaveis) > 0:
            st.caption(f"{len(comparaveis):,} imóveis comparáveis em {cidade}")
            fig_scatter = px.scatter(
                comparaveis[comparaveis["preco"] <= preco_pred * 3],
                x="area_m2",
                y="preco",
                hover_data=["bairro", "quartos", "banheiros"],
                labels={"area_m2": "Área (m²)", "preco": "Preço (R$)"},
                color_discrete_sequence=["#64b5f6"],
                opacity=0.55,
            )
            fig_scatter.add_scatter(
                x=[area], y=[preco_pred],
                mode="markers",
                marker=dict(color="#ffb74d", size=14, symbol="star"),
                name="Seu imóvel",
            )
            fig_scatter.add_hrect(
                y0=faixa_min, y1=faixa_max,
                fillcolor="#ffb74d", opacity=0.07,
                line_width=0,
            )
            fig_scatter.update_layout(legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Nenhum imóvel comparável encontrado para exibir.")
