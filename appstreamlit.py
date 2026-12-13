import pandas as pd
import streamlit as st
from statsbombpy import sb

st.set_page_config(page_title="Análise de Partidas - StatsBomb", layout="wide")
st.title("Análise de Partidas de Futebol")


@st.cache_data
def carregar_eventos(match_id: int) -> pd.DataFrame:
    return sb.events(match_id=match_id)


def stats_jogador(df: pd.DataFrame, player_name: str) -> dict:
    p_df = df[df["player"] == player_name]
    tackles = (
        int(((p_df["type"] == "Duel") & (p_df["duel_type"] == "Tackle")).sum())
        if "duel_type" in p_df.columns
        else int((p_df["type"] == "Duel").sum())
    )
    min_min = int(p_df["minute"].min()) if not p_df.empty and "minute" in p_df.columns else 0
    max_min = int(p_df["minute"].max()) if not p_df.empty and "minute" in p_df.columns else 0
    minutes_played = max(0, max_min - min_min + 1) if not p_df.empty else 0

    return {
        "Jogador": player_name,
        "Time": str(p_df["team"].iloc[0]) if not p_df.empty and "team" in p_df.columns else "-",
        "Minutos": minutes_played,
        "Passes": int((p_df["type"] == "Pass").sum()),
        "Finalizações": int((p_df["type"] == "Shot").sum()),
        "Desarmes": tackles,
    }


def tabela_jogadores(df: pd.DataFrame) -> pd.DataFrame:
    jogadores = sorted(df["player"].dropna().unique().tolist())
    if not jogadores:
        return pd.DataFrame()
    return pd.DataFrame([stats_jogador(df, nome) for nome in jogadores])


# --- Seleção da Partida ---
match_id = st.number_input("ID da Partida", min_value=1, value=3869685, step=1)
df_eventos = carregar_eventos(int(match_id))

if df_eventos.empty:
    st.warning("Nenhum evento encontrado para esse ID de partida.")
    st.stop()

df_stats = tabela_jogadores(df_eventos)
jogadores = df_stats["Jogador"].tolist() if not df_stats.empty else []

aba_eventos, aba_jogadores, aba_comparacao = st.tabs(
    ["Eventos & Filtros", "Estatísticas & Gráficos", "Comparar 2 Jogadores"]
)

# --- 1. Filtros de Eventos ---
with aba_eventos:
    st.subheader("Explorar Eventos da Partida")
    tipos_disponiveis = sorted(df_eventos["type"].dropna().unique().tolist())
    times_disponiveis = sorted(df_eventos["team"].dropna().unique().tolist()) if "team" in df_eventos.columns else []

    atalho_cartoes = st.checkbox("Mostrar apenas eventos com cartão (quando disponível)")

    c1, c2, c3 = st.columns(3)
    tipos_sel = c1.multiselect("Tipo de evento", tipos_disponiveis, default=[t for t in ["Shot", "Substitution", "Foul Committed"] if t in tipos_disponiveis])
    times_sel = c2.multiselect("Time", times_disponiveis, default=times_disponiveis)
    jogador_filtro = c3.selectbox("Jogador (opcional)", ["Todos"] + jogadores)

    filtrado = df_eventos.copy()
    if atalho_cartoes:
        tem_cartao = pd.Series(False, index=filtrado.index)
        for col in ["foul_committed_card", "bad_behaviour_card"]:
            if col in filtrado.columns:
                tem_cartao = tem_cartao | filtrado[col].notna()
        filtrado = filtrado[tem_cartao]
    elif tipos_sel:
        filtrado = filtrado[filtrado["type"].isin(tipos_sel)]

    if times_sel and "team" in filtrado.columns:
        filtrado = filtrado[filtrado["team"].isin(times_sel)]
    if jogador_filtro != "Todos" and "player" in filtrado.columns:
        filtrado = filtrado[filtrado["player"] == jogador_filtro]

    cols = [
        c for c in [
            "minute", "second", "team", "player", "type",
            "shot_outcome", "foul_committed_card", "bad_behaviour_card"
        ]
        if c in filtrado.columns
    ]
    st.caption(f"Total de eventos exibidos: {len(filtrado)}")
    st.dataframe(filtrado[cols], use_container_width=True, hide_index=True)

# --- 2. Tabela Interativa e Gráfico de Barras ---
with aba_jogadores:
    st.subheader("Tabela Interativa de Jogadores")
    st.dataframe(df_stats, use_container_width=True, hide_index=True)

    if not df_stats.empty:
        st.subheader("Gráfico de Barras por Métrica")
        metrica = st.selectbox("Escolha a métrica", ["Passes", "Finalizações", "Desarmes", "Minutos"])
        top_n = st.slider("Top jogadores", min_value=5, max_value=min(22, len(df_stats)), value=10)
        df_grafico = df_stats.sort_values(metrica, ascending=False).head(top_n).set_index("Jogador")
        st.bar_chart(df_grafico[metrica])

# --- 3. Comparação Direta Entre 2 Jogadores ---
with aba_comparacao:
    st.subheader("Comparação Direta Entre Dois Jogadores")
    if len(jogadores) >= 2:
        col_a, col_b = st.columns(2)
        p1 = col_a.selectbox("Jogador 1", jogadores, index=0)
        p2 = col_b.selectbox("Jogador 2", jogadores, index=1)

        s1 = stats_jogador(df_eventos, p1)
        s2 = stats_jogador(df_eventos, p2)

        for rotulo, chave in [
            ("Minutos", "Minutos"),
            ("Passes", "Passes"),
            ("Finalizações", "Finalizações"),
            ("Desarmes", "Desarmes"),
        ]:
            m1, m2 = st.columns(2)
            m1.metric(f"{p1} — {rotulo}", s1[chave])
            m2.metric(f"{p2} — {rotulo}", s2[chave])

        df_comp = pd.DataFrame([s1, s2]).set_index("Jogador")[["Passes", "Finalizações", "Desarmes", "Minutos"]]
        st.bar_chart(df_comp.T)