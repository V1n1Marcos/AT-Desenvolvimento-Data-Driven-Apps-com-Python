import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from statsbombpy import sb

MODELO = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Análise de Partidas - StatsBomb", layout="wide")
st.title("Análise de Partidas de Futebol (StatsBomb + Gemini)")


def obter_cliente_genai() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Defina a variável de ambiente GEMINI_API_KEY antes de usar a IA.")
        st.stop()
    return genai.Client(api_key=api_key)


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


@st.cache_data
def resumir_partida_ui(match_id: int) -> str:
    df = carregar_eventos(match_id)
    principais = df[df["type"].isin(["Goal", "Shot", "Substitution", "Foul Committed"])]
    cols = [c for c in ["minute", "team", "player", "type", "shot_outcome"] if c in principais.columns]
    dados = principais[cols].head(60).to_dict(orient="records")

    prompt = (
        "Faça um resumo curto, claro e amigável em português com base APENAS nestes eventos:\n"
        f"{dados}"
    )
    resp = obter_cliente_genai().models.generate_content(
        model=MODELO,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (resp.text or "").strip()


@st.cache_data
def narrar_partida_ui(match_id: int, estilo: str) -> str:
    df = carregar_eventos(match_id)
    principais = df[df["type"].isin(["Goal", "Shot", "Substitution", "Foul Committed"])]
    cols = [c for c in ["minute", "team", "player", "type", "shot_outcome"] if c in principais.columns]
    dados = principais[cols].head(60).to_dict(orient="records")

    instrucoes = {
        "formal": "Escreva de forma formal, sóbria e objetiva.",
        "humoristico": "Escreva de forma descontraída, leve e criativa, com bom humor, sem inventar fatos.",
        "tecnico": "Escreva com foco tático e técnico, analisando minutagem e ações registradas.",
    }
    prompt = (
        f"Crie uma narração em português baseada APENAS nestes eventos:\n{dados}\n\n"
        f"Estilo: {instrucoes[estilo]}\n"
        "Não invente nomes, placares ou lances fora dos dados."
    )
    resp = obter_cliente_genai().models.generate_content(
        model=MODELO,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.5 if estilo == "humoristico" else 0.2),
    )
    return (resp.text or "").strip()


def responder_agente(df: pd.DataFrame, pergunta: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Defina GEMINI_API_KEY para usar o agente."

    @tool
    def consultar_eventos(event_type: str, period: int | None = None, limit: int = 20) -> str:
        """Consulta eventos específicos ('Pass', 'Shot', 'Substitution', 'Foul Committed', 'Duel') opcionalmente por período (1 ou 2)."""
        sub = df[df["type"].astype(str).str.lower() == event_type.strip().lower()]
        if period is not None and "period" in sub.columns:
            sub = sub[sub["period"] == period]
        if sub.empty:
            return "Nenhum evento encontrado."
        cols = [c for c in ["minute", "period", "team", "player", "shot_outcome"] if c in sub.columns]
        return sub[cols].head(limit).to_string(index=False)

    @tool
    def comparar_jogadores(player_1: str, player_2: str) -> str:
        """Compara dois jogadores em passes, finalizações, finalizações no 1º tempo e desarmes."""
        def resumo_p(nome: str) -> dict:
            p = df[df["player"].astype(str).str.lower() == nome.strip().lower()]
            if p.empty:
                return {"encontrado": False, "nome": nome}
            tackles = (
                int(((p["type"] == "Duel") & (p["duel_type"] == "Tackle")).sum())
                if "duel_type" in p.columns
                else int((p["type"] == "Duel").sum())
            )
            shots_1t = int(((p["type"] == "Shot") & (p["period"] == 1)).sum()) if "period" in p.columns else 0
            return {
                "nome": str(p["player"].iloc[0]),
                "passes": int((p["type"] == "Pass").sum()),
                "finalizacoes": int((p["type"] == "Shot").sum()),
                "finalizacoes_1t": shots_1t,
                "desarmes": tackles,
            }

        return str({"jogador_1": resumo_p(player_1), "jogador_2": resumo_p(player_2)})

    llm = ChatGoogleGenerativeAI(model=MODELO, temperature=0.1, api_key=api_key)
    agente = create_agent(
        model=llm,
        tools=[consultar_eventos, comparar_jogadores],
        system_prompt="Responda em português usando as ferramentas sobre os dados da partida.",
    )
    out = agente.invoke({"messages": [{"role": "user", "content": pergunta}]})
    msgs = out.get("messages", [])
    return str(msgs[-1].content) if msgs else ""


# --- 1. Seleção da Partida ---
match_id = int(st.number_input("ID da Partida", min_value=1, value=3869685, step=1))
df_eventos = carregar_eventos(match_id)

if df_eventos.empty:
    st.warning("Nenhum evento encontrado para esse ID de partida.")
    st.stop()

df_stats = tabela_jogadores(df_eventos)
jogadores = df_stats["Jogador"].tolist() if not df_stats.empty else []

aba_resumo_narr, aba_perfil, aba_eventos_stats, aba_agente = st.tabs(
    ["Resumo & Narração", "Perfil & Comparação", "Eventos & Gráficos", "Agente ReAct"]
)

# --- 2. Sumarização e Narração ---
with aba_resumo_narr:
    col_r, col_n = st.columns(2)
    with col_r:
        st.subheader("Sumarização da Partida")
        if st.button("Gerar Sumarização"):
            st.write(resumir_partida_ui(match_id))

    with col_n:
        st.subheader("Narração Personalizada")
        estilo = st.selectbox("Estilo de narração", ["formal", "humoristico", "tecnico"])
        if st.button("Gerar Narração"):
            st.write(narrar_partida_ui(match_id, estilo))

# --- 3. Perfil Detalhado e Comparação ---
with aba_perfil:
    st.subheader("Perfil do Jogador")
    if jogadores:
        jogador_sel = st.selectbox("Selecione o jogador", jogadores)
        p = stats_jogador(df_eventos, jogador_sel)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Minutos", p["Minutos"])
        m2.metric("Passes", p["Passes"])
        m3.metric("Finalizações", p["Finalizações"])
        m4.metric("Desarmes", p["Desarmes"])
        st.caption(f"Time: **{p['Time']}**")

        st.divider()
        st.subheader("Comparação Direta Entre Dois Jogadores")
        if len(jogadores) >= 2:
            c1, c2 = st.columns(2)
            p1 = c1.selectbox("Jogador 1", jogadores, index=0, key="comp_p1")
            p2 = c2.selectbox("Jogador 2", jogadores, index=1, key="comp_p2")
            s1 = stats_jogador(df_eventos, p1)
            s2 = stats_jogador(df_eventos, p2)
            df_comp = pd.DataFrame([s1, s2]).set_index("Jogador")[["Passes", "Finalizações", "Desarmes", "Minutos"]]
            st.dataframe(df_comp, use_container_width=True)
            st.bar_chart(df_comp.T)

# --- 4. Filtros de Eventos, Tabela e Gráfico ---
with aba_eventos_stats:
    st.subheader("Filtros de Eventos")
    tipos = sorted(df_eventos["type"].dropna().unique().tolist())
    apenas_cartoes = st.checkbox("Apenas eventos com cartão")
    tipos_sel = st.multiselect("Tipos de evento", tipos, default=[t for t in ["Shot", "Substitution", "Foul Committed"] if t in tipos])

    filtrados = df_eventos.copy()
    if apenas_cartoes:
        mask = pd.Series(False, index=filtrados.index)
        for col in ["foul_committed_card", "bad_behaviour_card"]:
            if col in filtrados.columns:
                mask = mask | filtrados[col].notna()
        filtrados = filtrados[mask]
    elif tipos_sel:
        filtrados = filtrados[filtrados["type"].isin(tipos_sel)]

    cols = [c for c in ["minute", "team", "player", "type", "shot_outcome", "foul_committed_card"] if c in filtrados.columns]
    st.dataframe(filtrados[cols], use_container_width=True, hide_index=True)

    if not df_stats.empty:
        st.subheader("Estatísticas dos Jogadores")
        st.dataframe(df_stats, use_container_width=True, hide_index=True)
        metrica = st.selectbox("Métrica do gráfico", ["Passes", "Finalizações", "Desarmes", "Minutos"])
        st.bar_chart(df_stats.sort_values(metrica, ascending=False).head(10).set_index("Jogador")[metrica])

# --- 5. Agente ReAct ---
with aba_agente:
    st.subheader("Pergunte ao Agente sobre a Partida")
    pergunta = st.text_input("Sua pergunta", value="Quem deu mais passes na partida?")
    if st.button("Perguntar ao Agente") and pergunta.strip():
        st.write(responder_agente(df_eventos, pergunta))