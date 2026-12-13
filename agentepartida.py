import os
import pandas as pd
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from statsbombpy import sb

MODELO = "gemini-3.5-flash-lite"


def criar_agente(match_id: int):
    df = sb.events(match_id=match_id)
    if df.empty:
        raise ValueError(f"Nenhum evento encontrado para match_id={match_id}.")

    @tool
    def consultar_eventos(event_type: str, period: int | None = None, limit: int = 25) -> str:
        """Consulta eventos específicos da partida (ex.: 'Pass', 'Shot', 'Goal', 'Substitution', 'Foul Committed', 'Duel'). Opcionalmente filtra por período (1 = 1º tempo, 2 = 2º tempo)."""
        sub = df[df["type"].astype(str).str.lower() == event_type.strip().lower()]
        if period is not None and "period" in sub.columns:
            sub = sub[sub["period"] == period]
        if sub.empty:
            return f"Nenhum evento do tipo '{event_type}' encontrado."
        cols = [c for c in ["minute", "period", "team", "player", "shot_outcome", "pass_outcome"] if c in sub.columns]
        return sub[cols].head(limit).to_string(index=False)

    @tool
    def comparar_jogadores(player_1: str, player_2: str) -> str:
        """Compara dois jogadores da partida em passes, finalizações, desarmes e eventos no 1º tempo."""
        def stats(nome: str) -> dict:
            p = df[df["player"].astype(str).str.lower() == nome.strip().lower()]
            if p.empty:
                return {"encontrado": False, "nome": nome}
            tackles = (
                int(((p["type"] == "Duel") & (p["duel_type"] == "Tackle")).sum())
                if "duel_type" in p.columns
                else int((p["type"] == "Duel").sum())
            )
            shots_1t = (
                int(((p["type"] == "Shot") & (p["period"] == 1)).sum())
                if "period" in p.columns
                else 0
            )
            return {
                "encontrado": True,
                "nome": str(p["player"].iloc[0]),
                "time": str(p["team"].iloc[0]) if "team" in p.columns else "-",
                "passes": int((p["type"] == "Pass").sum()),
                "finalizacoes": int((p["type"] == "Shot").sum()),
                "finalizacoes_1t": shots_1t,
                "desarmes": tackles,
            }

        return str({"jogador_1": stats(player_1), "jogador_2": stats(player_2)})

    @tool
    def ranking_estatistica(event_type: str, period: int | None = None, top_n: int = 5) -> str:
        """Retorna os jogadores com maior contagem de um tipo de evento ('Pass', 'Shot', etc.), opcionalmente no 1º ou 2º tempo."""
        sub = df[df["type"].astype(str).str.lower() == event_type.strip().lower()].dropna(subset=["player"])
        if period is not None and "period" in sub.columns:
            sub = sub[sub["period"] == period]
        if sub.empty:
            return "Sem dados para esse filtro."
        ranking = (
            sub.groupby(["player", "team"], dropna=False)
            .size()
            .reset_index(name="total")
            .sort_values("total", ascending=False)
            .head(top_n)
        )
        return ranking.to_string(index=False)

    llm = ChatGoogleGenerativeAI(
        model=MODELO,
        temperature=0.1,
        api_key=os.getenv("GEMINI_API_KEY"),
    )

    system_prompt = (
        f"Você é um analista de futebol respondendo sobre a partida match_id={match_id}. "
        "Use sempre as ferramentas disponíveis para consultar os dados reais antes de responder. "
        "Responda em português de forma clara e direta."
    )

    return create_agent(
        model=llm,
        tools=[consultar_eventos, comparar_jogadores, ranking_estatistica],
        system_prompt=system_prompt,
    )


def perguntar(agente, pergunta: str) -> str:
    resultado = agente.invoke({"messages": [{"role": "user", "content": pergunta}]})
    mensagens = resultado.get("messages", [])
    return str(mensagens[-1].content) if mensagens else ""


if __name__ == "__main__":
    agente = criar_agente(match_id=3869685)
    print(perguntar(agente, "Quem deu mais passes na partida?"))
    print(perguntar(agente, "Qual jogador teve mais finalizações no primeiro tempo?"))