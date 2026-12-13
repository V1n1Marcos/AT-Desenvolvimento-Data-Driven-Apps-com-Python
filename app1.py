import os
import pandas as pd
from google import genai
from google.genai import types
from statsbombpy import sb

MODELO_FLASH_LITE = "gemini-3.5-flash-lite"


def obter_cliente_gemini() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Defina a variável de ambiente GEMINI_API_KEY antes de executar.")
    return genai.Client(api_key=api_key)


def buscar_partida(competition_id: int, season_id: int, match_id: int) -> pd.DataFrame:
    partidas = sb.matches(competition_id=competition_id, season_id=season_id)
    return partidas[partidas["match_id"] == match_id]


def receber_eventos(match_id: int) -> pd.DataFrame:
    return sb.events(match_id=match_id)


def filtrar_eventos_principais(df_eventos: pd.DataFrame, limite: int = 80) -> list[dict]:
    if df_eventos.empty:
        return []

    tipos_relevantes = ["Goal", "Shot", "Substitution", "Foul Committed", "Card"]
    filtrados = df_eventos[df_eventos["type"].isin(tipos_relevantes)].copy()

    colunas = [
        col
        for col in [
            "minute",
            "second",
            "team",
            "player",
            "type",
            "shot_outcome",
            "foul_committed_card",
        ]
        if col in filtrados.columns
    ]
    return filtrados[colunas].head(limite).to_dict(orient="records")


def resumir_partida(match_id: int, modelo: str = MODELO_FLASH_LITE) -> str:
    client = obter_cliente_gemini()
    df_eventos = receber_eventos(match_id)
    eventos_filtrados = filtrar_eventos_principais(df_eventos)

    prompt = (
        "Transforme os eventos da partida abaixo em um resumo curto, claro e amigável em português.\n"
        "Regras:\n"
        "- Use apenas os dados presentes nos eventos fornecidos.\n"
        "- Não invente placares, nomes ou lances que não estejam nos dados.\n"
        "- Escreva em tom natural e fluido.\n\n"
        f"Eventos:\n{eventos_filtrados}"
    )

    response = client.models.generate_content(
        model=modelo,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
        ),
    )
    return (response.text or "").strip()



# Final da Copa do Mundo 2022: competition_id=43, season_id=106, match_id=3869685
partida_id = 3869685
df_partida = buscar_partida(competition_id=43, season_id=106, match_id=partida_id)
df_evento = receber_eventos(partida_id)
resumo = resumir_partida(partida_id)

print(df_partida[["match_id", "home_team", "away_team", "home_score", "away_score"]])
print(f"Total de eventos: {len(df_evento)}")
print("\nResumo:\n", resumo)