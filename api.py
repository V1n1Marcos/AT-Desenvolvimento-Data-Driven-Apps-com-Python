import os
from typing import Literal
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from google import genai
from google.genai import types
from pydantic import BaseModel
from statsbombpy import sb

MODELO = "gemini-3.5-flash-lite"
EstiloNarracao = Literal["formal", "humoristico", "tecnico"]

app = FastAPI(title="Análise de Partidas (FastAPI + StatsBomb + Gemini)")


# --- Modelos Pydantic ---
class MatchRequest(BaseModel):
    match_id: int


class SummaryResponse(BaseModel):
    match_id: int
    summary: str


class NarrationRequest(BaseModel):
    match_id: int
    style: EstiloNarracao = "formal"


class NarrationResponse(BaseModel):
    match_id: int
    style: EstiloNarracao
    narration: str


class PlayerProfileRequest(BaseModel):
    match_id: int
    player_name: str


class PlayerProfileResponse(BaseModel):
    match_id: int
    player_name: str
    team: str
    minutes_played: int
    passes: int
    shots: int
    tackles: int


INSTRUCOES_ESTILO = {
    "formal": "Escreva de forma formal, sóbria e objetiva, como relato jornalístico.",
    "humoristico": "Escreva de forma descontraída, leve e criativa, com bom humor, sem inventar fatos.",
    "tecnico": "Escreva com foco tático e técnico, analisando minutos, ações e dinâmicas registradas.",
}


# --- Funções Auxiliares ---
def obter_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY não configurada.")
    return api_key


def carregar_eventos_api(match_id: int) -> pd.DataFrame:
    df = sb.events(match_id=match_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="Partida não encontrada ou sem eventos.")
    return df


def eventos_chave_texto(df: pd.DataFrame, limite: int = 60) -> list[dict]:
    principais = df[df["type"].isin(["Goal", "Shot", "Substitution", "Foul Committed"])]
    cols = [c for c in ["minute", "team", "player", "type", "shot_outcome"] if c in principais.columns]
    return principais[cols].head(limite).to_dict(orient="records")


# --- Regras de Negócio ---
def gerar_resumo_api(match_id: int) -> str:
    api_key = obter_api_key()
    df = carregar_eventos_api(match_id)
    dados = eventos_chave_texto(df)

    prompt = (
        "Faça um resumo curto, claro e amigável em português com base APENAS nestes eventos:\n"
        f"{dados}"
    )

    try:
        with genai.Client(api_key=api_key) as client:
            resp = client.models.generate_content(
                model=MODELO,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
        return (resp.text or "").strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar resumo com Gemini: {e}")


def gerar_narracao_api(match_id: int, style: EstiloNarracao) -> str:
    api_key = obter_api_key()
    df = carregar_eventos_api(match_id)
    dados = eventos_chave_texto(df)

    prompt = (
        f"Crie uma narração em português baseada APENAS nestes eventos:\n{dados}\n\n"
        f"Estilo: {INSTRUCOES_ESTILO[style]}\n"
        "Não invente nomes, placares ou lances fora dos dados."
    )

    try:
        with genai.Client(api_key=api_key) as client:
            resp = client.models.generate_content(
                model=MODELO,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.5 if style == "humoristico" else 0.2),
            )
        return (resp.text or "").strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar narração com Gemini: {e}")


def gerar_perfil_jogador_api(match_id: int, player_name: str) -> PlayerProfileResponse:
    df = carregar_eventos_api(match_id)
    p_df = df[df["player"].astype(str).str.lower() == player_name.strip().lower()]
    if p_df.empty:
        raise HTTPException(status_code=404, detail="Jogador não encontrado na partida.")

    tackles = (
        int(((p_df["type"] == "Duel") & (p_df["duel_type"] == "Tackle")).sum())
        if "duel_type" in p_df.columns
        else int((p_df["type"] == "Duel").sum())
    )
    min_min = int(p_df["minute"].min()) if "minute" in p_df.columns else 0
    max_min = int(p_df["minute"].max()) if "minute" in p_df.columns else 0
    minutes_played = max(0, max_min - min_min + 1)

    return PlayerProfileResponse(
        match_id=match_id,
        player_name=str(p_df["player"].iloc[0]),
        team=str(p_df["team"].iloc[0]) if "team" in p_df.columns else "Desconhecido",
        minutes_played=minutes_played,
        passes=int((p_df["type"] == "Pass").sum()),
        shots=int((p_df["type"] == "Shot").sum()),
        tackles=tackles,
    )


# --- Endpoints ---
@app.get("/")
def raiz():
    return {"status": "ok", "endpoints": ["/match_summary", "/match_narration", "/player_profile"]}


@app.post("/match_summary", response_model=SummaryResponse)
def post_summary(req: MatchRequest):
    return SummaryResponse(match_id=req.match_id, summary=gerar_resumo_api(req.match_id))


@app.get("/match_summary", response_model=SummaryResponse)
def get_summary(match_id: int = Query(...)):
    return SummaryResponse(match_id=match_id, summary=gerar_resumo_api(match_id))


@app.post("/match_narration", response_model=NarrationResponse)
def post_narration(req: NarrationRequest):
    return NarrationResponse(
        match_id=req.match_id,
        style=req.style,
        narration=gerar_narracao_api(req.match_id, req.style),
    )


@app.get("/match_narration", response_model=NarrationResponse)
def get_narration(match_id: int = Query(...), style: EstiloNarracao = Query("formal")):
    return NarrationResponse(
        match_id=match_id,
        style=style,
        narration=gerar_narracao_api(match_id, style),
    )


@app.post("/player_profile", response_model=PlayerProfileResponse)
def post_player_profile(req: PlayerProfileRequest):
    return gerar_perfil_jogador_api(req.match_id, req.player_name)


@app.get("/player_profile", response_model=PlayerProfileResponse)
def get_player_profile(match_id: int = Query(...), player_name: str = Query(...)):
    return gerar_perfil_jogador_api(match_id, player_name)