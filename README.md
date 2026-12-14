# Análise de Partidas de Futebol (StatsBomb + Gemini)

## Objetivo
Analisar dados de partidas de futebol em Python utilizando bibliotecas como `statsbombpy` e modelos Gemini para gerar resumos, perfis de jogadores e narrações personalizadas, a fim de praticar APIs, interfaces interativas e agentes.

## Funcionalidades Principais
* **Perfil de jogador:** estatísticas detalhadas da partida (passes, finalizações, desarmes e minutos aproximados) e comparação entre atletas.
* **Sumarização de eventos:** geração de resumo descritivo a partir dos eventos da partida.
* **Narração personalizada:** criação de narrativas nos estilos **formal**, **humorístico** e **técnico**.
* **Exploração e agente (Streamlit):** filtros de eventos, tabelas, gráficos e perguntas em linguagem natural via agente ReAct.

## Como Rodar o Programa (PowerShell)

As versões **FastAPI** e **Streamlit** são independentes entre si e cobrem as mesmas funcionalidades principais.

### 1. Preparar o ambiente e a chave da API
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
$env:GEMINI_API_KEY="SUA_CHAVE_AQUI"

### 2. Inicia o servidor backend(Fastapi + Uvicorn)
```powershell:
uvicorn api:app --reload

# Pegue a URL e coloque no navegador
#http://127.0.0.1:8000

# Para acessar coloque
#http://127.0.0.1:8000/docs

#Aperte o try out e coloque o id da partida que você quiser analisar e o nome completo do jogador depois aperte em executar. 

### 3. Inicia o aplicativo de análise futebol(Coloque em outro terminal)
```powershell:
streamlit run app_completo.py



