# **Objetivo**:

Analisar Dados de partidas usando código python com bibliotecas(ex:statsbombpy) afim de aprimorar o aprendizado no uso da ferramenta.

# **Funcionalidade Principais**:

* Perfil de jogador: Estatísticas detalhadas e análise sobre jogadores da partida.

* Sumarização de eventos: Transformação dos eventos da partida em um texto descritivo.

* Narração personalizada: Geração de textos de narração de acordo com o estilo escolhido.

# **Como rodar o programa(no terminal powershell)**:
### 1. Cria o ambiente virtual
```powershell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

### 2. Instala todas as dependências
```powershell:
pip install --upgrade pip
pip install -r requirements.txt

### 3. Inicia o servidor backend(Fastapi + Uvicorn)
```powershell:
uvicorn api:app --reload

### 4. Inicia o aplicativo de análise futebol(streamlit)
powershell:
streamlit run app_completo.py

### 5. Inicia o agente de partida(ele já esta incluído no app este é so ele isolado)
powershell:
$env:GEMINI_API_KEY="SUA_CHAVE_AQUI"
py agentepartida.py
