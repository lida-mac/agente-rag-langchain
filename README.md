# Agente de IA con LangChain, RAG, Herramientas, Sesiones y Auth

## Arquitectura
- **Interfaz:** Streamlit (`app.py`) con autenticación vía Supabase Auth.
- **Agente:** LangChain `create_agent` (`agent.py`) con `system_prompt`, herramienta RAG (`search_knowledge_base`) y herramienta externa de clima (`get_weather_forecast` usando Open-Meteo).
- **Vector Store (RAG):** PostgreSQL + `pgvector` en Supabase (`ingest.py`).
- **Memoria persistente:** `PostgresSaver` por `thread_id` + tabla `public.conversations` filtrada por `user_id`.

## Decisiones de chunking
- `chunk_size = 800`, `chunk_overlap = 150` con `RecursiveCharacterTextSplitter`.
- Mantiene párrafos comprensibles sin inflar el contexto y evita cortar ideas en los bordes.

## Variables de entorno requeridas
- `OPENAI_API_KEY`
- `DATABASE_URL`
- `SUPABASE_URL`
- `SUPABASE_ANON_KEY`

## Ejecución en local
1. Crear y activar entorno virtual (`.venv`).
2. `pip install -r requirements.txt`
3. Crear `.env` con las variables anteriores.
4. `python ingest.py`
5. `streamlit run app.py`