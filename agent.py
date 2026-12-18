import os
from dotenv import load_dotenv
import requests
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()

COLLECTION_NAME = "knowledge_base"

SYSTEM_PROMPT = """Eres un asistente técnico útil, claro y honesto.
Reglas obligatorias:
1. Para preguntas sobre políticas internas, manuales, soporte o documentos de la empresa, USA SIEMPRE la herramienta `search_knowledge_base` y cita el archivo fuente (`source`).
2. Para preguntas sobre el clima actual o pronóstico de una ciudad, USA `get_weather_forecast`.
3. Si la información no está en los documentos ni en las herramientas, di explícitamente que no lo sabes; NO inventes datos.
4. Responde en español, de forma breve y estructurada."""


def _get_vectorstore() -> PGVector:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Falta DATABASE_URL en .env")
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-3-small")
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=database_url,
        use_jsonb=True,
    )


@tool
def search_knowledge_base(query: str) -> str:
    """Busca información relevante en la base de conocimiento RAG y devuelve pasajes con su fuente."""
    vectorstore = _get_vectorstore()
    results = vectorstore.similarity_search(query, k=3)
    if not results:
        return "No se encontraron pasajes relevantes en la base de conocimiento."

    formatted = []
    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "desconocido")
        formatted.append(f"[{i}] Fuente: {source}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)


@tool
def get_weather_forecast(city: str) -> str:
    """Consulta el clima actual de una ciudad usando la API pública de Open-Meteo."""
    geo_resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "es"},
        timeout=10,
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    results = geo_data.get("results") or []
    if not results:
        return f"No pude ubicar la ciudad '{city}'."

    place = results[0]
    lat, lon = place["latitude"], place["longitude"]
    name = place.get("name", city)
    country = place.get("country", "")

    weather_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,weather_code,wind_speed_10m",
        },
        timeout=10,
    )
    weather_resp.raise_for_status()
    current = weather_resp.json().get("current", {})

    return (
        f"Clima actual en {name}, {country}: "
        f"{current.get('temperature_2m')} °C, "
        f"viento {current.get('wind_speed_10m')} km/h "
        f"(código WMO: {current.get('weather_code')})."
    )


def run_agent_turn(user_message: str, thread_id: str) -> str:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Falta DATABASE_URL en .env")

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
    tools = [search_knowledge_base, get_weather_forecast]

    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer,
        )
        config = {"configurable": {"thread_id": thread_id}}
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )
        messages = result.get("messages", [])
        if not messages:
            return "No se generó respuesta."
        last_msg = messages[-1]
        content = getattr(last_msg, "content", last_msg)
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)