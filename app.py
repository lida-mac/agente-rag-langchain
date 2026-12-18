import os
import uuid
from dotenv import load_dotenv
import streamlit as st
from supabase import create_client
from langgraph.checkpoint.postgres import PostgresSaver

from agent import run_agent_turn

load_dotenv()

st.set_page_config(page_title="Agente IA · RAG + Herramientas", layout="wide")


@st.cache_resource
def get_supabase_client():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_ANON_KEY")
    if not url or not key:
        st.error("Faltan SUPABASE_URL o SUPABASE_ANON_KEY en variables de entorno.")
        st.stop()
    return create_client(url, key)


def apply_session_token(client, session):
    token = getattr(session, "access_token", None) if session else None
    if not token:
        return
    try:
        client.postgrest.auth(token)
    except Exception:
        pass


def get_database_url() -> str:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        st.error("Falta DATABASE_URL en variables de entorno.")
        st.stop()
    return db_url


def list_user_conversations(client, user_id: str):
    res = (
        client.table("conversations")
        .select("thread_id, title, created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return res.data or []


def create_conversation(client, user_id: str, title: str = "Nueva conversación") -> str:
    thread_id = f"thread_{user_id}_{uuid.uuid4().hex[:12]}"
    client.table("conversations").insert(
        {"user_id": user_id, "thread_id": thread_id, "title": title}
    ).execute()
    return thread_id


def update_conversation_title(client, thread_id: str, title: str):
    clean_title = title.strip()[:50] or "Conversación"
    client.table("conversations").update({"title": clean_title}).eq(
        "thread_id", thread_id
    ).execute()


def load_thread_messages(thread_id: str):
    db_url = get_database_url()
    messages = []
    try:
        with PostgresSaver.from_conn_string(db_url) as checkpointer:
            checkpointer.setup()
            config = {"configurable": {"thread_id": thread_id}}
            checkpoint_tuple = checkpointer.get_tuple(config)
            if not checkpoint_tuple:
                return []
            channel_values = checkpoint_tuple.checkpoint.get("channel_values", {})
            raw_msgs = channel_values.get("messages", [])
            for m in raw_msgs:
                msg_type = getattr(m, "type", None) or (
                    m.get("role") if isinstance(m, dict) else None
                )
                content = (
                    getattr(m, "content", None)
                    if not isinstance(m, dict)
                    else m.get("content")
                )
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                if msg_type in ("human", "user") and content:
                    messages.append({"role": "user", "content": str(content)})
                elif msg_type in ("ai", "assistant") and content:
                    tool_calls = getattr(m, "tool_calls", None) or []
                    if not tool_calls:
                        messages.append({"role": "assistant", "content": str(content)})
    except Exception:
        return []
    return messages


def render_auth_screen(client):
    st.title("Agente IA · Iniciar sesión o registrarse")
    tab_login, tab_register = st.tabs(["Iniciar sesión", "Registrarse"])

    with tab_login:
        email = st.text_input("Correo electrónico", key="login_email")
        password = st.text_input("Contraseña", type="password", key="login_pass")
        if st.button("Entrar", type="primary"):
            try:
                auth_res = client.auth.sign_in_with_password(
                    {"email": email, "password": password}
                )
                st.session_state["session"] = auth_res.session
                st.session_state["user"] = auth_res.user
                st.rerun()
            except Exception as e:
                st.error(f"Error al iniciar sesión: {e}")

    with tab_register:
        reg_email = st.text_input("Correo electrónico", key="reg_email")
        reg_password = st.text_input(
            "Contraseña (mín. 6 caracteres)", type="password", key="reg_pass"
        )
        if st.button("Crear cuenta"):
            try:
                auth_res = client.auth.sign_up(
                    {"email": reg_email, "password": reg_password}
                )
                if auth_res.session:
                    st.session_state["session"] = auth_res.session
                    st.session_state["user"] = auth_res.user
                    st.rerun()
                else:
                    st.success(
                        "Cuenta creada. Revisa tu correo para confirmar si tienes confirmación activa en Supabase."
                    )
            except Exception as e:
                st.error(f"Error al registrarse: {e}")


def main():
    client = get_supabase_client()
    apply_session_token(client, st.session_state.get("session"))

    user = st.session_state.get("user")
    if not user:
        render_auth_screen(client)
        return

    user_id = user.id
    user_email = getattr(user, "email", "usuario")

    with st.sidebar:
        st.caption(f"Sesión: {user_email}")
        if st.button("Cerrar sesión"):
            try:
                client.auth.sign_out()
            except Exception:
                pass
            st.session_state.clear()
            st.rerun()

        st.divider()
        st.subheader("Conversaciones")

        if st.button("+ Nueva conversación", use_container_width=True, type="primary"):
            new_thread = create_conversation(client, user_id)
            st.session_state["active_thread_id"] = new_thread
            st.rerun()

        convos = list_user_conversations(client, user_id)
        if not convos:
            active_thread = create_conversation(client, user_id)
            st.session_state["active_thread_id"] = active_thread
            convos = list_user_conversations(client, user_id)

        if "active_thread_id" not in st.session_state:
            st.session_state["active_thread_id"] = convos[0]["thread_id"]

        for c in convos:
            label = c["title"] or "Conversación"
            is_active = c["thread_id"] == st.session_state["active_thread_id"]
            if st.button(
                f"{'▶ ' if is_active else ''}{label}",
                key=f"conv_{c['thread_id']}",
                use_container_width=True,
            ):
                st.session_state["active_thread_id"] = c["thread_id"]
                st.rerun()

    st.title("Asistente IA con RAG y Herramientas")
    active_thread_id = st.session_state["active_thread_id"]

    history = load_thread_messages(active_thread_id)
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input(
        "Escribe tu pregunta (ej. políticas de soporte o clima en Manta)..."
    )
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    reply = run_agent_turn(prompt, active_thread_id)
                except Exception as e:
                    reply = f"Ocurrió un error al consultar el agente: {e}"
            st.markdown(reply)

        current_convos = list_user_conversations(client, user_id)
        current_match = next(
            (c for c in current_convos if c["thread_id"] == active_thread_id), None
        )
        if current_match and current_match.get("title") == "Nueva conversación":
            update_conversation_title(client, active_thread_id, prompt)

        st.rerun()


if __name__ == "__main__":
    main()