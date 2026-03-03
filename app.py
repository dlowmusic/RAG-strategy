import streamlit as st
from rag_core import answer_question

st.set_page_config(page_title="RAG • Стратегия ИИ РФ", layout="wide")

st.title("RAG по Национальной стратегии развития ИИ РФ до 2030 (с изм. 2024)")
st.caption("Задайте вопрос — ответ будет сформирован по документу стратегии.")

TOP_K = 5  # фиксированно, без UI

# --- Sidebar (без параметров) ---
with st.sidebar:
    st.markdown("## Меню")
    if st.button("🧹 Очистить диалог", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Chat state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Render history ---
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- Input ---
question = st.chat_input("Введите вопрос по стратегии…")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Формирую ответ по документу..."):
            answer, _ = answer_question(question, k=TOP_K)  # contexts игнорируем
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})