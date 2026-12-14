"""Local Streamlit demo for sequential customer turns."""

import streamlit as st

from dialogue import TeamIntents, analyze_turn
from faiss_kb import INDEX_FILE, FaissKB


st.set_page_config(page_title="Telecom RAG", layout="centered")
st.title("Telecom RAG")
st.caption("Тест агента поддержки · добавляй реплики клиента по одной")


@st.cache_resource(show_spinner=False)
def team_intents():
    return TeamIntents()


@st.cache_resource(show_spinner=False)
def knowledge_base(snapshot_mtime):
    return FaissKB()


if "turns" not in st.session_state:
    st.session_state.turns = []
if st.button("Новый диалог"):
    st.session_state.turns = []


def render_result(result):
    route = result["route"]
    pipeline = result["pipeline"]
    intent, sub_intent, topic_id = route["intent"], route["sub_intent"], route["topic_id"]
    left, right = st.columns(2)
    left.markdown(f"**Интент** · {intent}")
    right.markdown(f"**Подынтент команды** · {sub_intent or '—'}")
    if topic_id is not None:
        st.caption(f"Кластер команды T{topic_id} · определён по описаниям и правилам")
    if result["entities"]:
        st.caption(" · ".join(f"{key} · {value}" for key, value in result["entities"].items()))

    st.markdown("**Черновик для агента**")
    st.write(result["answer"])
    if draft := pipeline.get("draft"):
        turns = ", ".join(map(str, draft["source_turns"]))
        st.caption(f"{draft['article_id']} · {draft['step_id']} · реплики {turns}")
        if draft["reference_url"]:
            st.link_button("Открыть источник шага", draft["reference_url"])

    if pipeline.get("articles"):
        with st.expander("Проверенные статьи · E5 / FAISS"):
            for article in pipeline["articles"]:
                st.markdown(f"**{article['article_id']}** · {article['title']}")
                st.caption(f"{article['sub_intent']} · {article['score']:.4f}")
            if selection := pipeline.get("selected_step"):
                st.caption("Условия шага · " + " · ".join(selection["conditions"]))
    if evidence := pipeline.get("evidence"):
        with st.expander("Похожие фрагменты из корпуса"):
            for entry in evidence:
                st.text(entry["symptom"])
                st.caption(f"{entry['verdict']} · {entry['source_file']} · запись {entry['agent_record']}")


if message := st.chat_input("Введите реплику клиента на английском"):
    if message.strip():
        st.session_state.turns.append(message.strip())

turns = st.session_state.turns
if not turns:
    st.info("Например: My mobile hotspot won’t connect on my Samsung Galaxy S21.")
else:
    for turn in turns:
        with st.chat_message("user"):
            st.text(turn)
    with st.chat_message("assistant"):
        try:
            kb = knowledge_base(INDEX_FILE.stat().st_mtime_ns)
            render_result(analyze_turn(turns, team_intents(), faiss_kb=kb))
        except (RuntimeError, ValueError, OSError) as error:
            st.error(f"Ошибка пайплайна: {error}")
