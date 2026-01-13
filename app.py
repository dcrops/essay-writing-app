import streamlit as st
import uuid
from services import run_essay

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

st.set_page_config(page_title="Essay Writer (LangGraph)", layout="wide")

st.title("📝 Essay Writer (LangGraph)")
st.caption("Plan → Research → Draft → Critique → Revise loop")

task = st.text_area("Task / prompt", height=140, placeholder="Write an essay about...")
max_iters = st.slider("Revision loops", 0, 5, 2)

run = st.button("Run")

if run:
    if not task.strip():
        st.error("Please enter a task/prompt.")
        st.stop()

    with st.spinner("Running graph..."):
        result = run_essay(
            task=task,
            max_iterations=max_iters,
            thread_id=st.session_state.thread_id
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Final Draft")
        st.write(result.get("draft", ""))

    with col2:
        st.subheader("Research Queries")
        st.write(result.get("queries", []))

        st.subheader("Critique (last)")
        st.write(result.get("critique", ""))

        st.subheader("Research Snippets (raw)")
        st.write(result.get("content", []))
