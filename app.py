"""Hebrew RTL demo for the IDF kashrut guide."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from answer import Answerer, wrap_codes
from retrieve import Retriever


ANSWER_MODEL = "gpt-6-luna"

st.set_page_config(page_title="מדריך השגחת כשרות", layout="wide")
st.markdown(
    """
    <style>
    html, body, [class*="css"] { direction: rtl; text-align: right; }
    .block-container { direction: rtl; }
    input, textarea { direction: rtl; text-align: right; }
    .disclaimer {
        background: #f4f1e8;
        border: 1px solid #d8d0be;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 1rem;
    }
    .answer { font-size: 1.15rem; line-height: 1.7; }
    .ltr { direction: ltr; unicode-bidi: isolate; display: inline-block; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_answerer() -> Answerer:
    return Answerer(Retriever())


st.markdown(
    """
    <div class="disclaimer">
    כלי לימודי על בסיס מדריך השגחת הכשרות בצה״ל. התשובה נשענת רק על קטעים שנשלפו מהמדריך,
    ואינה פוסקת הלכה מעבר למקור. במקרה של ספק יש לפנות לרבנות היחידה.
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("מדריך השגחת כשרות בצה״ל")

with st.form("ask"):
    question = st.text_input("שאלה", placeholder="למשל: האם סופגניות חייבות בהפרשת חלה?")
    ask = st.form_submit_button("חפש במדריך", type="primary")

if ask and question.strip():
    with st.spinner("מחפש במדריך..."):
        result = get_answerer().answer(question.strip(), ANSWER_MODEL)
    st.markdown(f'<div class="answer">{wrap_codes(result["answer"])}</div>', unsafe_allow_html=True)
    if not result["sufficient"]:
        st.info("המדריך לא נותן תשובה חד-משמעית לשאלה הזו.")

    st.subheader("מקורות")
    for citation in result["citations"]:
        st.markdown(
            f'עמוד {citation["page"]}: {wrap_codes(citation["quote"])}',
            unsafe_allow_html=True,
        )
    shown = set()
    for page in result["pages"]:
        if page in shown:
            continue
        shown.add(page)
        image = ROOT / "data" / "pages" / f"page_{page:03d}.png"
        if image.exists():
            st.caption(f"עמוד {page}")
            st.image(str(image), use_container_width=True)
elif ask:
    st.warning("כתבו שאלה לפני החיפוש.")
