"""Hebrew RTL chatbot demo for the IDF kashrut guide."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from answer import Answerer, wrap_codes
from retrieve import Retriever


ANSWER_MODEL = "gpt-6-luna"
MAX_RECENT = 12
SUGGESTIONS = (
    "האם סופגניות חייבות בהפרשת חלה?",
    "נמצאו 3 חרקים באורז, מה עושים?",
    "מי נותן הכשרות בכפר נופש?",
)

st.set_page_config(
    page_title="מדריך השגחת כשרות",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    html, body, .stApp { direction: ltr; }
    .stApp { background: #f4f0e6; }
    .block-container,
    [data-testid="stChatMessage"],
    [data-testid="stChatInput"],
    [data-testid="stSidebar"],
    [data-testid="stExpander"],
    .disclaimer, .app-hero, .empty-card {
        direction: rtl;
    }
    [data-testid="stSidebar"][aria-expanded="false"] {
        overflow: hidden !important;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbar"] [data-testid="stBaseButton-header"],
    #MainMenu, footer { display: none !important; }
    .block-container {
        direction: rtl;
        max-width: 760px;
        padding-top: 1.1rem;
        padding-bottom: 7.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .app-hero {
        text-align: center;
        margin: 0.2rem 0 0.9rem;
    }
    .app-hero h1 {
        text-align: center !important;
        font-size: clamp(1.35rem, 4.6vw, 2rem);
        line-height: 1.35;
        margin: 0;
        color: #1c3328;
        font-weight: 750;
    }
    .app-hero p {
        text-align: center !important;
        margin: 0.35rem 0 0;
        color: #5b675f;
        font-size: 0.95rem;
    }
    .disclaimer {
        background: #fffaf0;
        border: 1px solid #d8d0be;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        margin: 0 0 1rem;
        direction: rtl;
        text-align: right !important;
        color: #3d463f;
        line-height: 1.65;
        font-size: 0.95rem;
    }
    .disclaimer, .disclaimer * {
        direction: rtl;
        text-align: right !important;
    }
    .empty-card {
        background: #fff;
        border: 1px solid #e1d8c8;
        border-radius: 18px;
        padding: 1.1rem 1rem 0.4rem;
        margin-bottom: 0.8rem;
        text-align: right;
    }
    .empty-card h2 {
        text-align: right !important;
        font-size: 1.1rem;
        margin: 0 0 0.35rem;
        color: #1c3328;
    }
    .empty-card p {
        text-align: right !important;
        margin: 0 0 0.4rem;
        color: #4d5851;
        line-height: 1.6;
    }
    [data-testid="stChatMessage"] {
        direction: rtl;
        background: #fff;
        border: 1px solid #e4dccb;
        border-radius: 18px;
        padding: 0.35rem 0.45rem;
        margin-bottom: 0.55rem;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    .bubble-text, .citation, .note {
        direction: rtl;
        text-align: right !important;
        line-height: 1.7;
    }
    .bubble-text { font-size: 1.05rem; color: #1c241f; }
    .citation {
        background: #f7f3ea;
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
        margin: 0.35rem 0;
        font-size: 0.92rem;
    }
    .note {
        color: #6a4b16;
        background: #fff4d8;
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        margin-top: 0.45rem;
        font-size: 0.92rem;
    }
    [data-testid="stChatInput"] {
        direction: rtl;
    }
    [data-testid="stChatInput"] textarea {
        direction: rtl !important;
        text-align: right !important;
        font-size: 1rem !important;
        min-height: 48px !important;
    }
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(244,240,230,0), #f4f0e6 28%);
    }
    [data-testid="stHeaderActionElements"] { display: none !important; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:has([data-testid="stButton"]),
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButton"]),
    [data-testid="stButton"],
    [data-testid="stButton"] button,
    .stButton, .stButton > button {
        width: 100% !important;
        max-width: 100% !important;
    }
    [data-testid="stButton"] button,
    .stButton > button {
        border-radius: 12px;
        min-height: 44px;
        white-space: normal;
        text-align: right !important;
        direction: rtl;
        justify-content: flex-start;
    }
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
        background: #e7f0ea;
        border-color: #c9d9ce;
    }
    [data-testid="stSidebar"] {
        direction: rtl;
        background: #efe8da;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] p {
        text-align: right !important;
    }
    img { border-radius: 10px; }
    [data-testid="stHtml"]:has(#chat-scroll-anchor) {
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: 0.7rem;
            padding-left: 0.7rem;
            padding-right: 0.7rem;
            padding-bottom: 8.2rem;
        }
        .disclaimer { font-size: 0.9rem; padding: 0.75rem 0.8rem; }
        .bubble-text { font-size: 1rem; }
        [data-testid="stChatMessage"] { border-radius: 14px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_answerer() -> Answerer:
    return Answerer(Retriever())


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("recent", [])
    st.session_state.setdefault("stick_to_bottom", False)


def install_chat_autoscroll() -> None:
    st.html(
        """
        <div id="chat-scroll-anchor"></div>
        <script>
        (() => {
          const scrollToBottom = () => {
            const scroller = document.querySelector('[data-testid="stAppScrollToBottomContainer"]');
            if (!scroller) return;
            const messages = document.querySelectorAll('[data-testid="stChatMessage"]');
            const last = messages[messages.length - 1];
            if (last) last.scrollIntoView({ block: "end", inline: "nearest" });
            scroller.scrollTop = scroller.scrollHeight;
          };
          const stickToBottom = (ms = 2500) => {
            window.__chatStickUntil = Date.now() + ms;
            scrollToBottom();
            requestAnimationFrame(scrollToBottom);
          };
          window.__chatScrollToBottom = scrollToBottom;
          window.__chatStickToBottom = stickToBottom;
          if (!window.__chatAutoScrollInstalled) {
            window.__chatAutoScrollInstalled = true;
            document.addEventListener("click", (event) => {
              const target = event.target;
              if (!(target instanceof Element)) return;
              if (target.closest('[data-testid="stChatInput"] button')) stickToBottom();
            }, true);
            document.addEventListener("keydown", (event) => {
              if (event.key !== "Enter" || event.shiftKey) return;
              const target = event.target;
              if (target instanceof Element && target.closest('[data-testid="stChatInput"]')) {
                stickToBottom();
              }
            }, true);
            const observer = new MutationObserver(() => {
              if (window.__chatStickUntil && Date.now() < window.__chatStickUntil) {
                scrollToBottom();
              }
            });
            observer.observe(document.documentElement, { childList: true, subtree: true });
          }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def scroll_chat_to_bottom() -> None:
    st.html(
        """
        <div id="chat-scroll-anchor"></div>
        <script>
        (() => {
          if (window.__chatStickToBottom) {
            window.__chatStickToBottom(2500);
            return;
          }
          const scroller = document.querySelector('[data-testid="stAppScrollToBottomContainer"]');
          if (scroller) scroller.scrollTop = scroller.scrollHeight;
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def conversation_history() -> list[dict]:
    history = []
    pending_question = None
    for message in st.session_state.messages:
        if message["role"] == "user":
            pending_question = message["content"]
        elif message["role"] == "assistant" and pending_question:
            history.append(
                {
                    "question": pending_question,
                    "answer": message["content"],
                }
            )
            pending_question = None
    return history


def remember(question: str, answer: str) -> None:
    recent = [item for item in st.session_state.recent if item["question"] != question]
    recent.append({"question": question, "answer": answer})
    st.session_state.recent = recent[-MAX_RECENT:]


def render_assistant(message: dict) -> None:
    st.markdown(
        f'<div class="bubble-text">{wrap_codes(message["content"])}</div>',
        unsafe_allow_html=True,
    )
    result = message.get("result") or {}
    if result and not result.get("sufficient", True):
        st.markdown(
            '<div class="note">המדריך לא נותן תשובה חד-משמעית לשאלה הזו.</div>',
            unsafe_allow_html=True,
        )
    citations = result.get("citations") or []
    pages = result.get("pages") or []
    if citations or pages:
        with st.expander("מקורות מהמדריך", expanded=False):
            for citation in citations:
                st.markdown(
                    f'<div class="citation">עמוד {citation["page"]}: {wrap_codes(citation["quote"])}</div>',
                    unsafe_allow_html=True,
                )
            shown = set()
            for page in pages:
                if page in shown:
                    continue
                shown.add(page)
                image = ROOT / "data" / "pages" / f"page_{page:03d}.png"
                if image.exists():
                    st.caption(f"עמוד {page}")
                    st.image(str(image), width="stretch")


def enqueue(question: str) -> None:
    question = (question or "").strip()
    if not question:
        return
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "user" and messages[-1]["content"] == question:
        return
    messages.append({"role": "user", "content": question})
    st.session_state.stick_to_bottom = True


def unanswered_question() -> str | None:
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "user":
        return messages[-1]["content"]
    return None


def answer_pending(question: str) -> None:
    history = conversation_history()
    try:
        with st.spinner("מחפש במדריך..."):
            result = get_answerer().answer(question, ANSWER_MODEL, history=history)
    except Exception:
        result = {
            "sufficient": False,
            "answer": "לא הצלחתי לקבל תשובה כרגע. נסו לשלוח את השאלה שוב.",
            "citations": [],
            "pages": [],
        }
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "result": result,
        }
    )
    remember(question, result["answer"])


init_state()
install_chat_autoscroll()

with st.sidebar:
    st.markdown("## השיחה")
    if st.button("שיחה חדשה", type="primary", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("שאלות ותשובות אחרונות נשמרות כאן כל עוד האפליקציה פתוחה.")
    if not st.session_state.recent:
        st.caption("עדיין אין שאלות בשיחה הזו.")
    for index, item in enumerate(reversed(st.session_state.recent)):
        label = item["question"]
        if len(label) > 54:
            label = label[:54] + "…"
        if st.button(label, key=f"recent-{index}-{item['question']}", width="stretch"):
            enqueue(item["question"])
            st.rerun()

st.markdown(
    """
    <div class="app-hero">
      <h1>מדריך השגחת כשרות בצה״ל</h1>
      <p>שאלו שאלה, ואפשר להמשיך לשאול שאלות המשך באותה שיחה</p>
    </div>
    <div class="disclaimer">
      כלי לימודי על בסיס מדריך השגחת הכשרות בצה״ל. התשובה נשענת רק על קטעים שנשלפו מהמדריך,
      ואינה פוסקת הלכה מעבר למקור. במקרה של ספק יש לפנות לרבנות היחידה.
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-card">
          <h2>אפשר להתחיל מכאן</h2>
          <p>כתבו שאלה למטה, או בחרו אחת מהשאלות לדוגמה. אחרי תשובה אפשר לשאול שאלת המשך.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for suggestion in SUGGESTIONS:
        if st.button(suggestion, key=f"suggest-{suggestion}", width="stretch"):
            enqueue(suggestion)
            st.rerun()

prompt = st.chat_input("כתבו שאלה על המדריך...")
if prompt:
    enqueue(prompt)

for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "📖"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "user":
            st.markdown(
                f'<div class="bubble-text">{wrap_codes(message["content"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            render_assistant(message)

if st.session_state.stick_to_bottom:
    scroll_chat_to_bottom()

pending = unanswered_question()
if pending:
    with st.chat_message("assistant", avatar="📖"):
        answer_pending(pending)
        render_assistant(st.session_state.messages[-1])
    scroll_chat_to_bottom()
    st.rerun()

if st.session_state.stick_to_bottom:
    scroll_chat_to_bottom()
    st.session_state.stick_to_bottom = False
