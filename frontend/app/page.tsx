"use client";

import { FormEvent, useMemo, useState } from "react";

type Citation = { page: number; quote: string };
type AskResult = {
  sufficient: boolean;
  answer: string;
  citations: Citation[];
  pages: number[];
  image_urls: string[];
};
type Message = {
  role: "user" | "assistant";
  content: string;
  result?: AskResult;
  error?: string;
};

const SUGGESTIONS = [
  "האם סופגניות חייבות בהפרשת חלה?",
  "נמצאו 3 חרקים באורז, מה עושים?",
  "מי נותן הכשרות בכפר נופש?",
];
const MAX_QUESTIONS = 10;

function withCodes(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*|\d{2}-\d{2}-\d{2})/g);
  return parts.map((part, index) => {
    if (/^\d{2}-\d{2}-\d{2}$/.test(part)) {
      return (
        <span className="ltr" dir="ltr" key={`${part}-${index}`}>
          {part}
        </span>
      );
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={`${part}-${index}`}>{part.slice(2, -2)}</strong>;
    }
    return <span key={`${part}-${index}`}>{part}</span>;
  });
}

export default function HomePage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [zoom, setZoom] = useState<string | null>(null);

  const asked = useMemo(
    () => messages.filter((message) => message.role === "user").length,
    [messages],
  );
  const remaining = Math.max(0, MAX_QUESTIONS - asked);

  function historyFrom(current: Message[]) {
    const history: { question: string; answer: string }[] = [];
    let question = "";
    for (const message of current) {
      if (message.role === "user") {
        question = message.content;
      } else if (question) {
        history.push({ question, answer: message.content });
        question = "";
      }
    }
    return history.slice(-6);
  }

  async function ask(question: string) {
    const text = question.trim();
    if (!text || pending || remaining <= 0) {
      return;
    }
    const nextMessages: Message[] = [...messages, { role: "user", content: text }];
    setMessages(nextMessages);
    setDraft("");
    setPending(true);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, history: historyFrom(messages) }),
      });
      const payload = await response.json();
      if (!response.ok) {
        setMessages([
          ...nextMessages,
          {
            role: "assistant",
            content: payload.error || "לא הצלחתי לקבל תשובה כרגע.",
            error: payload.error || "לא הצלחתי לקבל תשובה כרגע.",
          },
        ]);
        return;
      }
      setMessages([
        ...nextMessages,
        { role: "assistant", content: payload.answer, result: payload },
      ]);
    } catch {
      setMessages([
        ...nextMessages,
        {
          role: "assistant",
          content: "לא הצלחתי לקבל תשובה כרגע. נסו לשלוח את השאלה שוב.",
          error: "לא הצלחתי לקבל תשובה כרגע. נסו לשלוח את השאלה שוב.",
        },
      ]);
    } finally {
      setPending(false);
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(draft);
  }

  return (
    <main className="page">
      <header className="hero">
        <h1>מדריך השגחת כשרות בצה״ל</h1>
        <p>שאלו שאלה, ואפשר להמשיך לשאול שאלות המשך באותה שיחה</p>
      </header>
      <section className="disclaimer">
        כלי לימודי על בסיס מדריך השגחת הכשרות בצה״ל. התשובה נשענת רק על קטעים שנשלפו מהמדריך,
        ואינה פוסקת הלכה מעבר למקור. במקרה של ספק יש לפנות לרבנות היחידה.
      </section>

      {messages.length === 0 && (
        <>
          <section className="empty">
            <h2>אפשר להתחיל מכאן</h2>
            <p>כתבו שאלה למטה, או בחרו אחת מהשאלות לדוגמה. אחרי תשובה אפשר לשאול שאלת המשך.</p>
          </section>
          <div className="suggestions">
            {SUGGESTIONS.map((suggestion) => (
              <button key={suggestion} type="button" onClick={() => void ask(suggestion)}>
                {suggestion}
              </button>
            ))}
          </div>
        </>
      )}

      {messages.map((message, index) => (
        <article className={`bubble ${message.role}`} key={`${message.role}-${index}`}>
          {message.error ? (
            <div className="error">{withCodes(message.content)}</div>
          ) : (
            <div>{withCodes(message.content)}</div>
          )}
          {message.result && !message.result.sufficient && (
            <div className="note">המדריך לא נותן תשובה חד-משמעית לשאלה הזו.</div>
          )}
          {message.result && (message.result.citations.length > 0 || message.result.pages.length > 0) && (
            <details className="sources">
              <summary>מקורות מהמדריך</summary>
              {message.result.citations.map((citation, citationIndex) => (
                <div className="citation" key={`${citation.page}-${citationIndex}`}>
                  עמוד {citation.page}: {withCodes(citation.quote)}
                </div>
              ))}
              {message.result.image_urls.map((url, imageIndex) => (
                <figure key={url}>
                  <figcaption>עמוד {message.result?.pages[imageIndex]}</figcaption>
                  <img
                    className="page-image"
                    src={url}
                    alt={`עמוד ${message.result?.pages[imageIndex]}`}
                    onClick={() => setZoom(url)}
                  />
                </figure>
              ))}
            </details>
          )}
        </article>
      ))}

      {pending && <div className="bubble">מחפש במדריך...</div>}

      <form className="composer" onSubmit={onSubmit}>
        <textarea
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="כתבו שאלה על המדריך..."
          disabled={pending || remaining <= 0}
        />
        <button type="submit" disabled={pending || remaining <= 0 || !draft.trim()}>
          {remaining <= 0 ? "הגעתם למכסת השאלות בדמו" : "שליחה"}
        </button>
        <button
          className="ghost"
          type="button"
          onClick={() => {
            setMessages([]);
            setDraft("");
          }}
        >
          שיחה חדשה
        </button>
      </form>

      {zoom && (
        <div className="lightbox" onClick={() => setZoom(null)}>
          <img src={zoom} alt="צילום עמוד מוגדל" />
        </div>
      )}
    </main>
  );
}
