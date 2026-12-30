---
name: Hebrew Kashrut RAG
overview: "RAG עברי רזה למדריך הכשרות: קודם ניסוי חילוץ על 6 עמודי מדגם, בלי לנעול Vision-First או Unstructured מראש. אחר כך צ'אנקים לפי כרטיס/סעיף/שורת טבלה, חיפוש היברידי, ותשובה עם צילום העמוד. דמו ל-עד כ-20 מתנסים בתקציב של עד כ-10$."
todos:
  - id: sample-extract
    content: Run the 6-page extraction experiment comparing PyMuPDF text, page PNGs, and gpt-6-luna vision JSON, including number-set and number-context checks
    status: completed
  - id: choose-extract
    content: Choose the extraction path from the sample results, then extract all 140 pages without storing Base64 in Chroma
    status: completed
  - id: structure-chunks
    content: Chunk by card, section, or table row; keep raw Hebrew text for answers and add image/table descriptions only as extra search text
    status: pending
  - id: hybrid-search
    content: Build Chroma plus safe Hebrew BM25 normalization, then compare vector-only vs hybrid on hard questions
    status: pending
  - id: answer-eval
    content: Compare gpt-6-luna vs gpt-6.1-terra on the same questions and keep the cheaper model if Hebrew answers stay faithful
    status: pending
  - id: public-demo
    content: Build a Hebrew RTL Streamlit demo that shows the source page image, set an OpenAI spend limit, and deploy from the private GitHub repo
    status: pending
isProject: false
---

# המלצת ארכיטקטורה ל-RAG של מדריך הכשרות

## אילוצים

- יש אישור להשתמש בספר. הדמו יציג תשובה, מקור, וצילום של העמוד הרשמי.
- השימוש לימודי, אישי, לקורות חיים, ולרווחת משגיחי כשרות.
- עד כ-20 מתנסים. תקציב כולל עד כ-10$.
- להישאר רזים, בלי להתפשר על עברית תקינה: סדר קריאה, מספרים, טבלאות, וממשק RTL.
- לא לנחש את שיטת החילוץ. קודם ניסוי על 6 עמודים.

## מה נבדק בפרויקט עכשיו

- הריפו [NitayBrandriss/kosher-rag](https://github.com/NitayBrandriss/kosher-rag) הוא **פרטי**, על הענף `rag_app_start`.
- מותקנים: `chromadb`, `langchain_openai`, `openai`, `python-dotenv`.
- לא מותקנים: `pymupdf`, `pypdf`, `unstructured`, `Pillow`, `streamlit`, `rank_bm25`.
- המדריך: 140 עמודים, כ-12.3MB, גודל עמוד A5 (`419.5 x 595.3` נקודות), כ-475 סימוני תמונה.
- ב-150 DPI עמוד יוצא בערך `874 x 1240`; ב-200 DPI בערך `1165 x 1654`.
- מודלים עדכניים לשימוש: `gpt-6-luna` ב-0.10$/0.50$ למיליון טוקנים, `gpt-6.1-terra` ב-1$/5$, `text-embedding-3-small` ב-0.02$. שני מודלי הצ'אט מקבלים תמונה.
- ברירת המחדל של `gpt-6-luna` היא `reasoning.effort=medium`. טוקני reasoning נספרים כפלט ועלולים לייקר את החילוץ. בניסוי ובחילוץ המלא לקבע `none` או `low`.

### שכבת הטקסט ב-6 עמודי המדגם

- עמוד 10, נוהל רציף: עברית קריאה ברובה. זה העמוד שבו חילוץ טקסט רגיל עשוי להספיק.
- עמוד 14, חרקים: נשארים בעיקר שמות. התמונות עצמן לא נכנסות לשכבת הטקסט, ויש ניקוד משובש כמו `עַש ְׁנּור הקמח`.
- עמוד 60, כרטיסי כלים: הכללים קריאים, אבל כמה כלים יושבים על אותו עמוד. אסור למזג מחבת עם מגרדת.
- עמוד 33, נפה: מספרים קופצים, למשל `חיילים. 500` ו-`מש. 50`, והאיורים מופיעים ככיתוב בלבד.
- עמוד 43, טבלת חלה: הטבלה קיימת כטקסט, אבל שורות נשברות וסדר העמודות לא אמין.
- עמוד 134, נספח: סדר עמודות ומשפטים הפוך. `05-03-01` שרד, אבל `רבצ״ר` יצא `ר״רבצ`.

המסקנה: אסור לבחור שיטה אחת לכל 140 העמודים לפני שרואים את 6 העמודים האלה.

## מה נשאר מהתוכנית

- בלי Open Slate: בלי S3, Redis, Celery, Next.js, FastAPI, Docker, AWS.
- טקסט החיפוש נפרד מהתוכן הגולמי שנשלח לתשובה.
- Hybrid Search: וקטורים + BM25.
- תשובה רק מהמקורות שנשלפו, בלי הלכה חיצונית, עם חריגים של יחידה / כוורת / פילבוקס / רכש חוץ.
- דמו Streamlit עם הבהרה לימודית, וסט בדיקה למדידה ול-README.

## מה אימצתי מהביקורת, ומה לא

### Vision-First כמסלול ראשי: לא נועלים מראש
הבעיה שהמבקר תיאר נכונה: בעמודים 33, 43 ו-134 שכבת הטקסט שוברת מספרים, טבלאות וסדר. Unstructured באמת כבד ב-Windows ועדיין לא מותקן כאן.

אבל עמוד 10 כבר קריא. Vision עלול להמציא כלל או לשייך מספר למוצר הלא נכון. לכן Vision נכנס לניסוי כמתמודד ראשי, לא כהחלטה סגורה לכל הספר.

עלות אינה הסיבה לדחות Vision. עמוד A5 ב-200 DPI נשאר בערך `1165 x 1654`. גם אם כל עמוד עולה כמה אלפי טוקני תמונה ועוד פלט JSON, 140 עמודים ב-`gpt-6-luna` אמורים להישאר בעשרות סנטים, לא בדולרים רבים. הסיכון הוא דיוק, לא המחיר.

### בדיקת set של מספרים: לאמץ, עם תוספת
השוואת המספרים מול PyMuPDF טובה כי היא לא תלויה בסדר RTL. היא לא תופסת מקרה שבו המספרים נכונים אבל הכלל הוצמד למוצר הלא נכון. לכן לכל מספר חשוד בודקים גם את 20–30 התווים שלידו, ובודקים ידנית עמודים עם פער.

### לא לשמור Base64 ב-Chroma: לאמץ
לשמור PNG/WebP מוקטן בדיסק, וב-Chroma רק נתיב ומטא-דאטה. Base64 נוצר בזיכרון רק בזמן תשובה, ורק ל-1–2 עמודים ויזואליים מובילים.

### לא למזג כרטיסים ולא להחליף טקסט בסיכום: לאמץ
יחידת הצ'אנק היא כרטיס, סעיף, או שורת טבלה עם הכותרות. תיאור תמונה או טבלה נוסף לטקסט החיפוש, ולא מחליף אותו. `chunk_by_title` עם מיזוג קטעים קצרים נדחה למדריך הזה.

### לא להסיר תחיליות בעיוורון: לאמץ
הדוגמאות נכונות: `מחבת` אינו `חבת`, `משגיח` אינו `שגיח`, `שבת` אינו `בת`. נרמול בטוח בלבד: ניקוד, אותיות סופיות, גרשיים ומקפים. character n-grams רק אם הבדיקה מראה ש-`במחבת` מפספס את `מחבת`.

### לדחות reranker והשוואת embeddings: לאמץ ל-MVP
Chroma נשאר. לא שולחים 20–40 צ'אנקים מלאים למודל התשובה. שולפים רחב, חותכים ל-4–6, ורק אותם שולחים לתשובה. `text-embedding-3-small` נשאר אלא אם השליפה נכשלת.

### להציג PNG של העמוד במקום רק `#page=`: לאמץ
מתחת לתשובה יוצג צילום העמוד. קישור ל-PDF נשאר כתוספת, לא כדרך היחידה לראות את המקור.

### ריפו ציבורי: לא נדרש
Streamlit Community Cloud יכול לפרוס אפליקציה ציבורית מריפו פרטי. הריפו הנוכחי כבר פרטי. אין צורך להפוך אותו לציבורי כדי שאנשים יתנסו. אם בהמשך הריפו יהפוך לציבורי, צריך לוודא שהאישור לספר כולל גם הפצה של הקובץ עצמו ב-GitHub.

### תקרת תקציב: לאמץ
להגדיר ב-OpenAI Hard Spend Limit של 10$. מונה בתוך Streamlit לא מספיק, כי האפליקציה נרדמת והזיכרון מתאפס. בתקציב נכללים גם חילוץ Vision, תמונות בזמן תשובה, והרצות בדיקה חוזרות.

## ניסוי החילוץ על 6 עמודים

עמודים: 10, 14, 33, 43, 60, 134.

לכל עמוד:
1. לחלץ טקסט עם PyMuPDF, כולל ניסיון `sort=True`.
2. לרנדר PNG ב-200 DPI.
3. לשלוח את ה-PNG ל-`gpt-6-luna` עם `reasoning.effort=none` או `low`, ולבקש JSON: כותרות, כרטיסים, טבלאות Markdown, תיאור איורים, ומספרים.
4. להשוות את set המספרים, ואת ההקשר הקצר ליד כל מספר.
5. לקרוא בעיניים מול צילום העמוד.

Unstructured לא נכנס לניסוי הראשון. הוא לא מותקן, ו-`hi_res` ב-Windows דורש Poppler, Tesseract ועברית. אם שני המסלולים האחרים ייכשלו, אפשר לחזור אליו.

הכרעה אחרי הניסוי:
- אם Vision קריא יותר ושומר מספרים והקשר, הוא המסלול הראשי לכל 140 העמודים.
- אם עמודי נוהל רציפים טובים יותר ב-PyMuPDF, ו-Vision מנצח רק בטבלאות/תמונות/נספחים, עושים מסלול מעורב.
- אם Vision ממציא כללים גם אחרי תיקון הפרומפט, לא משתמשים בו כמקור יחיד.

## מבנה קבצים מינימלי

```text
kosher-rag/
  app.py
  requirements.txt
  README.md
  Docs/מדריך השגחת כשרות בצה״ל 4.11.25.pdf
  scripts/01_extract_sample.py
  data/pages/page_010.png
  data/extract_sample/page_010.pymupdf.txt
  data/extract_sample/page_010.vision.json
  data/extract_sample/report.md
  eval/questions.json
```

`requirements.txt` לשלב הניסוי: `pymupdf`, `pillow`, `openai`, `python-dotenv`. את `streamlit`, `chromadb` ו-BM25 מוסיפים רק אחרי שבוחרים מסלול חילוץ.

## הסקריפט הראשון: `scripts/01_extract_sample.py`

הסקריפט עדיין לא נכתב. אחרי אישור הוא יעשה רק את ניסוי 6 העמודים:

- לטעון את `.env`
- לפתוח את ה-PDF עם PyMuPDF
- לכל עמוד מדגם לשמור PNG, טקסט PyMuPDF, JSON של Vision, ורשימת מספרים
- לכתוב `data/extract_sample/report.md` עם פערי מספרים, פערי הקשר, והערכת עלות בפועל מה-`usage` של OpenAI
- לא לבנות עדיין אינדקס, ממשק, או חילוץ של כל 140 העמודים

שלד הקריאה ל-Vision:

```python
response = client.responses.create(
    model="gpt-6-luna",
    reasoning={"effort": "none"},
    input=[{
        "role": "user",
        "content": [
            {"type": "input_text", "text": PROMPT},
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": "high"},
        ],
    }],
)
```

הפרומפט ידרוש להעתיק מספרים, מק״טים וקודי הוראה כמו שהם, לא לנחש טקסט חסר, ולהחזיר JSON בלבד.

## אחרי שבוחרים מסלול חילוץ

1. לחלץ את 140 העמודים במסלול שנבחר, ולשמור צילומי עמוד.
2. לבנות צ'אנקים לפי כרטיס / סעיף / שורת טבלה.
3. לאנדקס ב-Chroma עם `text-embedding-3-small`, ובמקביל BM25 עם נרמול בטוח.
4. להשוות Vector-Only מול Hybrid על 10–15 שאלות קשות.
5. להשוות `gpt-6-luna` מול `gpt-6.1-terra` על אותן שאלות.
6. לבנות Streamlit בעברית RTL, עם צילום העמוד מתחת לתשובה.
7. לפרסם מריפו פרטי ל-Streamlit Community Cloud, אחרי Hard Spend Limit של 10$.

## כללי תשובה

- לענות רק מתוך הקטעים שנשלפו
- לא להשלים הלכה מעבר למדריך
- לציין תנאי, חריג, או הבדל בין יחידה / כוורת / פילבוקס / רכש חוץ
- להחזיר עמוד, סעיף, ציטוט קצר, וצילום העמוד
- אם אין מקור ברור, לומר שהמדריך לא נותן תשובה חד-משמעית

## שאלות בדיקה ראשונות

- "נמצאו 3 חרקים באורז, מה עושים?"
- "עד מתי מותר להשתמש בקטניות אחרי ברירה?"
- "איך מסמנים מחבת, ומה הדין בשבת?"
- "האם מותר לשנות טמפרטורה בעגלת חימום?"
- "האם סופגניות חייבות בהפרשת חלה?"
- "מה בודקים ברשת של נפת הקמח?"
- שאלה שאין עליה תשובה במדריך
