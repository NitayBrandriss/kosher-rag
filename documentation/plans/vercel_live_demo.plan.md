---
name: Vercel live demo
overview: "Adapt the existing Python retrieval and answer layer for one Vercel URL: Next.js Hebrew chat plus FastAPI. Keep the extraction and eval work that shows how the demo was built. Delete Chroma only after the exported vectors match it."
todos:
  - id: verify-vercel
    content: Recheck current Vercel Services docs for Next.js plus FastAPI, bundle size, and max duration before writing the deploy config.
    status: completed
  - id: export-vectors
    content: Export the existing Chroma embeddings to embeddings.npz without a new OpenAI embedding call.
    status: completed
  - id: regression-npz
    content: Prove the npz search matches Chroma on the 22 scored questions, including the 826 halachic chunks, before deleting Chroma.
    status: completed
  - id: memory-search
    content: Search the saved vectors in memory and keep the current hybrid retrieval settings, including next-page attach.
    status: completed
  - id: fastapi-ask
    content: Add POST /api/ask with server-side history limits, OpenAI timeouts, and budget or rate-limit errors.
    status: completed
  - id: next-chat
    content: Build the Hebrew RTL Next.js chat from one image source, with compressed web images, LTR codes, and mobile zoom.
    status: completed
  - id: vercel-config
    content: Configure one Vercel project. If Services or the Python bundle fails, stop and report it before rewriting the search in TypeScript.
    status: completed
  - id: local-check
    content: Check the three gate questions, a follow-up, a no-source question, a mobile table image, and the budget-error message.
    status: completed
  - id: organize-repo
    content: Move the pipeline and eval into clean folders. Delete only real one-off junk, and delete Chroma only after the regression passes.
    status: completed
  - id: deploy
    content: Merge to main, import that branch in Vercel, set the API key, deploy, and repeat the live checks.
    status: completed
  - id: writeup
    content: Add the live URL to the README and the LinkedIn draft, and keep the known retrieval limits.
    status: completed
isProject: false
---

# Deploy the kashrut demo on Vercel

## Why this shape

The current app in [app.py](app.py) is Streamlit. Vercel does not run Streamlit, so importing the repo as it is will not produce a live demo. The retrieval and answer rules in [scripts/retrieve.py](scripts/retrieve.py) and [scripts/answer.py](scripts/answer.py) stay, because they are already tested.

The public page is Next.js, and the question API is FastAPI, on one `*.vercel.app` URL. That is the portfolio and LinkedIn link. FastAPI is the first path because it calls the same Python that already passed the retrieval gate. A TypeScript rewrite of the search is the fallback only if Vercel cannot run that Python service.

```mermaid
flowchart LR
  visitor[Visitor] --> nextApp[NextChat]
  nextApp -->|"POST /api/ask"| api[FastAPI]
  api --> retrieve[RewriteAndSearch]
  retrieve --> luna[OpenAI]
  luna --> api
  api --> nextApp
  nextApp --> webImages[CompressedPageImages]
  api --> sourcePngs[SourcePngsForTheModel]
```

## What stays the same

- Answer only from retrieved guide chunks, with a short quote, page number, and page image.
- Follow-ups are detected only when there is history and a follow-up cue.
- Search uses the original question and one rewritten query, fused with balanced RRF, 8 chunks, and a cap of 3 chunks per page.
- If a selected page says the table continues on the next page, [attach_next_pages](scripts/retrieve.py) adds that next page. This is the 103 to 104 behavior. It is separate from the unused `expand_pages` helper.
- `OPENAI_API_KEY` stays out of the repository.
- The extraction and evaluation work stays in the repo. It is organized, not deleted. That work is what shows how the chunks and the search were built.

## 1. Confirm Vercel can host this before building around it

Purpose: avoid writing a Next.js and FastAPI split that the current plan cannot deploy.

At the start, recheck the live Vercel docs for:

- Vercel Services syntax for one project with `frontend/` as Next.js and `backend/` as FastAPI (`entrypoint` such as `main:app`, and rewrites that send `/api` to Python).
- Whether that setup is available on the Hobby plan.
- The Python bundle limit, because the function will include `numpy`, `fastapi`, `openai`, and `rank_bm25`.
- `maxDuration`. Each question makes two OpenAI calls in a row: one short rewrite, then one answer. Hobby functions stop at 300 seconds, which is enough for those two calls. The config should still set an explicit timeout so a hung call does not sit until the platform kills it.

The docs checked while writing this plan already describe Services as beta on all plans, with that `vercel.json` shape, a 500 MB Python bundle, and a 300 second Hobby maximum. The implementation still rechecks them, because the product is in beta.

If the first real deploy fails because of Services or the Python bundle, stop and say so. Do not silently rewrite the search into a Next.js route. A TypeScript `/api/ask` route is the alternative only after that failure is reported: cosine search over 1,026 vectors plus BM25 is small enough to move, but it would duplicate the tested Python.

## 2. Export vectors out of Chroma

Purpose: the live function should not open Chroma's SQLite database. Vercel's filesystem is read-only except for temporary scratch space, and Chroma writes when it opens.

Copy the current `kashrut_guide` embeddings once into `data/vectors/embeddings.npz`. Do not call OpenAI again and do not change the embedding model. The file must store chunk ids in the same order as the vectors.

## 3. Prove the file matches Chroma, then switch search

Purpose: a portfolio demo that cites the wrong page is worse than keeping Chroma. The export is accepted only when it reproduces the current search.

Compare file search with Chroma on the 22 scored questions in [eval/questions.json](eval/questions.json):

- The same 826 halachic chunks are searchable. Covers, front matter, the table of contents, and the index stay out.
- Vector order matches `chunks.jsonl` by chunk id.
- Cosine similarity is normalized the same way Chroma's cosine space ranks results.
- Top 5 for each of the 22 questions matches the current Chroma hybrid ranking.

Only after that match, [scripts/retrieve.py](scripts/retrieve.py) uses the file for vectors and keeps BM25 over [data/chunks/chunks.jsonl](data/chunks/chunks.jsonl). Settings stay at equal weight, `answer_k = 8`, and `per_page = 3`. `attach_next_pages` stays. `expand_pages` can go, because nothing uses it and it is not the next-page rule.

The local Streamlit app uses this same search, so the two demos do not drift.

`data/chroma` is deleted only after this comparison passes.

## 4. Add a FastAPI ask endpoint

Purpose: the browser sends one HTTP request. A Vercel function does not keep a Streamlit session.

`backend/main.py` exposes `POST /api/ask`. It calls the existing `Answerer.answer` and returns whether the guide answered, the answer text, citations, page numbers, and image URLs.

Server-side limits, not only checks in the browser:

- Reject an empty question and cap its length.
- Accept at most 6 history turns.
- Cap the length of every history question and answer, and accept only the expected roles. The browser must not be able to send a huge history.
- Keep the existing `max_output_tokens` on both OpenAI calls, and set a client timeout short enough to finish inside the function limit.
- If OpenAI returns `insufficient_quota`, a spend-limit error, or a rate limit, return a clear message that the demo has reached its usage limit. Do not tell the visitor to simply try again.

[scripts/answer.py](scripts/answer.py) reads `data/pages/page_XXX.png` from disk and sends up to 3 images to the model for table and figure pages. The backend must still be able to read those source PNGs. Excluding `data/pages` from the Python bundle would break exactly those questions.

## 5. Build the public chat in Next.js

Purpose: this is the page opened from the portfolio and from LinkedIn. It has to work on a phone.

`frontend/` includes:

- Hebrew RTL layout: title, educational disclaimer, example questions, chat, follow-ups, sources, and page images.
- Calls to `/api/ask`.
- A soft cap of 10 questions in the browser. The real stop is still the OpenAI hard spend limit.
- Instruction codes such as `05-02-14` rendered with `dir="ltr"`, using the same idea as `wrap_codes` in [scripts/answer.py](scripts/answer.py).
- Page images that can be opened larger on a phone.

Images have one source. Do not commit both `data/pages` and a second full copy under `frontend/public/pages`.

- `data/pages/*.png` stays as the model input, because the answerer reads those files.
- The website shows a compressed WebP or JPEG derivative, generated from that same folder, so a phone on a slow connection does not download the 200 DPI PNG.
- The API returns the compressed public URL for display. It does not return a second copy of the PNG tree.

Move [app.py](app.py) to `streamlit_app.py`. Vercel treats a root `app.py` as a Python entrypoint and would try to run Streamlit.

## 6. Configure one Vercel project

Purpose: GitHub import deploys the site and the API together.

Root `vercel.json` uses Vercel Services:

- `frontend/` serves the site.
- `backend/` serves `/api`.
- The Python bundle includes the chunks, the vector file, and the source PNGs the model needs.
- The guide PDF and the heavy extraction dumps are excluded from the function bundle. They can remain in Git without being copied into the function.

`OPENAI_API_KEY` is a Vercel environment variable. It is never committed.

## 7. Check locally before anything is public

Purpose: confirm the new UI still behaves like the tested Python, including the cases a portfolio visitor will try.

- "איך מכשירים כלים?" cites pages 103 and 104, which also checks that next-page attach still runs through the API.
- "איך מכשירים כלים בפילבוקס?" cites page 124.
- "מה אסור לעשות במכשירי חשמל בחג?" cites page 111.
- One follow-up uses the previous question only for search.
- One question the guide does not answer, such as the Shulchan Aruch question in [eval/questions.json](eval/questions.json), returns an insufficient answer and does not invent a ruling.
- One table question on a narrow screen shows a readable image that can be enlarged.
- The budget-error response is checked by simulating the OpenAI error, without spending the real quota.

## 8. Organize the pipeline, and delete only real junk

Purpose: the public repo should look finished, and it should still show the engineering. Deleting the extraction and eval would make this look like a thin chat over a prepared `chunks.jsonl`. Those scripts and the short comparison reports are the part a reviewer can learn from. Deleting `data/extract_full` would also force a paid full re-extraction for any later chunk fix.

Move, do not delete:

- Extraction and chunk-building scripts, including [scripts/01_extract_sample.py](scripts/01_extract_sample.py) through [scripts/07_index_chroma.py](scripts/07_index_chroma.py), into `pipeline/`.
- Retrieval and answer checks, including [scripts/09_compare_retrieval.py](scripts/09_compare_retrieval.py) and [scripts/12_eval_answers.py](scripts/12_eval_answers.py) through [scripts/16_gate_eval.py](scripts/16_gate_eval.py), into `eval/`.
- Short reports such as [data/chroma/retrieval_report.md](data/chroma/retrieval_report.md) and the gate summary stay with `eval/`.

Delete only after the vector regression in step 3 passes:

- `data/chroma` itself, because the running app no longer opens it.
- One-off junk such as `data/pages/page_134_300.png`.
- Bulky debug dumps that are not needed to understand or rebuild the work. Keep `data/extract_full` if it is the source a later chunk fix would rerun from. If a dump is too large for a public repo, say which directory and why before removing it.

Drop the Streamlit Community Cloud section from the README. That is no longer the deploy path. Keep a short note on how the pipeline and eval folders fit the demo.

## 9. Put it on Vercel from main

Purpose: the portfolio link should track the production branch, not a side branch.

After the local checks:

- Merge the work to `main`.
- Import `NitayBrandriss/kosher-rag` in Vercel with Production Branch set to `main`.
- Set `OPENAI_API_KEY` in the project settings.
- Deploy, then repeat the three gate questions, the no-source question, and one table image on the live URL.
- Set a hard monthly OpenAI spend limit of about $10. That step needs your OpenAI login.

Before the repo is made public, confirm once that the permission you have covers publishing the full PDF in a public GitHub repo. Permission for an educational demo is not always the same as permission to publish the file. The first Vercel deploy can stay on a private repo either way.

## 10. Point the write-up at the live URL

Purpose: the portfolio and the LinkedIn draft need the real link.

Update [README.md](README.md) with how to run the Vercel app locally, the known limits, and the live URL. Update [linkedin-draft.md](linkedin-draft.md) with that URL and a line that the demo stays open until the usage allowance runs out.

Known limits stay documented: kitchenette questions can miss page 122, and the frying-pan paraphrase can miss page 60.
