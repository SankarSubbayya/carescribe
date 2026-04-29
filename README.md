# CareScribe

> *Clinical knowledge that writes itself, safely.*

An **ambient clinical knowledge wiki** built on [Reboot](https://reboot.dev). Clinicians dump their conversations — case discussions, M&M notes, research summaries, protocol updates — and a librarian agent progressively distills them into a small, well-structured set of clinical reference pages. Every page edit is gated by **MedGemma** — a clinically-tuned LLM hosted on [RunPod](https://runpod.io) — which flags drug-dose errors, missing contraindications, and dangerous omissions **before** content is published. Knowledge capture happens in the background; safety review happens by default.

Built for the 2026-04-29 hackathon. Forked from [`reboot-dev/reboot-agent-wiki`](https://github.com/reboot-dev/reboot-agent-wiki).

---

## Why this exists

Clinical teams accumulate institutional knowledge in Slack threads, meeting notes, M&M discussions, and email. That knowledge is lost the moment people move on. Generic wikis don't fix this because:

1. **Clinicians don't write them** — too high friction.
2. **What gets written isn't safety-checked** — a wiki page about renal dosing without contraindication notes is *worse* than no page at all.

This project solves both:

- **Librarian agent** writes pages *from the transcripts clinicians already produce*, so the marginal effort to capture knowledge is zero.
- **Clinical reviewer** (MedGemma) enforces safety on every edit, so what reaches the wiki is trustworthy.

---

## Architecture

```mermaid
graph TB
    subgraph Users["Clinicians"]
        U[Clinician chat / file upload]
    end

    subgraph Reboot["Reboot — durable state + workflow"]
        UI[React UI<br/>wiki / page / transcript views]
        AgWiki[(Wiki state<br/>name, description,<br/>markdown body,<br/>transcripts map)]
        AgPage[(Page state<br/>title, markdown)]
        AgTrans[(Transcript state<br/>messages)]
        Lib["<b>Librarian agent</b><br/>Pydantic AI<br/>workflow: ingest"]
    end

    subgraph TR["TokenRouter — LLM gateway"]
        Models["openai/gpt-4o-mini<br/>(general reasoning)"]
    end

    subgraph RP["RunPod Serverless — GPU"]
        MedGemma["MedGemma-4B-it<br/>(clinical reviewer)"]
    end

    subgraph Goose["Goose — agent client"]
        MCPClient["MCP client"]
    end

    U -->|chat| UI
    UI -->|"add_transcript<br/>(MCP or REST)"| AgWiki
    Goose -->|MCP tools| AgWiki
    MCPClient -.->|create_wiki<br/>add_transcript<br/>show_wiki<br/>show_page| Reboot

    AgWiki -- "schedule()" --> Lib
    Lib -- get_wiki / get_page --> AgWiki
    Lib -- get_page --> AgPage
    Lib -- read transcript --> AgTrans

    Lib -->|reasoning| TR
    TR -->|response| Lib

    Lib -->|"clinical_reviewer<br/>(draft title + content)"| RP
    RP -->|"safe / concerns / suggested_rewrite"| Lib

    Lib -- update_page / create_page --> AgPage
    Lib -- update_wiki --> AgWiki

    AgPage -->|markdown| UI
    AgWiki -->|markdown| UI

    classDef sponsor fill:#e8f4fd,stroke:#1976d2,stroke-width:2px
    classDef state fill:#fff3e0,stroke:#f57c00,stroke-width:1px
    classDef agent fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    class Reboot,TR,RP,Goose sponsor
    class AgWiki,AgPage,AgTrans state
    class Lib,MCPClient agent
```

### Data flow on a clinical transcript

```mermaid
sequenceDiagram
    participant C as Clinician
    participant R as Reboot Wiki
    participant L as Librarian (Pydantic AI)
    participant T as TokenRouter
    participant M as MedGemma (RunPod)

    C->>R: add_transcript(case discussion)
    R->>R: schedule ingest workflow
    R->>L: ingest(transcript)
    L->>T: read wiki + draft page (general LLM)
    T-->>L: draft markdown
    L->>M: clinical_reviewer(title, draft)
    M-->>L: "Concern: missing eGFR threshold for metformin"
    L->>T: rewrite addressing concerns
    T-->>L: revised draft
    L->>M: clinical_reviewer(title, revised)
    M-->>L: "Acceptable. No major concerns."
    L->>R: update_page(title, vetted content)
    L->>R: update_wiki(table of contents)
    R-->>C: wiki updated
```

---

## Sponsor stack — each one does load-bearing work

| Sponsor | Role | Verifiable via |
|---|---|---|
| **[Reboot](https://reboot.dev)** | Durable wiki state + librarian workflow + chat UI + MCP server | `rbt dev run` boots `agent-wiki` at `localhost`; state persists across restarts |
| **[TokenRouter](https://tokenrouter.com)** | Cheap general LLM for the librarian (`openai/gpt-4o-mini`) | `wiki.py:_librarian_model` uses `OpenAIProvider(base_url="https://api.tokenrouter.com/v1")` |
| **[RunPod](https://runpod.io)** | Hosts MedGemma-4B-it as the clinical reviewer endpoint | `clinical_reviewer` tool POSTs to `api.runpod.ai/v2/<id>/openai/v1/chat/completions` |
| **Goose** | Agent client that drives the wiki via MCP | `mcp_servers.json` is pre-configured; `goose session` connects |

**Why each is load-bearing:**

- Without **Reboot** there's no durable state, no scheduled librarian workflow, and no UI.
- Without **TokenRouter** the librarian has no general LLM and can't draft pages.
- Without **RunPod** there's no specialized clinical reviewer — MedGemma is gated on HuggingFace and isn't in TokenRouter's catalog, so self-hosting on RunPod is the only path.
- Without **Goose** there's no agent-driven user interface (per hackathon mandate).

---

## Quick start

### Prerequisites

- Python 3.12 with [`uv`](https://docs.astral.sh/uv/) installed
- Node.js 20+ for the web UI
- A [TokenRouter](https://tokenrouter.com) API key
- A [RunPod](https://runpod.io) Serverless vLLM endpoint running `google/medgemma-4b-it`
  - See [Deploying the reviewer endpoint](#deploying-the-reviewer-endpoint) below

### Install

```bash
cd reboot-agent-wiki

# Create venv + install Python deps
uv venv --python 3.12 .venv
uv pip install 'httpx>=0.27,<1.0' 'uuid7>=0.1.0' 'anyio>=4.0.0' \
               'pydantic-ai-slim[openai]>=1.0.0' 'reboot==1.0.4' 'pytest>=7.4'

# Generate Python + React bindings from api/
PATH="$PWD/.venv/bin:$PATH" rbt generate

# Build the React UI
cd web && npm install && npm run build && cd ..
```

### Configure

Create `.env` in the project root:

```bash
# TokenRouter (general LLM for the librarian)
TOKEN_ROUTER_API_KEY=sk-...

# RunPod (MedGemma clinical reviewer)
RUNPOD_API_KEY=rpa_...
RUNPOD_MEDGEMMA_ENDPOINT_ID=<your-endpoint-id>
RUNPOD_MEDGEMMA_MODEL=google/medgemma-4b-it

# Optional overrides
TOKEN_ROUTER_BASE_URL=https://api.tokenrouter.com/v1
LIBRARIAN_MODEL=openai/gpt-4o-mini
```

### Run

```bash
# Terminal 1 — backend
set -a && source .env && set +a
PATH="$PWD/.venv/bin:$PATH" rbt dev run

# Terminal 2 — Vite dev server
cd web && npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

### Try it

Once running, exercise the system through the [MCPJam Inspector](https://github.com/MCPJam/inspector) (Goose works equivalently):

```bash
npx @mcpjam/inspector@v2.4.0 --config mcp_servers.json --server agent-wiki
```

Sample prompts:

1. `Create a wiki called "Clinical Reference" for our internal medicine team.`
2. ```
   Attach this conversation as a transcript:
   Dr A: 65-year-old with T2DM and CKD3a (eGFR 38) on metformin 1g BID. What's our protocol?
   Dr B: We hold metformin below eGFR 30 absolute, but at 30-45 we dose-reduce to 500mg BID and recheck eGFR every 3 months.
   Dr A: And add SGLT2 if A1c still uncontrolled?
   Dr B: Yes — empagliflozin 10mg starting dose, monitor for euglycemic DKA.
   ```
3. `Show me the Clinical Reference wiki.`

Watch the backend log for `librarian[wiki=...] tool call clinical_reviewer(...)` — that's the MedGemma gate firing.

---

## Deploying the reviewer endpoint

In the [RunPod console](https://www.runpod.io/console/serverless):

1. **New Endpoint → vLLM template** (by `runpod-workers`)
2. **Hugging Face Model**: `google/medgemma-4b-it`
3. **HF Token**: paste your `hf_...` token (gated model, requires acceptance at [huggingface.co/google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it))
4. **GPU**: 24GB tier (RTX 4090, A5000, L4)
5. **Max workers**: 1 (saves credits during demo)
6. **Idle timeout**: 5 sec
7. Deploy → wait ~2-5 min for the worker to pull the model

After deployment, copy the **endpoint ID** (`xxxxxxxxxxxxxxxx`) into `.env` as `RUNPOD_MEDGEMMA_ENDPOINT_ID`.

Verify with:

```bash
curl -s -X POST "https://api.runpod.ai/v2/$RUNPOD_MEDGEMMA_ENDPOINT_ID/openai/v1/chat/completions" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/medgemma-4b-it",
    "messages": [
      {"role": "system", "content": "You are a clinical safety reviewer. Reply concisely."},
      {"role": "user", "content": "Patient on metformin 1g BID, eGFR 38. Any concerns?"}
    ],
    "max_tokens": 200
  }' | python3 -m json.tool
```

You should see a clinically-correct response (e.g., flagging metformin contraindication and lactic acidosis risk).

---

## State model

- **`Wiki`** — a knowledge base. Holds `name`, `description`, `content` (a single markdown blob), and a `transcripts` map. The table of contents and cross-references all live inside `content`. Links to other state instances are URIs of the form `<StateType>:<state_id>` — `Page:abc123`, `Transcript:xyz789`.
- **`Page`** — a unit of clinical knowledge. Holds `title` and markdown `content`. Pages are referenced from the wiki and from one another via `Page:<state_id>` URIs.
- **`Transcript`** — a raw clinical conversation, stored as a list of `{role, content}` messages. Belongs to exactly one wiki.
- **`User`** — per-user state mapping wiki names to opaque wiki state IDs.

---

## The librarian's tools

| Tool | Purpose |
|---|---|
| `get_wiki` | Read the wiki's current name, description, markdown body |
| `update_wiki` | Rewrite the wiki's markdown body (table of contents) |
| `get_page` | Read a page's title + markdown |
| `update_page` | Rename + rewrite a page (gated by clinical_reviewer per system prompt) |
| `create_page` | Create a new page (gated by clinical_reviewer per system prompt) |
| **`clinical_reviewer`** | **Submit draft to MedGemma on RunPod for safety review. Returns natural-language feedback. Called BEFORE any page write.** |

The system prompt enforces: **draft → review → rewrite if needed → commit**. The librarian iterates up to 3 review cycles per page.

---

## Project layout

```
reboot-agent-wiki/
├── api/agent_wiki/v1/wiki.py          State models + method declarations
├── backend/
│   ├── api/                           Generated Python bindings (rbt generate)
│   └── src/
│       ├── main.py                    Application entrypoint
│       └── servicers/wiki.py          Servicers + librarian + clinical_reviewer
├── web/
│   ├── api/                           Generated React bindings
│   └── ui/
│       ├── wiki_view/                 Renders Wiki markdown
│       ├── page_view/                 Renders Page markdown
│       └── transcript_view/           Renders raw Transcript
├── mcp_servers.json                   MCP server config (for Goose / MCPJam)
└── .env                               Secrets (gitignored)
```

---

## Tests

```bash
PATH="$PWD/.venv/bin:$PATH" pytest backend/
```

Tests use Pydantic AI's `FunctionModel` to mock the librarian, so no real LLM calls are made — they exercise servicer CRUD and the `Wiki.ingest` workflow shape.

---

## Phase 2 (stretch) — Lightsprint integration

Currently, wiki pages live in Reboot's durable state. Phase 2 would sync them to a git repo (`pages/<id>.md`) so [Lightsprint](https://lightsprint.ai) can ship plain-English page-edit requests as PRs. The MedGemma reviewer would then run as a CI step on every PR — clinical-safety gating becomes a first-class part of the merge process. *Not implemented yet.*

---

## Safety disclaimer

This is a **knowledge-base assistant**, not individualized medical advice. Pages produced by this system are *summaries of clinician-supplied conversations*, vetted for obvious safety errors but not validated against current published guidelines or any specific patient context. Clinicians using this tool retain full responsibility for treatment decisions.

---

## Credits

- Forked from [reboot-dev/reboot-agent-wiki](https://github.com/reboot-dev/reboot-agent-wiki) — the original generic wiki framework
- [MedGemma](https://huggingface.co/google/medgemma-4b-it) by Google Health AI Developer Foundations
- Built for the 2026-04-29 hackathon
