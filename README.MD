# TripMate AI — Dynamic Multi-Agent Travel Planner (MCP, Supervisor, Guardrails & HITL)

**Live Demo:** [https://tripmate-ai-mcp-supervisor-guardrails.onrender.com](https://tripmate-ai-mcp-supervisor-guardrails.onrender.com)

A production-oriented agentic travel planning system built with **LangGraph**, **FastAPI**, **Groq (`openai/gpt-oss-20b`)**, **Model Context Protocol (MCP)**, and **PostgreSQL**. TripMate AI transitions from a static, linear multi-agent pipeline to an intent-driven dynamic graph featuring **model-based input guardrails**, **supervisor routing**, **live MCP tool integrations**, **budget feasibility analysis**, and **Human-in-the-Loop (HITL)** draft review and revision.

---

## 1. Problem Definition & Architectural Evolution

### Why Naive Agent Pipelines Fall Short
1. **Unfiltered Inputs & Boundary Violations:** Passing raw user prompts straight into tool-calling agents wastes tokens on off-topic requests and exposes the system to harmful or unsafe instructions.
2. **Rigid Sequential Execution & Wasted Compute:** A fixed `A -> B -> C -> D` graph runs every specialist even when a query only asks for flights and hotels, increasing latency, external API calls, and LLM token spend.
3. **Tightly Coupled Tool Wrappers:** Hardcoding raw API calls inside each agent node makes tools harder to swap, standardize, or reuse across different agents and clients.
4. **No Human Checkpoint Before Finalization:** Generating a final travel plan in one shot leaves no opportunity for the traveler to review a draft, approve it as-is, or request targeted adjustments before final formatting.

### Three-Stage Progression
* **Part 1 — Sequential Multi-Agent Baseline:** Fixed graph execution with local helper functions and PostgreSQL state persistence.
* **Part 2 — Model Context Protocol (MCP) Integration:** Decoupled external tools behind standardized MCP servers across three patterns: remote HTTP (`Tavily`), local stdio via `uvx` (`AviationStack`), and custom `FastMCP` stdio (`OpenWeather`).
* **Part 3 — Dynamic Supervisor, Guardrails & HITL (This Repository):** Added model-based input validation, dynamic `supervisor` routing with constraint extraction, a dedicated `budget_agent`, PostgreSQL schema isolation (`part3_hitl`), and resumable HITL approval/feedback via LangGraph `interrupt()` and `Command(resume=...)`.

---

## 2. Core Theoretical Concepts

### A. Stateful Agent Graphs & Reducers (`TravelState`)
* **Typed State Schema:** LangGraph models workflows as directed state graphs where each node reads from a shared `TravelState` dictionary and returns partial state updates.
* **List Reducers (`Annotated[list[AnyMessage], operator.add]`):** While scalar fields (`user_query`, `itinerary`, `budget_results`, `final_response`) overwrite with the latest node output, `messages` uses `operator.add` so conversation/execution logs append across steps rather than clobbering prior entries.
* **Structured Constraint Extraction (`trip_constraints`):** Captures `destination`, `origin`, `duration`, `budget`, `travel_style`, and `special_preferences` once at routing time so downstream specialist and itinerary nodes share structured context.

### B. Input Guardrails: Model-Based vs. Deterministic
* **Deterministic Guardrails:** Rely on regexes, keyword blocklists, or hardcoded rules. They are fast and predictable, but brittle against phrasing variations, synonyms, or multi-step jailbreaks.
* **Model-Based Guardrails:** Delegate semantic intent and safety classification to an LLM using a strict schema (`{"allowed": bool, "reason": str}`) paired with a JSON extractor (`_json_from_llm`). This handles nuanced travel relevance and harmful intent better than static rules, while a `try/except` fallback prevents transient parsing issues from breaking valid requests.
* **Early Short-Circuit Routing:** When `guardrail_allowed` is `False`, `route_from_supervisor` routes straight to `guardrail_blocked -> END`, avoiding unnecessary specialist or MCP calls.

### C. Supervisor Pattern & Conditional Routing
* **Centralized Intent Routing:** Instead of hardcoding every edge, `supervisor_agent` inspects the query, chooses only relevant specialist agents (`flight_agent`, `hotel_agent`, `weather_agent`, `budget_agent`), and always includes `itinerary_agent` to synthesize the draft.
* **Canonical Ordering & Dynamic Hopping:** Selected agents are normalized against `AGENT_ORDER` (`flight_agent -> hotel_agent -> weather_agent -> budget_agent -> itinerary_agent`) so dependencies flow in a sensible order, and `route_after_agent` skips unselected nodes dynamically.

### D. Model Context Protocol (MCP) & Transports
MCP standardizes how LLM hosts/clients discover and invoke external tools via JSON-RPC over well-defined transports:
* **`stdio` (Standard I/O):** The client spawns the MCP server as a child process and communicates over `stdin`/`stdout`. Used here for `custom_weather_mcp_server.py` (launched via `sys.executable`) and `aviationstack-mcp` (launched via `uvx`). Because the client manages the subprocess lifecycle, you do not start `custom_weather_mcp_server.py` manually in a separate terminal.
* **Streamable HTTP:** Connects to a remote MCP endpoint over HTTP (`https://mcp.tavily.com/mcp/...`), used for live web/hotel search via `tavily_search`.

### E. Human-in-the-Loop (HITL): `interrupt()`, Checkpointing & `Command(resume=...)`
* **Why Checkpointing Is Mandatory:** Pausing an agent workflow across an asynchronous human review requires saving the graph's execution state and call stack to durable storage (PostgreSQL) keyed by `thread_id`.
* **How `interrupt()` Works:** Calling `interrupt(payload)` inside `human_approval_agent` suspends execution at that exact point and surfaces `payload` (such as `draft_itinerary`, `approval_request`, `selected_agents`, and `supervisor_reasoning`) to the API/UI layer under `__interrupt__`.
* **How `Command(resume=...)` Works:** When the user approves or submits revision feedback, `resume_travel_agent` invokes `travel_graph.invoke(Command(resume={"approved": ..., "feedback": ...}), config={"configurable": {"thread_id": thread_id}})`. LangGraph reloads the checkpoint for that `thread_id`, passes the resume value back as the return value of `interrupt()`, and continues into `final_agent`—which either polishes the approved draft or incorporates the user's feedback before producing the final response.

### F. Database Schema Isolation (`part3_hitl`)
* Reusing a single PostgreSQL database across multiple project iterations can clutter table views or mix state if `thread_id` values collide.
* Creating a dedicated schema (`part3_hitl`) and setting `options="-c search_path=part3_hitl,public"` on the `psycopg` connection scopes Part 3's checkpoint tables cleanly while keeping the same database credentials and connection string.

---

## 3. Tech Stack Breakdown

| Category | Technology / Package | Role in TripMate AI |
| :--- | :--- | :--- |
| **Agent Orchestration** | **LangGraph** (`StateGraph`, `interrupt`, `Command`) | Builds the cyclic/conditional agent graph, manages state reducers, and pauses/resumes HITL execution. |
| **LLM Framework & Model** | **LangChain Core**, **LangChain Groq** (`ChatGroq` with `openai/gpt-oss-20b`) | Powers guardrails, supervisor routing, constraint extraction, specialist synthesis, budget analysis, itinerary drafting, and final polishing. |
| **MCP Layer** | **MCP Python SDK** (`FastMCP`), **`langchain-mcp-adapters`** (`MultiServerMCPClient`), **`uv` / `uvx`** | Exposes custom weather tools (`get_current_weather`, `get_forecast`) and bridges Tavily HTTP + AviationStack stdio MCP tools into LangChain. |
| **External Data APIs** | **OpenWeather API**, **AviationStack API**, **Tavily API** | Supplies live weather/forecasts, airport/airline reference data, and web search results for accommodations and travel context. |
| **Backend & Serving** | **FastAPI**, **Uvicorn**, **Jinja2**, **python-dotenv**, **certifi** | Serves the web UI and REST/JSON endpoints for starting runs (`/plan`) and resuming HITL reviews (`/resume`), with SSL bundle configuration. |
| **Persistence** | **PostgreSQL**, **`psycopg`**, **`psycopg-pool`**, **`langgraph-checkpoint-postgres`** | Persists graph checkpoints and interrupted thread state inside the `part3_hitl` schema. |
| **Frontend & Packaging** | **HTML5**, **CSS3**, **JavaScript**, **Docker** | Renders the planner interface, HITL approval/feedback controls, and final plan view, and packages the app for container deployment. |

---

## 4. Architecture & Data Flow

```text
User Query ──► supervisor_agent
                 │
                 ├── [allowed == False] ──► guardrail_blocked ──► END
                 │
                 └── [allowed == True]
                       │  (extracts trip_constraints + selects ordered agents)
                       ▼
                 route_from_supervisor
                       │
                       ├── flight_agent   (AviationStack MCP via uvx stdio)
                       ├── hotel_agent    (Tavily MCP via streamable_http)
                       ├── weather_agent  (extract_destination + custom_weather_mcp_server.py stdio)
                       ├── budget_agent   (cost categories, risks, savings, feasibility)
                       ▼  (route_after_agent advances along AGENT_ORDER)
                 itinerary_agent  (compiles draft itinerary + approval_request)
                       │
                       ▼
                 human_approval   (interrupt() pauses & saves checkpoint in PostgreSQL)
                       │
                       ▼  (Command(resume={"approved": ..., "feedback": ...}))
                 final_agent      (polishes approved draft or applies revision feedback) ──► END
```

---

## 5. Project Structure & Setup

### Folder Structure

```text
TripMate-AI-MCP-Supervisor-Guardrails-HITL/
├── app.py                          # FastAPI application, UI route, and start/resume endpoints
├── backend.py                      # State, helpers, guardrail + supervisor, specialist agents, HITL, graph & Postgres checkpointer
├── mcp_client.py                   # MultiServerMCPClient config & async tool wrappers + destination extractor
├── custom_weather_mcp_server.py    # FastMCP server providing get_current_weather and get_forecast
├── requirements.txt                # Pinned Python dependencies
├── Dockerfile                      # Container build definition
├── templates/
│   └── index.html                  # Planner UI and HITL review/feedback panel
├── static/
│   ├── style.css                   # Stylesheet
│   └── script.js                   # Client logic for starting trips, handling interrupts, and resuming threads
└── .env                            # Local API keys and DATABASE_URL (not committed)
```

### Local Setup & Execution

#### 1. Clone & Install Dependencies
```powershell
git clone [https://github.com/ritikmangawa/TripMate-AI-MCP-Supervisor-Guardrails-HITL.git](https://github.com/ritikmangawa/TripMate-AI-MCP-Supervisor-Guardrails-HITL.git)
cd TripMate-AI-MCP-Supervisor-Guardrails-HITL

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### 2. Configure Environment Variables (`.env`)
```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=postgresql://user:password@host:5432/dbname?sslmode=require
```

#### 3. Initialize the `part3_hitl` PostgreSQL Schema
Run once in pgAdmin Query Tool or `psql` against your target PostgreSQL database:
```sql
CREATE SCHEMA IF NOT EXISTS part3_hitl;
```
`backend.py` sets `options="-c search_path=part3_hitl,public"` and calls `checkpointer.setup()` to initialize the checkpoint tables within that schema.

#### 4. Start the Server
```powershell
python app.py
```
Access the application locally at `http://127.0.0.1:8000` or visit the live deployment at [https://tripmate-ai-mcp-supervisor-guardrails.onrender.com](https://tripmate-ai-mcp-supervisor-guardrails.onrender.com).

---

## 6. Testing & Deployment Notes

* **Live Deployment:** [https://tripmate-ai-mcp-supervisor-guardrails.onrender.com](https://tripmate-ai-mcp-supervisor-guardrails.onrender.com)
* **HITL Revision Flow:** Submit a multi-aspect trip prompt (e.g., 6 days in Tokyo with flights, hotels, weather, and budget), inspect the paused draft itinerary, enter revision feedback (such as adding specific neighborhoods or dietary preferences), and resume to verify `final_agent` applies the changes.
* **Selective Routing & Direct Approval:** Submit a narrower prompt (e.g., 4 days in Dubai with flights and hotels), confirm only needed agents run, and click **Approve** at the HITL prompt to finalize.
* **Guardrail Enforcement:** Test with an off-topic coding prompt or a harmful/unsafe request to confirm `guardrail_blocked` stops execution early.
* **Cloud Deployment:** Use dynamic path resolution (`Path(__file__).resolve().parent` and `sys.executable`) in `mcp_client.py` rather than hardcoded local drive paths so `stdio` MCP servers spawn reliably across local Windows environments and Linux containers.
```