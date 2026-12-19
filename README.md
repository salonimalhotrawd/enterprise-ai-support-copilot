# Enterprise AI Support Copilot

**Saloni Malhotra · IIT Patna · Generative AI & Agentic AI Development Program**  
Project 3 — AI Operations Assistant Using Agentic AI

## Live Application

**[Open the live demo](https://15.207.85.221/)** · [AWS deployment](#122-aws-deployment)

The application requires authentication. Login credentials are provided separately to the evaluation team.

Visitors share a demo employee profile and may see saved tickets. Use fictional data only.

[Architecture](#4-system-architecture) · [Installation](#8-installation-and-setup) · [Launch](#12-initialize-and-run-the-application) · [Examples](#13-application-workflows) · [Testing](#16-testing)

## 1. Project Overview

Enterprise AI Support Copilot is an intelligent IT support assistant for
a fictional organization. It helps employees find IT guidance from an
internal knowledge base and manage support tickets through a
conversational interface.

The application uses retrieval-augmented generation (RAG) to answer questions from local documents. LangGraph manages the conversation state and
routes requests to the appropriate capability.

This project was developed as part of the **IIT Patna — Generative AI &
Agentic AI Development Program** capstone.

## 2. Problem Statement

Employees often switch between troubleshooting guides and a ticket portal, repeating the same issue along the way. This Streamlit assistant lets an employee search local IT guides, raise a support ticket and check its progress in one conversation.

## 3. Key Features

### 3.1 Knowledge Search

- Loads supported internal IT knowledge-base documents.
- Splits documents into smaller chunks.
- Generates embeddings using Sentence Transformers.
- Stores and retrieves chunks from ChromaDB.
- Uses the configured retriever (currently configured for hybrid
    retrieval) to find relevant context.
- Generates answers grounded in retrieved knowledge-base content.
- Displays source document names with answers.

If the answer is not available in the retrieved knowledge base, the
application can return its configured fallback response.

### 3.2 Support Ticket Lookup

- Looks up a ticket using its ticket number.
- Retrieves the current ticket details and status.
- Supports viewing tickets associated with the current demo employee.
- Filters employee tickets by status, priority, topic or subject.

### 3.3 Support Ticket Creation

The assistant collects **category**, **priority**, **subject** and **description**. It asks for missing information, then shows a draft. **Edit** revises the draft, **No** cancels it and **Yes** starts the duplicate check.

When a potential match exists, **Existing** retrieves it, **New** creates a separate ticket and **Cancel** ends the request. After a successful insert, the assistant returns the generated ticket number.

### 3.4 Conversational State

Streamlit stores the chat and pending ticket details in session state. On each turn, it passes up to six previous messages to LangGraph alongside the current question, the ticket draft, any potential duplicate and the pending action. After a single ticket lookup, an employee can ask “What is its priority?” If several tickets are in scope, the assistant can ask which one the employee means.

## 4. System Architecture

### 4.1 Request routing

LangGraph routes each message using the current question, recent conversation and any pending ticket action. A greeting can finish without a tool call. A support question can require retrieval, while a ticket request can span several turns.

```mermaid
flowchart TD
    A["Streamlit chat and employee profile"] --> B["LangGraph state and intent routing"]
    B --> K["Knowledge search"]
    B --> L["Ticket lookup"]
    B --> C["Ticket creation"]
    B --> S["Greeting or clarification"]
    K --> R["Retrieve passages from ChromaDB"]
    R --> G["Grounded answer with sources or fallback"]
    L --> T["Read SQLite and check employee ownership"]
    C --> D["Validate fields and request confirmation"]
    D -->|Confirmed| E["Check potential duplicates"]
    E -->|No match or explicit New| W["Save in SQLite and return ticket ID"]
    D -->|Missing input or edit| U["Reply and retain pending state"]
    E -->|Match| U
    G --> F["Streamlit response"]
    T --> F
    W --> F
    S --> F
    U --> F
```

The workflow combines rules for explicit requests and pending actions with structured model output for intent classification. Three capabilities use four tool functions. Ticket lookup has separate functions for a single ticket and an employee’s ticket list. The creation node checks for a matching active ticket after confirmation. If that check fails, it keeps the draft for a retry and skips the database write.

### 4.2 Knowledge-base ingestion and retrieval

The ingestion script loads documents, splits them into overlapping chunks and stores embeddings with source metadata in ChromaDB. At query time, hybrid retrieval combines two rankings. Each search returns up to ten candidates. The retriever keeps semantic distances at or below 0.90 and BM25 scores at or above 1.0. Reciprocal rank fusion combines the filtered rankings and returns up to three passages.

```mermaid
flowchart LR
    A["Employee question"] --> B["Semantic search in ChromaDB"]
    A --> C["BM25 keyword search"]
    B --> D["Reciprocal rank fusion"]
    C --> D
    D --> E["Top passages and sources"]
```

### 4.3 Key design decisions

| Decision | Why it matters |
|---|---|
| Hybrid retrieval | BM25 rewards exact terms such as MFA. Embeddings capture similar meanings across different wording. Reciprocal rank fusion combines the two result lists by rank. |
| Conditional routing | A greeting can finish immediately. A question like “Show my VPN tickets” requires employee records, while “My VPN keeps disconnecting” calls for guidance. |
| Separate storage | ChromaDB holds searchable guidance. SQLite supplies exact ticket IDs, statuses and owner information. Clearing the conversation leaves committed tickets available. |
| Explicit confirmation | The user reviews extracted details before a write and can reuse an existing ticket if the duplicate check finds a match. |
| Employee scope | The application supplies the employee ID. Single-ticket lookup verifies ownership before showing the record. |

## 5. Technology Stack

| Component | Purpose |
|---|---|
| Python, Streamlit | Dashboard, chat and session state |
| LangGraph, LangChain | Conditional routing, tools and model integration |
| Pydantic | Structured extraction and field validation |
| Sentence Transformers, ChromaDB | Local embeddings and document retrieval |
| SQLite | Ticket persistence |
| OpenAI or Google Gemini | Configurable language model provider |
| pytest | Automated repository tests |
| JSON and python-dotenv | Configuration and local environment variables |

The active provider and model come from `config/config.json`. See [Configuration reference](#15-configuration-reference) for the documented settings.

## 6. Project Structure

```text
enterprise-ai-support-copilot/
├── app.py
├── config/
│   ├── config.json
│   └── settings.py
├── data/
│   ├── knowledge_base/
│   │   ├── email_outlook_issues.txt
│   │   ├── it_support_ticket_process.txt
│   │   ├── laptop_performance.txt
│   │   ├── mfa_reset_setup.txt
│   │   ├── password_reset.txt
│   │   ├── printer_setup.txt
│   │   ├── remote_work_security.txt
│   │   ├── software_installation.txt
│   │   ├── vpn_troubleshooting.txt
│   │   └── wifi_connectivity.txt
│   └── support_tickets.db  # generated locally, ignored by Git
├── logs/                   # runtime logs, ignored by Git
├── notebooks/
│   └── rag_experimentation.ipynb
├── scripts/
│   ├── __init__.py
│   └── ingest_knowledge_base.py
├── src/
│   ├── database/
│   │   ├── connection.py
│   │   ├── models.py
│   │   └── ticket_repository.py
│   ├── graph/
│   │   ├── edges.py
│   │   ├── nodes.py
│   │   ├── state.py
│   │   └── workflow.py
│   ├── prompts/
│   │   └── system_prompt.py
│   ├── rag/
│   │   ├── embeddings.py
│   │   ├── generator.py
│   │   ├── ingestion.py
│   │   ├── retriever.py
│   │   ├── splitter.py
│   │   └── vector_store.py
│   └── tools/
│       ├── knowledge_search.py
│       ├── ticket_creation.py
│       └── ticket_lookup.py
├── tests/
│   └── database/
│       ├── __init__.py
│       └── test_ticket_repository.py
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── template.py
```

| Path | Contents |
|---|---|
| `app.py` | Application startup and chat UI |
| `config/` | Configuration and environment settings |
| `src/graph/` | State, nodes, edges and workflow |
| `src/tools/` | Knowledge search, ticket lookup and creation |
| `src/rag/` | Loading, splitting, indexing, retrieval and answer generation |
| `src/database/` | Connection, models and ticket repository |
| `src/prompts/` | System prompt |
| `data/knowledge_base/` | Sample IT guides |
| `scripts/` | Knowledge-base ingestion |
| `tests/database/` | Repository tests |
| `notebooks/` | Retrieval experiments |

## 7. Prerequisites

- Python **3.11**
- pip
- An API key for OpenAI or Google Gemini
- Access to the project source code and its configuration files

## 8. Installation and Setup

### 8.1 Open the project

Extract the supplied project or open your existing checkout. Run every command from the directory containing `app.py` and `requirements.txt`. The embedding model may require an internet connection on first use.

### 8.2 Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 8.3 Install dependencies

For a CPU-only Linux setup like the hosted demo, first install the CPU build of PyTorch with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 9. Environment Configuration

Use `.env.example` as a template for a local `.env` file. In PowerShell, this command preserves any existing file.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On macOS or Linux, run `cp -n .env.example .env` from the project root. Replace the placeholder for the selected provider in your private `.env` file. The default provider is OpenAI.

Check `llm.provider` and the corresponding model in `config/config.json`. Set the matching variable in the local `.env` file.

| Provider | Environment variable |
|---|---|
| `openai` | `OPENAI_API_KEY` |
| `google` | `GOOGLE_API_KEY` |

Keep real credentials private. Use placeholders in `.env.example`. Use fictional support data because the configured language model may receive questions, recent messages or retrieved content.

Use a model available to your provider account. Preserve the other settings when changing the provider.

## 10. Add Knowledge-Base Documents

Place the organization's IT support documents in this directory.

```text
data/knowledge_base/
```

### Supported file formats

- TXT
- Markdown (MD)
- PDF
- DOCX
- XLSX
- XLS
- CSV
- PPTX
- HTML and HTM

The ingestion module also supports public HTTP(S) HTML sources where
permitted by its URL and content validation.

Use documents that are relevant to the fictional organization's IT
support scenarios. Do not place secrets, credentials, or confidential
personal information in the knowledge base.

## 11. Ingest Documents into ChromaDB

Run the ingestion script from the project root.

```bash
python -m scripts.ingest_knowledge_base
```

### Ingestion steps

1.  Validates the knowledge-base directory.
2.  Loads supported documents.
3.  Splits documents into chunks using the configured chunk size and
    overlap.
4.  Loads the configured embedding model.
5.  Initializes the configured ChromaDB collection.
6.  Groups chunks by source document.
7.  Replaces existing chunks for each ingested source.
8.  Reports the resulting ChromaDB collection count.

Check that the script reports a nonzero collection count. Repeat ingestion after you add or update documents. The script replaces chunks for each processed source. Removing a source file from disk does not automatically remove its old chunks.

## 12. Initialize and Run the Application

### 12.1 Start Streamlit

The Streamlit application initializes the ticket database and connects
to the configured knowledge-base vector store.

After dependencies, environment variables, and knowledge-base ingestion
are configured, start the application from the project root.

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser (typically
`http://localhost:8501`).

The application expects the configured ChromaDB collection to contain
knowledge-base records. Ingest documents before starting the application
if the collection has not yet been populated.

### 12.2 AWS deployment

The demo runs on an Ubuntu EC2 instance in Mumbai (`ap-south-1`). Nginx accepts HTTPS requests on port 443, checks HTTP Basic credentials and forwards chat traffic, including WebSocket connections, to Streamlit on `127.0.0.1:8501`. Streamlit listens only on the instance’s loopback interface.

| Component | Deployed configuration |
|---|---|
| Application | The systemd unit `copilot.service` runs `app.py` with Python 3.11 and CPU-only PyTorch. It starts on boot and restarts on failure. |
| Language model | OpenAI handles language-model requests. The service reads its API key from a private environment file on EC2. |
| Knowledge base | Sentence Transformers generated 384-dimensional embeddings. Initial ingestion indexed 39 chunks from 10 guides in the ChromaDB collection `enterprise_ai_support`. |
| Tickets | The application initializes SQLite on the instance. Saved tickets persist across chat sessions. |
| HTTPS | Certbot manages a short-lived Let's Encrypt certificate for the public IP. A renewal hook checks the Nginx configuration and reloads it after renewal. |

The demo link and certificate depend on the current public IP. If EC2 assigns a different IP after a stop and start, update the link and Nginx configuration and obtain a certificate for the new address.

## 13. Application Workflows

### Example from the deployed demo

The employee asked “I am unable to connect to VPN. How can I resolve this issue?” The assistant cited `vpn_troubleshooting.txt` and suggested checking connectivity, credentials, the VPN client and MFA. When the employee reported that the steps had failed, the assistant recommended escalation.

After reviewing the VPN ticket draft, the employee replied **Yes**. The application returned “Your IT support ticket has been created successfully!”

| Ticket number | Subject | Category | Priority | Status |
|---|---|---|---|---|
| `TKT-7FE67B33` | VPN connection issue | VPN | Critical | Open |

This ID belongs to the deployed example. For local lookup, use the ID generated by your own instance in the walkthrough below.


### Knowledge Search

1.  The employee asks an IT-related question.
2.  The LangGraph workflow classifies and routes the request.
3.  The knowledge-search capability retrieves relevant chunks from
    ChromaDB.
4.  The configured LLM generates a response using the retrieved context.
5.  The application displays the answer and available source document
    names.

### Ticket Lookup

The workflow resolves a ticket number from the message or an unambiguous follow-up. It reads the record from SQLite and checks ownership. For a list request, it applies the requested filters to the current employee’s records.

### Ticket creation and verification

A fresh SQLite database starts with no tickets. Use the following example to create a sample record through the chat.

1. Send “Create a ticket. Category Hardware, priority Medium, subject Demo monitor M42, description Monitor M42 flickers when connected through HDMI.”
2. Review the four fields. For this walkthrough, keep the priority at **Medium** and choose **Yes**. You can also choose **Edit** to revise the draft or **No** to cancel.
3. Copy the ticket number returned after creation. If the assistant finds a potential duplicate, review it before deciding whether to create a separate ticket.
4. Select **Clear Conversation** and try the lookup below. The saved ticket should still be available.

### Sample inputs and expected outputs

Replace `<ticket-number>` with the actual ID from step 3, including the `TKT-` prefix. Send the first two messages in the same chat. Generated wording may vary.

| Employee message | Expected result |
|---|---|
| Check `<ticket-number>` | The new ticket shows the subject **Demo monitor M42**, priority **Medium** and status **Open**. |
| What is its priority? | The assistant identifies **Medium** for the same ticket. |
| Show my open medium priority tickets | The results include the new monitor ticket. Other matching tickets may also appear. |
| Show my open critical VPN tickets | Only matching records appear. With just the monitor ticket, the expected count is zero. |
| My VPN connection fails. What should I check? | Check internet access, credentials, the VPN client and MFA. Verify the cited VPN troubleshooting guide. |
| What is the internal activation code for QA-ZZ-98765? | The information is not found in the available knowledge base, assuming no matching guide. |

## 14. Demo Employee Profile

| Field | Demo value |
|---|---|
| Employee ID | EMP-1001 |
| Employee name | Saloni Malhotra |
| Email | The address configured in `get_demo_employee()` in `app.py` |

The dashboard uses a fixed, read-only profile. The profile is shared by everyone who signs in to the demo. A production deployment would obtain the employee identity from an authenticated session.

## 15. Configuration Reference

The table shows the documented configuration. Check `config/config.json` for the active values in your checkout.

| Setting | Reference value |
|---|---|
| LLM provider and model | OpenAI · `gpt-4o-mini` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Chunk size / overlap | 500 / 100 |
| Retriever | Hybrid |
| Top-k / candidate-k | 3 / 10 |
| Vector store and collection | ChromaDB · `enterprise_ai_support` |
| Persistence directory | `./chroma_db` |
| SQLite database | `./data/support_tickets.db` |

## 16. Testing

Run the automated repository tests from the project root.

```bash
python -m pytest -v
```

The repository tests use a temporary SQLite database and cover creation, email validation, lookup, employee history and duplicate detection. Run the suite to check your current revision.

For an end-to-end check, try the examples in section 13. Verify the cited document, confirm that a cancelled draft creates no row and check that a saved ticket survives **Clear Conversation**. If a second test employee has a ticket, verify that looking up its ID from the first profile reveals no ticket details.

## 17. Current Scope and Limitations

- Nginx controls access to the hosted demo. All signed-in visitors share one employee profile, so the app cannot isolate individual visitors’ tickets.
- The chat can create and retrieve tickets. Ticket closure and status changes are outside the chat workflow.
- Answers depend on the indexed documents. A missing guide or incomplete retrieval can trigger the knowledge-base fallback.
- Removing a source file requires separate cleanup of its indexed passages.
- Local SQLite storage suits a single-machine demo. Provider availability, model access and credentials affect language-model calls.

## 18. Future Enhancements

- Integrate organization-managed authentication and employee identity.
- Add role-based access control for employees and IT support staff.
- Add ticket assignment, comments, and status-update workflows.
- Add automatic cleanup of deleted knowledge-base sources during
    ingestion.
- Automate EC2 provisioning and add support for a managed relational database.
- Expand automated tests and observability.

## 19. Capstone Information

**Author** · Saloni Malhotra

**Program** IIT Patna — Generative AI & Agentic AI Development Program

**Selected Project** Project 3 — AI Operations Assistant Using Agentic
AI

**Application** Enterprise AI Support Copilot

**Focus Areas** Generative AI, Agentic AI, RAG, LangGraph, LLM tool
selection, vector databases, and workflow automation.
