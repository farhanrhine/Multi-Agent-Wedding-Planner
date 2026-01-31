# 💒 Multi-Agent Wedding Planner

A multi-agent system that plans destination weddings using specialized AI agents.

## ✨ Key Features & Why This Works Well

| Feature | Implementation | Why It Works |
|---------|----------------|--------------|
| **Separate LLM per Agent** | Each agent has own `init_chat_model()` instance | Prevents context window overflow; agents don't share token limits |
| **Independent Memory** | Coordinator: `AsyncSqliteSaver`, Sub-agents: `InMemorySaver` | Conversation history isolated; no cross-contamination between agents |
| **Dedicated System Prompts** | Each agent has task-specific instructions | Focused behavior; agents stay in their lane |
| **Tool Isolation** | Travel→MCP, Venue→Tavily, Playlist→SQLite | No unnecessary tool access; reduced hallucination risk |
| **Human-in-the-Loop (HITL)** | `HumanInTheLoopMiddleware` with approve/reject | User control before expensive API calls |
| **Shared State Schema** | `WeddingState(origin, destination, guest_count, genre)` | Clean data flow between coordinator and specialists |
| **Tool Wrappers as Bridge** | `search_flights()`, `search_venues()`, `suggest_playlist()` | Coordinator calls wrappers → wrappers invoke sub-agents |
| **Async Architecture** | `asyncio.run(main())` + `ainvoke()` | Non-blocking I/O; handles multiple API calls efficiently |
| **Persistent Checkpointing** | SQLite for coordinator state | Resume conversations across sessions |
| **LangSmith Tracing** | `@traceable` decorators + thread IDs | Full observability; debug agent decisions |
| **Temperature Tuning** | Coordinator: 0.1, Travel/Venue: 0, Playlist: 0.1 | Factual agents are deterministic; creative ones have flexibility |
| **Token Limits per Agent** | Coordinator: 1024, Sub-agents: 512 | Responses stay concise; prevents runaway generation |

## 🏗️ Architecture

```
COORDINATOR (orchestrator_llm + AsyncSqliteSaver + HITL)
    │
    ├── Travel Agent (travel_llm + InMemorySaver + MCP/Kiwi API)
    ├── Venue Agent  (venue_llm + InMemorySaver + Tavily Search)
    └── Playlist Agent (playlist_llm + InMemorySaver + SQLite DB)
```

## 🔧 Agent Configuration

| Agent | LLM | Memory | Tools | HITL |
|-------|-----|--------|-------|------|
| Coordinator | `qwen3-32b` (temp=0.1) | AsyncSqliteSaver | Wrappers to sub-agents | ✅ |
| Travel | `qwen3-32b` (temp=0) | InMemorySaver | MCP tools, calculate | ✅ |
| Venue | `qwen3-32b` (temp=0) | InMemorySaver | web_search, calculate | ✅ |
| Playlist | `qwen3-32b` (temp=0.1) | InMemorySaver | query_playlist_db | ❌ |

## 🚀 Quick Start

```bash
# Install
pip install langchain langgraph langchain-groq langsmith tavily-python aiosqlite langchain-mcp-adapters

# Set env vars in .env
LANGCHAIN_API_KEY=xxx
GROQ_API_KEY=xxx
TAVILY_API_KEY=xxx

# Run
python multi-agent-wedding-planner.py
```

## 📝 Usage

Provide: **origin city**, **destination**, **guest count**, **music genre**

```
👤 You: Plan a wedding in Paris, 100 guests, from NYC, jazz music
🤖 Coordinator: [Returns complete wedding plan with flights, venue, playlist]
```
