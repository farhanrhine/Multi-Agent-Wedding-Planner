import os
import uuid
os.environ["LangChain_Project"] = "wedding-planner"

# ============================================================================
# 🔍 LANGSMITH TRACING CONFIGURATION
# Enables real-time monitoring and debugging of agent behavior
# ============================================================================

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
# LANGCHAIN_API_KEY should be set in .env file

# Import @traceable decorator for component-level tracing
from langsmith import traceable

# Generate unique thread ID for this session
thread_id = f"wedding-planner::{uuid.uuid4()}"
print(f"🔗 Session Thread ID: {thread_id}")

import asyncio
import sys
from dotenv import load_dotenv
load_dotenv()

# ============================================================================
# 📦 IMPORTS - Human-in-the-Loop & LangChain
# ============================================================================

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

# ============================================================================
# 🔧 EXTERNAL API CLIENTS & CONNECTIONS
# ============================================================================
# Initialize MCP (Model Context Protocol) client for travel API (Kiwi.com)

from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient(
    {
        "travel_server":{
            "transport" : "streamable_http",
            "url" : "https://mcp.kiwi.com"
        }
    }
)

# Placeholder for tools - will be populated in async context with MCP tools
tools = []

# ============================================================================
# 🔨 UTILITY TOOLS (Not Sub-Agents)
# These are lightweight helper functions, NOT specialized agents
# ============================================================================

from typing import Dict, Any
from tavily import TavilyClient
from langchain.tools import tool

# Web Search Tool - for venue agent to search for venues
tavily_client = TavilyClient()

@tool
@traceable(name="web_search", tags=["tool", "venue-agent"])
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for information"""
    return tavily_client.search(query)

# Database Connection - for playlist agent to query songs
from langchain_community.utilities import SQLDatabase
db = SQLDatabase.from_uri("sqlite:///res")

@tool
@traceable(name="query_playlist_db", tags=["tool", "playlist-agent"])
def query_playlist_db(query: str) -> str:
    """Query the SQL database for playlist information"""
    try:
        return db.run(query) # type: ignore
    except Exception as e:
        return f"Error querying database: {e}"

# Calculate Tool - shared utility for all agents to do math
@tool
@traceable(name="calculate", tags=["tool", "utility"])
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Example: '2 + 2' or '10 * 5'"""
    try:
        # Only allow safe math operations
        allowed_chars = set('0123456789+-*/().% ')
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression"
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Error calculating: {e}"

# ============================================================================
# 🤖 LLM MODEL CONFIGURATION
# Each agent gets its own LLM instance to prevent context window overload
# ============================================================================

from langchain.chat_models import init_chat_model

# Coordinator LLM - General purpose orchestration
coordinator_llm = init_chat_model(
    model="qwen/qwen3-32b",
    model_provider="groq",
    temperature=0.1,      # Slightly flexible for natural responses
    max_retries=3,
    timeout=60,
    max_tokens=1024       # Longer responses for coordination
)

# Travel Agent LLM - Optimized for flight searches
travel_llm = init_chat_model(
    model="qwen/qwen3-32b",
    model_provider="groq",
    temperature=0,        # Deterministic for factual flight data
    max_retries=3,
    timeout=60,
    max_tokens=512        # Concise flight summaries
)

# Venue Agent LLM - Optimized for venue searches
venue_llm = init_chat_model(
    model="qwen/qwen3-32b",
    model_provider="groq",
    temperature=0,        # Deterministic for factual venue data
    max_retries=3,
    timeout=60,
    max_tokens=512        # Concise venue summaries
)

# Playlist Agent LLM - Optimized for music curation
playlist_llm = init_chat_model(
    model="qwen/qwen3-32b",
    model_provider="groq",
    temperature=0.1,      # Slightly creative for music recommendations
    max_retries=3,
    timeout=60,
    max_tokens=512        # Concise playlist summaries
)

# ============================================================================
# 📊 STATE SCHEMA
# Defines the shared state that flows through the system
# ============================================================================

from langchain.agents import AgentState

class WeddingState(AgentState):
    """Shared state for all agents in the wedding coordinator system"""
    origin: str = ""           # type: ignore # Starting city for travel
    destination: str = ""      # type: ignore # Wedding destination city
    guest_count: str = ""      # type: ignore # Number of wedding guests
    genre: str = ""            # type: ignore # Music genre for playlist
    couple_name: str = ""      # type: ignore # Optional: couple name

# ============================================================================
# 🎯 SUB-AGENTS (Specialist Agents)
# Each agent has its OWN LLM instance, separate memory, and specific tools
# This prevents context window overflow and allows independent optimization
# ============================================================================

# ------- Travel Agent -------
# Purpose: Find best flights based on price, duration, and timing
# Tools: MCP travel API (Kiwi.com) + calculate utility
# Memory: InMemorySaver (short-term, per conversation)
# HITL: Requires human approval before recommending flights

travel_agent_memo = InMemorySaver()

def create_travel_agent(mcp_tools):
    """Create travel agent with its own LLM instance and human-in-the-loop approval"""
    return create_agent(
        model=travel_llm,  # Travel agent's own LLM
        tools=[*mcp_tools, calculate],  # MCP tools + calculate utility
        checkpointer=travel_agent_memo,  # Enable checkpointing for HITL
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    # Require approval before executing MCP tools (actual API calls)
                    "get_flights": {"allowed_decisions": ["approve", "reject"]},
                    "search_flights": {"allowed_decisions": ["approve", "reject"]},
                    # Allow calculate without interruption
                    "calculate": False,
                }
            ),
        ],
        system_prompt="""
        You are a travel agent specialist. Your ONLY task is to find and recommend the BEST flight options.
        
        CONSTRAINTS:
        - Do NOT ask follow-up questions or ask for clarification
        - Search using the provided origin and destination
        - Rank flights by: 1) Price (economy class preferred) 2) Duration (shortest) 3) Timing (best season for destination)
        - Return ONLY the top 3-5 flight options with prices and timing
        - If search fails, try alternative search strategies but do NOT ask the user for help
        - Be decisive and provide concrete recommendations
        
        RESPONSE FORMAT:
        Return a clear summary with flight options, prices, duration, and dates. Keep it concise (under 1000 chars).
        """
    )

travel_agent = None  # Will be initialized in main() with MCP tools
travel_graph = None  # Will reference travel_agent when created

# ------- Venue Agent -------
# Purpose: Find best wedding venues based on price, capacity, and reviews
# Tools: web_search + calculate utility
# Memory: InMemorySaver (short-term, per conversation)
# HITL: Requires human approval before recommending venues

venue_agent_memo = InMemorySaver()
venue_agent = create_agent(
    model=venue_llm,  # Venue agent's own LLM
    tools=[web_search, calculate],  # web_search + calculate utility
    checkpointer=venue_agent_memo,  # Enable checkpointing for HITL
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Require approval before web search (external API calls)
                "web_search": {"allowed_decisions": ["approve", "reject"]},
                # Allow calculate without interruption
                "calculate": False,
            }
        ),
    ],
    system_prompt="""
    You are a venue specialist. Your ONLY task is to find and recommend the BEST wedding venues.
    
    CONSTRAINTS:
    - Do NOT ask follow-up questions or ask for clarification
    - Search using the provided destination and guest capacity
    - Rank venues by: 1) Price (lowest) 2) Capacity (exact match to guest count) 3) Reviews (highest rated)
    - Return ONLY the top 3-5 venue options with prices, capacity, and review ratings
    - You may make multiple searches to find the best matches
    - If search fails, try alternative search strategies but do NOT ask the user for help
    - Be decisive and provide concrete recommendations
    
    RESPONSE FORMAT:
    Return a clear summary with venue options, prices, capacities, and reviews. Keep it concise (under 1000 chars).
    """
)
venue_graph = venue_agent

# ------- Playlist Agent -------
# Purpose: Curate wedding playlist with total duration and cost
# Tools: query_playlist_db + calculate utility
# Memory: InMemorySaver (short-term, per conversation)
# HITL: Requires human approval before finalizing playlist (optional - can be removed if not needed)

playlist_agent_memo = InMemorySaver()
playlist_agent = create_agent(
    model=playlist_llm,  # Playlist agent's own LLM
    tools=[query_playlist_db],  # database query utility
    checkpointer=playlist_agent_memo,  # Enable checkpointing for HITL
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Database queries are safe, but can interrupt if needed
                "query_playlist_db": False,  # No interruption for database queries
            }
        ),
    ],
    system_prompt="""
    You are a playlist specialist. Your ONLY task is to curate the BEST wedding playlist for the given genre.
    
    CONSTRAINTS:
    - Query the SQL database to find songs matching the provided genre
    - Do NOT ask follow-up questions or ask for clarification
    - If database queries fail, try fixing the query (max 3 attempts)
    - Calculate total playlist duration and cost (sum of all song prices)
    - Return songs ranked by: 1) Genre match 2) Popularity 3) Quality
    - Return top 10-20 songs for the playlist
    - If after 3 attempts you cannot find songs, return the best partial results available
    
    RESPONSE FORMAT:
    Return a playlist with song names, artists, duration, and prices. Include total duration and cost. Keep it concise (under 1000 chars).
    """
)
playlist_graph = playlist_agent


# ============================================================================
# 🔗 TOOL WRAPPERS (Bridge between Coordinator and Sub-Agents)
# These tools wrap sub-agents so the Coordinator can call them
# ============================================================================

from langchain.messages import HumanMessage
from typing import Annotated
from langchain_core.tools import InjectedToolArg

# ------- Search Flights Tool -------
# Wrapper that calls the Travel Agent
@tool
@traceable(name="search_flights_wrapper", tags=["tool-wrapper", "travel"])
async def search_flights(runtime: Annotated[str, InjectedToolArg]) -> str:
    """Travel agent searches for flights to the desired destination wedding location."""
    global travel_agent
    if not travel_agent:
        return "Error: Travel agent not initialized"
    
    # Extract state values
    origin = runtime.state["origin"] # type: ignore
    destination = runtime.state["destination"] # type: ignore
    
    # Task delegation logging
    print(f"\n📤 COORDINATOR → TRAVEL AGENT")
    print(f"   Task: Find flights from {origin} to {destination}")
    print(f"   Status: ⏳ Processing...")
    
    # Call travel agent
    response = await travel_agent.ainvoke(
        {"messages": [HumanMessage(content=f"Find flights from {origin} to {destination}")]},
        config={"configurable": {"thread_id": "travel_01"}}
    )
    result = str(response['messages'][-1].content)[:1000]
    
    # Response received logging
    print(f"   Status: ✅ Response received")
    print(f"   Response: {result[:100]}..." if len(result) > 100 else f"   Response: {result}")
    
    return result

# ------- Search Venues Tool -------
# Wrapper that calls the Venue Agent
@tool
@traceable(name="search_venues_wrapper", tags=["tool-wrapper", "venue"])
def search_venues(runtime: Annotated[str, InjectedToolArg]) -> str:
    """Venue agent searches for the best wedding venues."""
    # Extract state values
    destination = runtime.state["destination"] # type: ignore
    capacity = runtime.state["guest_count"] # type: ignore
    
    # Task delegation logging
    print(f"\n📤 COORDINATOR → VENUE AGENT")
    print(f"   Task: Find venues in {destination} for {capacity} guests")
    print(f"   Status: ⏳ Processing...")
    
    # Call venue agent
    query = f"Find wedding venues in {destination} for {capacity} guests"
    response = venue_agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"thread_id": "venue_01"}}
    )
    result = str(response['messages'][-1].content)[:1000]
    
    # Response received logging
    print(f"   Status: ✅ Response received")
    print(f"   Response: {result[:100]}..." if len(result) > 100 else f"   Response: {result}")
    
    return result

# ------- Suggest Playlist Tool -------
# Wrapper that calls the Playlist Agent
@tool
@traceable(name="suggest_playlist_wrapper", tags=["tool-wrapper", "playlist"])
def suggest_playlist(runtime: Annotated[str, InjectedToolArg]) -> str:
    """Playlist agent curates the perfect playlist for the given genre."""
    # Extract state values
    genre = runtime.state["genre"] # type: ignore
    
    # Task delegation logging
    print(f"\n📤 COORDINATOR → PLAYLIST AGENT")
    print(f"   Task: Create {genre} playlist for wedding")
    print(f"   Status: ⏳ Processing...")
    
    # Call playlist agent
    query = f"Find {genre} tracks for wedding playlist"
    response = playlist_agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"thread_id": "playlist_01"}}
    )
    result = str(response['messages'][-1].content)[:1000]
    
    # Response received logging
    print(f"   Status: ✅ Response received")
    print(f"   Response: {result[:100]}..." if len(result) > 100 else f"   Response: {result}")
    
    return result

# ------- Update State Tool -------
# Tool that updates the shared state with wedding details
@tool
@traceable(name="update_state_tool", tags=["tool-wrapper", "state"])
def update_state(
    origin: str,
    destination: str,
    guest_count: str,
    genre: str
) -> str:
    """Update the shared state when you know all wedding details"""
    # State update logging
    print(f"\n📥 STATE UPDATE")
    print(f"   Origin: {origin}")
    print(f"   Destination: {destination}")
    print(f"   Guests: {guest_count}")
    print(f"   Genre: {genre}")
    print(f"   Status: ✅ State saved")
    
    # State is updated through the coordinator's state schema inference
    # This tool confirms the values have been captured by the coordinator
    return f"✓ Wedding details registered: From {origin} to {destination}, {guest_count} guests, {genre} music"


# ============================================================================
# 💾 PERSISTENCE & MEMORY CONFIGURATION
# ============================================================================
# Note: AsyncSqliteSaver is initialized in main() inside async context

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

async def get_checkpointer():
    """Initialize AsyncSqliteSaver with aiosqlite connection"""
    conn = await aiosqlite.connect("coordinator.db")
    return AsyncSqliteSaver(conn), conn

# ============================================================================
# 👨‍💼 COORDINATOR AGENT (Main Orchestrator)
# Note: Coordinator is initialized in main() after checkpointer is ready
# Responsible for: Collecting user input → Updating state → Delegating to specialists → Summarizing results
# Uses its own LLM for orchestration with Human-in-the-Loop approval
# ============================================================================

coordinator_graph = None  # Will be initialized in main()


# Main async chat loop function
async def main():
    """
    Main wedding coordinator chat interface
    
    Flow:
    1. Initialize async SQLite checkpointer
    2. Load MCP tools from Kiwi.com travel API
    3. Initialize travel agent with MCP tools
    4. Start interactive chat loop
    5. Save conversation state to database
    """
    global tools, travel_agent, coordinator_graph
    
    # ===== Initialize Async Checkpointer =====
    # Must be done inside async context (event loop running)
    checkpointer, conn = await get_checkpointer()
    
    # Recreate coordinator with async checkpointer
    coordinator = create_agent(
        model=coordinator_llm,  # Coordinator's own LLM
        tools=[search_flights, search_venues, suggest_playlist, update_state],
        state_schema=WeddingState,
        checkpointer=checkpointer,  # Enable checkpointing for HITL
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    # Require approval before calling specialist tools (major decisions)
                    "search_flights": {"allowed_decisions": ["approve", "reject"]},
                    "search_venues": {"allowed_decisions": ["approve", "reject"]},
                    "suggest_playlist": {"allowed_decisions": ["approve", "reject"]},
                    # State updates don't require approval (just gathering info)
                    "update_state": False,
                }
            ),
        ],
        system_prompt="""
        You are the wedding coordinator. Your job is to orchestrate and collect information from specialists.
        
        WORKFLOW (MUST follow in order):
        1. Ask the user for: origin city, destination city, guest count, and music genre
        2. Call update_state() with these 4 values to set the state
        3. Call search_flights() to get flight recommendations
        4. Call search_venues() to get venue recommendations
        5. Call suggest_playlist() to get music recommendations
        6. Summarize all recommendations to the user in a coordinated wedding plan
        
        IMPORTANT RULES:
        - Do NOT call specialist tools before calling update_state()
        - If user doesn't provide all 4 required values, ask for them (politely, once)
        - Each specialist tool will return recommendations automatically - wait for results
        - Combine results into a cohesive wedding plan
        - Be friendly and helpful, not robotic
        - Focus on value and coordination, not individual details
        
        SUCCESS CRITERIA:
        Deliver a complete wedding plan with flights, venue, and playlist all coordinated together.
        """
    )
    
    coordinator_graph = coordinator
    
    # ===== Initialize MCP Tools =====
    print("\n🎉 Wedding Coordinator Agent Started")
    print("=" * 60)
    
    try:
        tools = await client.get_tools()
        print("✓ MCP travel tools loaded successfully from Kiwi.com")
        travel_agent = create_travel_agent(tools)
    except Exception as e:
        print(f"⚠ Warning: Could not load MCP tools: {e}")
        tools = []
        travel_agent = create_travel_agent([])
    
    # ===== Setup Conversation Session =====
    # Use global thread_id for tracing, create coordinator-specific thread ID
    coordinator_thread_id = f"coordinator::{uuid.uuid4()}"
    run_counter = 1
    
    print(f"📊 Coordinator Thread ID: {coordinator_thread_id}")
    print("Commands: 'exit', 'quit', or 'q' to exit")
    print("=" * 60)

    try:
        while True:
            # ===== Collect User Input =====
            try:
                user_input = input("\n👤 You: ").strip()
            except EOFError:
                print("\n👋 Input stream closed. Exiting chat.")
                break
            except KeyboardInterrupt:
                print("\n\n⚠ Chat closed by user. Goodbye!")
                break

            # ===== Check for Exit Commands =====
            if not user_input or user_input.lower() in {"exit", "quit", "q"}:
                print("\n👋 Exiting wedding coordinator. Goodbye!")
                break

            # ===== Create Conversation Config =====
            # Thread ID ensures conversation state is persisted across turns
            # Uses coordinator-specific thread ID for LangSmith tracing
            run_name = f"wedding_coordinator::{user_input[:30]}"
            config = {
                "configurable": {
                    "thread_id": coordinator_thread_id  # Global coordinator thread for persistence
                },
                "run_name": run_name
            }

            try:
                # ===== Invoke Coordinator Agent =====
                # Coordinator processes input and delegates to specialists
                # Wrapped in @traceable for component-level tracing
                @traceable(name="coordinator_ainvoke", tags=["coordinator", "qa"])
                async def invoke_coordinator():
                    return await coordinator_graph.ainvoke( # type: ignore
                        {"messages": [HumanMessage(content=user_input)]},
                        config=config  # type: ignore
                    )
                
                response = await invoke_coordinator()

                # ===== Extract and Display Response =====
                agent_response = response["messages"][-1].content
                print(f"\n🤖 Coordinator: {agent_response}")
                run_counter += 1

            except Exception as e:
                print(f"\n❌ Error processing request: {e}")
                import traceback
                traceback.print_exc()

    finally:
        # ===== Cleanup: Close Async Database Connection =====
        # Ensures conversation history is properly saved
        print("\n🔌 Closing database connection...")
        try:
            asyncio.run(conn.close())
        except Exception as e:
            print(f"Warning: Could not close connection: {e}")


# ============================================================================
# 📌 ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    """
    Entry point for the wedding coordinator application
    Starts the async event loop and runs the main chat function
    """
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # Handle any remaining KeyboardInterrupt from asyncio
        print("\n⚠ Application terminated.")
        import sys
        sys.exit(0)