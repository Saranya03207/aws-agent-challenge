# ============================================================
# Challenge 5 — Innovate MCP Chatbot
# File: starter.py
#
# Stack:
#   Strands SDK  — agent + Ollama LLM
#   mcp          — MCP protocol client (raw session for tool calls)
#   mcp_server.py— local tool server (auto-launched as subprocess)
#
# Architecture:
#   starter.py  ──stdio──►  mcp_server.py
#   (agent)                 (4 tools: calculator, weather,
#                            system_info, word_counter)
#
# Key design decision:
#   We use the RAW mcp ClientSession to call tools directly.
#   Strands' MCPClient wrapper has an unstable call_tool_sync API
#   across versions. The raw session is stable and simple.
#
# ─── One-time setup ────────────────────────────────────────
#   pip install strands-agents mcp
#   ollama pull llama3.2:3b
# ─── Each time you run ─────────────────────────────────────
#   Terminal 1:  ollama serve
#   Terminal 2:  python starter.py
# ============================================================

import os
import sys
import re
import asyncio
import threading

# Strands
from strands import Agent
from strands.models.ollama import OllamaModel

# Raw MCP client — used to call tools directly over the stdio session
from mcp import StdioServerParameters, ClientSession
from mcp.client.stdio import stdio_client


# ════════════════════════════════════════════════════════════
# PATHS & MODEL
# ════════════════════════════════════════════════════════════

SERVER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "mcp_server.py"
)

model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)


# ════════════════════════════════════════════════════════════
# INTENT DETECTION
# Keyword rules so we don't rely on llama3.2:3b's tool-calling
# ════════════════════════════════════════════════════════════

MATH_RE          = re.compile(r'\d+\s*[\+\-\*\/\^]\s*\d+', re.I)
WEATHER_KW       = {"weather","temperature","forecast","raining","sunny",
                    "cloudy","hot","cold","climate","humid","rain"}
SYSINFO_KW       = {"system","os","operating","python","processor",
                    "machine","computer","time","date","version","info"}
WORDCOUNT_KW     = {"count","words","characters","analyse","analyze","sentences"}


def detect_intent(text: str):
    lower = text.lower()
    words = set(lower.split())

    if SYSINFO_KW & words:
        return ("sysinfo", None)

    if WORDCOUNT_KW & words:
        m = re.search(r'(?:in|count|analyse|analyze)[:\s]+(.+)', text, re.I)
        return ("wordcount", m.group(1).strip() if m else text)

    if WEATHER_KW & words:
        m = re.search(r'\bin\s+([A-Za-z ]+?)(?:\?|$)', text, re.I)
        city = m.group(1).strip() if m else text.split()[-1]
        return ("weather", city)

    if MATH_RE.search(text):
        m = re.search(r'[\d\s\+\-\*\/\(\)\.]+', text)
        if m:
            return ("math", m.group(0).strip().replace("^","**"))

    return ("chat", None)


# ════════════════════════════════════════════════════════════
# RAW MCP SESSION — tool caller
#
# We run an asyncio event loop in a background thread and keep
# the raw ClientSession alive for the whole chat session.
# This lets us call tools with a simple sync wrapper.
# ════════════════════════════════════════════════════════════

class MCPSession:
    """
    Manages a raw MCP ClientSession in a background asyncio thread.
    Exposes a synchronous call(tool_name, **kwargs) method.

    Why raw session instead of Strands MCPClient?
    Strands' call_tool_sync API changed between versions and is
    unreliable. The raw mcp.ClientSession.call_tool() is stable.
    """

    def __init__(self, server_path: str):
        self._server_path = server_path
        self._loop        = asyncio.new_event_loop()
        self._session     = None
        self._tools       = []
        self._ready       = threading.Event()
        self._error       = None

        # Start the background thread that owns the event loop
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()
        self._ready.wait(timeout=30)
        if self._error:
            raise RuntimeError(f"MCP session failed: {self._error}")

    def _run_loop(self):
        """Background thread: runs the async event loop forever."""
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._connect())
            self._loop.run_forever()
        except Exception as e:
            self._error = e
            self._ready.set()

    async def _connect(self):
        """Opens the stdio transport and initialises the MCP session."""
        params = StdioServerParameters(
            command=sys.executable,
            args=[self._server_path],
        )
        # stdio_client is an async context manager that launches the
        # subprocess and gives us (read_stream, write_stream)
        self._cm = stdio_client(params)
        read, write = await self._cm.__aenter__()

        # ClientSession is the raw MCP protocol handler
        self._session = ClientSession(read, write)
        await self._session.__aenter__()
        await self._session.initialize()

        # Discover available tools
        resp = await self._session.list_tools()
        self._tools = resp.tools   # list of mcp.types.Tool objects
        self._ready.set()

    def list_tools(self):
        """Returns list of mcp.types.Tool (has .name, .description)."""
        return self._tools

    def call(self, tool_name: str, **kwargs) -> str:
        """
        Synchronously calls an MCP tool and returns the text result.
        Runs the async call_tool() on the background event loop.
        """
        future = asyncio.run_coroutine_threadsafe(
            self._call_async(tool_name, kwargs),
            self._loop
        )
        return future.result(timeout=30)

    async def _call_async(self, tool_name: str, arguments: dict) -> str:
        """Async implementation of the tool call."""
        result = await self._session.call_tool(tool_name, arguments)
        if result.content:
            return "\n".join(
                block.text for block in result.content
                if hasattr(block, "text")
            )
        return "Tool returned no content."

    def close(self):
        """Shuts down the background event loop."""
        self._loop.call_soon_threadsafe(self._loop.stop)


# ════════════════════════════════════════════════════════════
# MAIN CHATBOT
# ════════════════════════════════════════════════════════════

def run_chatbot():
    if not os.path.exists(SERVER_PATH):
        print(f"❌  mcp_server.py not found at:\n   {SERVER_PATH}")
        sys.exit(1)

    print("\n🔌  Launching MCP server (mcp_server.py)...")

    # Start the MCP session — this launches mcp_server.py as a subprocess
    # and keeps the connection alive for the whole chat session
    session = MCPSession(SERVER_PATH)

    tools = session.list_tools()
    print(f"✅  MCP server ready. {len(tools)} tools discovered:")
    for t in tools:
        print(f"     • {t.name}")
    print()

    # Strands agent — used only for natural language responses
    # Tool calls go directly through MCPSession.call()
    agent = Agent(
        model=model,
        tools=[],     # no Strands tool wrapping needed
        system_prompt=(
            "You are a helpful, concise AI assistant with access to "
            "4 MCP tools: calculator, get_weather, get_system_info, word_counter.\n"
            "When [Tool result] is provided, present it naturally in 1-2 sentences.\n"
            "For general chat, reply directly. Keep all replies short."
        ),
    )

    print("=" * 62)
    print("  Challenge 5 — MCP Chatbot")
    print("  Model  : Ollama llama3.2:3b")
    print("  Server : mcp_server.py via stdio transport")
    print("=" * 62)
    print("  Try these:")
    print("  • 256 * 48")
    print("  • what's the weather in Tokyo?")
    print("  • what's my system info?")
    print("  • count words in: The quick brown fox jumps")
    print("  • /tools    ← list MCP tools")
    print("  • quit      ← exit")
    print("=" * 62 + "\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye! 👋")
                break

            if user_input.lower() in ("quit", "exit", "bye", ""):
                print("Goodbye! 👋")
                break

            if user_input.lower() == "/tools":
                print(f"\n  📦  MCP Tools ({len(tools)}):")
                for t in tools:
                    desc = (t.description or "").split("\n")[0][:55]
                    print(f"      • {t.name:<22} {desc}")
                print()
                continue

            # ── Detect intent and call MCP tool directly ──────
            intent, value = detect_intent(user_input)
            tool_result   = ""

            if intent == "math" and value:
                print(f"  🔧 MCP → calculator(expression='{value}')")
                tool_result = session.call("calculator", expression=value)
                print(f"  📤 {tool_result}")

            elif intent == "weather" and value:
                print(f"  🔧 MCP → get_weather(city='{value}')")
                tool_result = session.call("get_weather", city=value)
                print(f"  📤\n{tool_result}")

            elif intent == "sysinfo":
                print("  🔧 MCP → get_system_info()")
                tool_result = session.call("get_system_info")
                print(f"  📤\n{tool_result}")

            elif intent == "wordcount" and value:
                print(f"  🔧 MCP → word_counter(text=...)")
                tool_result = session.call("word_counter", text=value)
                print(f"  📤\n{tool_result}")

            # ── Build prompt and get agent reply ──────────────
            parts = []
            if tool_result:
                parts.append(f"[Tool result from MCP server]\n{tool_result}")
            parts.append(f"[User message]\n{user_input}")

            print("\nAgent: ", end="", flush=True)
            try:
                response = agent("\n\n".join(parts))
                # Strands streams the reply to stdout automatically
            except Exception as e:
                print(f"[Error: {e}]")

            print()

    finally:
        session.close()


if __name__ == "__main__":
    run_chatbot()
