# ============================================================
# Challenge 4 - Full Agent
# Using: Strands SDK + Ollama (llama3.2:3b) + Mem0 + FAISS
#
# Combines: Basic agent + 3 Tools + Persistent Memory
# Everything runs 100% locally — no API keys, no cloud.
#
# ─── One-time setup ────────────────────────────────────────
#   pip install strands-agents mem0ai faiss-cpu python-dateutil
#   ollama pull llama3.2:3b
#   ollama pull nomic-embed-text
# ─── Each time you run ─────────────────────────────────────
#   Terminal 1:  ollama serve
#   Terminal 2:  python starter.py
# ============================================================

import os
import random
import threading
from datetime import date

from strands import Agent, tool
from strands.models.ollama import OllamaModel
from mem0 import Memory


# ════════════════════════════════════════════════════════════
# SECTION 2 — TOOL IMPLEMENTATIONS
#
# Instead of relying on the small model to decide which tool
# to call, we detect the user's intent ourselves using keywords,
# then call the right tool function directly.
# The @tool decorator is kept so Strands still registers them,
# but we also call them manually when needed.
# ════════════════════════════════════════════════════════════

@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression and returns the result.
    Use for arithmetic: +, -, *, /, **, parentheses.

    Args:
        expression: e.g. "28 * 2", "100 / 4 + 7", "2 ** 10"
    Returns:
        The computed result as a string.
    """
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"🔢  {expression} = {result}"
    except ZeroDivisionError:
        return "Error: Cannot divide by zero."
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def get_weather(city: str) -> str:
    """
    Returns the weather report for a city.
    Use only when the user asks about weather, temperature, or forecast.

    Args:
        city: A real city name, e.g. "Chennai", "Tokyo", "London"
    Returns:
        A formatted weather report string.
    """
    conditions = ["Sunny", "Cloudy", "Rainy", "Partly Cloudy", "Windy", "Snowy"]
    random.seed(sum(ord(c) for c in city.lower()))
    temp_c    = random.randint(-5, 40)
    temp_f    = round(temp_c * 9 / 5 + 32, 1)
    condition = random.choice(conditions)
    humidity  = random.randint(30, 90)
    wind_kmh  = random.randint(5, 60)
    return (
        f"🌤  Weather in {city.title()}:\n"
        f"    Condition  : {condition}\n"
        f"    Temperature: {temp_c}°C  /  {temp_f}°F\n"
        f"    Humidity   : {humidity}%\n"
        f"    Wind Speed : {wind_kmh} km/h"
    )


@tool
def calculate_age(birth_date: str) -> str:
    """
    Calculates exact age from a date of birth (YYYY-MM-DD).
    Use only when the user asks to calculate age from a birthdate.

    Args:
        birth_date: e.g. "1990-05-15"
    Returns:
        Age in years, months, and days.
    """
    try:
        year, month, day = map(int, birth_date.split("-"))
        dob   = date(year, month, day)
        today = date.today()
        if dob > today:
            return "Error: Birth date cannot be in the future."
        try:
            from dateutil.relativedelta import relativedelta
            delta   = relativedelta(today, dob)
            age_str = f"{delta.years} years, {delta.months} months, {delta.days} days"
        except ImportError:
            years = today.year - dob.year
            if (today.month, today.day) < (dob.month, dob.day):
                years -= 1
            age_str = f"{years} years"
        return (
            f"🎂  Age Calculation:\n"
            f"    Date of Birth : {dob.strftime('%B %d, %Y')}\n"
            f"    Today         : {today.strftime('%B %d, %Y')}\n"
            f"    Age           : {age_str}"
        )
    except ValueError:
        return "Error: Use YYYY-MM-DD format, e.g. '1990-05-15'."


# ════════════════════════════════════════════════════════════
# SECTION 3 — INTENT DETECTION
#
# llama3.2:3b is unreliable at tool-calling — it outputs raw
# JSON like {"name": "", "parameters": {}} instead of using
# the tool properly.
#
# Solution: detect intent ourselves with simple keyword rules,
# call the tool function directly, then pass the result to the
# agent as plain text context. The agent only needs to respond
# naturally — no tool-calling JSON involved.
# ════════════════════════════════════════════════════════════

import re

# Patterns for math: digits with operators, or words like "calculate 28*2"
MATH_PATTERN = re.compile(
    r'(\d+\s*[\+\-\*\/\^]\s*\d+)'          # e.g. 28*2, 100 + 50
    r'|(\d+\s*\*\*\s*\d+)'                  # e.g. 2**10
    r'|(calculate|compute|solve|what is)\s+[\d\s\+\-\*\/\(\)\^\.]+',
    re.IGNORECASE
)

WEATHER_KEYWORDS = {"weather", "temperature", "forecast", "raining",
                    "sunny", "cloudy", "hot", "cold", "climate", "humid", "rain"}

AGE_KEYWORDS     = {"age", "born", "birthday", "birth", "old", "years old"}

# Matches a date in YYYY-MM-DD format anywhere in the message
DATE_PATTERN = re.compile(r'\b(\d{4}-\d{2}-\d{2})\b')


def detect_intent(text: str):
    """
    Returns a tuple: (intent, extracted_value)
      intent: 'math' | 'weather' | 'age' | 'chat'
      extracted_value: the expression / city / date, or None
    """
    lower = text.lower()
    words = set(lower.split())

    # ── Age intent ───────────────────────────────────────────
    # Check age before math because dates contain numbers
    date_match = DATE_PATTERN.search(text)
    if date_match and (AGE_KEYWORDS & words):
        return ("age", date_match.group(1))

    # ── Weather intent ───────────────────────────────────────
    if WEATHER_KEYWORDS & words:
        # Extract city: last capitalised word or word after "in"
        in_match = re.search(r'\bin\s+([A-Za-z]+)', text, re.IGNORECASE)
        if in_match:
            return ("weather", in_match.group(1))
        # Fallback: last word
        tokens = text.split()
        if tokens:
            return ("weather", tokens[-1])

    # ── Math intent ──────────────────────────────────────────
    math_match = MATH_PATTERN.search(text)
    if math_match:
        # Pull out just the numeric expression
        expr_match = re.search(
            r'[\d\s\+\-\*\/\(\)\^\.]+(\*\*[\d\s]+)?', text
        )
        if expr_match:
            expr = expr_match.group(0).strip()
            # Replace ^ with ** for Python eval
            expr = expr.replace("^", "**")
            return ("math", expr)

    return ("chat", None)


# ════════════════════════════════════════════════════════════
# SECTION 4 — MEM0 + FAISS SETUP
# ════════════════════════════════════════════════════════════

MEMORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_store")
os.makedirs(MEMORY_PATH, exist_ok=True)

MEM0_CONFIG = {
    "llm": {
        "provider": "ollama",
        "config": {
            "model"          : "llama3.2:3b",
            "ollama_base_url": "http://localhost:11434",
            "temperature"    : 0.1,
            "max_tokens"     : 500,
        },
    },
    "embedder": {
        "provider": "ollama",
        "config": {
            "model"          : "nomic-embed-text",
            "ollama_base_url": "http://localhost:11434",
        },
    },
    "vector_store": {
        "provider": "faiss",
        "config": {
            "collection_name"      : "challenge4_memory",
            "path"                 : MEMORY_PATH,
            "embedding_model_dims" : 768,
        },
    },
}

print("🧠  Loading memory from disk...")
memory = Memory.from_config(MEM0_CONFIG)
print(f"✅  Memory ready  →  {MEMORY_PATH}\n")


# ════════════════════════════════════════════════════════════
# SECTION 5 — AGENT (conversation only — no tool-calling)
#
# We pass tools=[] here because we handle tool dispatch ourselves.
# The agent's only job is to produce natural language replies
# using the context we give it.
# ════════════════════════════════════════════════════════════

model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)

agent = Agent(
    model=model,
    tools=[],    # tool dispatch is handled manually — see Section 3
    system_prompt=(
        "You are a helpful, concise AI assistant.\n"
        "When [Memory context] is provided, use it to personalise replies.\n"
        "When [Tool result] is provided, present it clearly and naturally.\n"
        "Keep all replies to 2-3 sentences. No disclaimers or padding."
    ),
)


# ════════════════════════════════════════════════════════════
# SECTION 6 — MEMORY HELPERS
# ════════════════════════════════════════════════════════════

USER_ID = "saranya"    # change this to your name


def save_to_memory_background(user_msg: str, agent_reply: str) -> None:
    """Saves conversation to Mem0 in a background thread — non-blocking."""
    def _save():
        try:
            memory.add(
                f"User said: {user_msg}\nAssistant replied: {agent_reply}",
                user_id=USER_ID,
            )
            print("  💾 Memory saved ✅", flush=True)
        except Exception as e:
            print(f"  ⚠️  Memory save warning: {e}", flush=True)
    threading.Thread(target=_save, daemon=True).start()
    print("  💾 Saving memory in background...", flush=True)


def get_relevant_memories(query: str) -> str:
    """Returns top-5 relevant memories as a formatted string, or empty string."""
    try:
        results  = memory.search(query, filters={"user_id": USER_ID}, limit=5)
        memories = results.get("results", [])
        if not memories:
            return ""
        lines = ["Relevant things I remember about you:"]
        for i, mem in enumerate(memories, 1):
            lines.append(f"  {i}. {mem['memory']}")
        return "\n".join(lines)
    except Exception:
        return ""


def show_all_memories() -> None:
    """Prints all stored memories. Triggered by /memories."""
    try:
        all_mems = memory.get_all(filters={"user_id": USER_ID})
        mems     = all_mems.get("results", [])
    except Exception as e:
        print(f"  ⚠️  Could not load memories: {e}")
        return
    if not mems:
        print("\n  (No memories stored yet)\n")
        return
    print(f"\n  📋  All memories for '{USER_ID}':")
    for i, m in enumerate(mems, 1):
        print(f"      {i}. {m['memory']}")
    print()


# ════════════════════════════════════════════════════════════
# SECTION 7 — INTERACTIVE CHAT LOOP
#
# Pipeline every turn:
#  1. Detect intent (math / weather / age / chat)
#  2. If tool intent → call tool directly, get result string
#  3. Search memory for relevant context
#  4. Build prompt = memory context + tool result + user message
#  5. Agent produces a natural language reply
#  6. Background thread saves the exchange to Mem0
# ════════════════════════════════════════════════════════════

print("=" * 62)
print("  Challenge 4 — Full Agent  (Tools + Memory)")
print("  Model : Ollama llama3.2:3b")
print("  Memory: Mem0 + FAISS  (persists across restarts)")
print("=" * 62)
print("  Try these:")
print("  • Hey, my name is Saranya and I love coding")
print("  • What is 128 * 256?  or just type  128*256")
print("  • What's the weather in Chennai?")
print("  • How old is someone born on 1995-06-15?")
print("  • What is my name?          ← memory recall")
print("  • What do I like?           ← memory recall")
print("  • /memories                 ← list all stored facts")
print("  • /clear                    ← wipe all memories")
print("  • quit                      ← exit")
print("=" * 62 + "\n")

while True:
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye! 👋")
        break

    if user_input.lower() in ("quit", "exit", "bye", ""):
        print("Goodbye! Your memories are saved. 👋")
        break

    if user_input.lower() == "/memories":
        show_all_memories()
        continue

    if user_input.lower() == "/clear":
        try:
            memory.delete_all(filters={"user_id": USER_ID})
            print("  🗑️   All memories cleared.\n")
        except Exception as e:
            print(f"  ⚠️  Could not clear: {e}")
        continue

    # ── STEP 1: Detect intent and call tool directly ──────────
    intent, value = detect_intent(user_input)
    tool_result   = ""

    if intent == "math" and value:
        tool_result = calculator(value)
        print(f"\n  🔧 Calculator: {tool_result}")

    elif intent == "weather" and value:
        tool_result = get_weather(value)
        print(f"\n  🔧 Weather tool:\n{tool_result}")

    elif intent == "age" and value:
        tool_result = calculate_age(value)
        print(f"\n  🔧 Age calculator:\n{tool_result}")

    # ── STEP 2: Search memory ─────────────────────────────────
    context = get_relevant_memories(user_input)

    # ── STEP 3: Build prompt ──────────────────────────────────
    parts = []
    if context:
        parts.append(f"[Memory context]\n{context}")
    if tool_result:
        parts.append(f"[Tool result]\n{tool_result}")
    parts.append(f"[User message]\n{user_input}")
    prompt = "\n\n".join(parts)

    # ── STEP 4: Agent produces natural reply ──────────────────
    print("\nAgent: ", end="", flush=True)
    try:
        response   = agent(prompt)
        reply_text = response.message
    except Exception as e:
        reply_text = ""
        print(f"[Error: {e}]")

    # ── STEP 5: Save to memory in background ──────────────────
    if reply_text:
        save_to_memory_background(user_input, reply_text)

    print()
