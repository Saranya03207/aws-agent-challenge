# ============================================================
# Challenge 5 — Local MCP Server
# File: mcp_server.py
#
# What is MCP?
#   Model Context Protocol (MCP) is an open standard that lets
#   AI agents connect to external tool servers. Instead of
#   defining tools inside your agent code (like Challenge 2),
#   tools live in a separate server process. The agent discovers
#   and calls them over a standard protocol.
#
# Architecture:
#   starter.py (agent)  ←──stdio──→  mcp_server.py (tools)
#
# This server exposes 4 tools:
#   1. calculator       — math expressions
#   2. get_weather      — simulated weather for any city
#   3. get_system_info  — system info (OS, Python version, time)
#   4. word_counter     — counts words/chars/sentences in text
#
# How to run:
#   You do NOT run this file manually.
#   starter.py launches it automatically as a subprocess.
#   But you CAN test it standalone: python mcp_server.py
#
# Setup:
#   pip install mcp
# ============================================================

# mcp is the official Python SDK for the Model Context Protocol
from mcp.server.fastmcp import FastMCP
import random
import platform
import sys
from datetime import datetime

# ── Create the MCP server instance ──────────────────────────
# "LocalToolsServer" is the server name — shows up in logs
mcp = FastMCP("LocalToolsServer")


# ============================================================
# MCP TOOL 1: Calculator
#
# @mcp.tool() registers this function as an MCP tool.
# The docstring becomes the tool description that the agent
# reads to decide when to call it — same idea as @tool in
# Strands, but now it lives in a separate server process.
# ============================================================
@mcp.tool()
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression and returns the result.
    Use for arithmetic: addition, subtraction, multiplication,
    division, powers, and expressions with parentheses.

    Args:
        expression: Math string e.g. "2 + 2", "10 * (3+4)", "2**8"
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


# ============================================================
# MCP TOOL 2: Weather (simulated)
#
# In a real project you'd call OpenWeatherMap or similar.
# This simulates consistent results per city — same city
# always returns the same weather so it feels realistic.
# ============================================================
@mcp.tool()
def get_weather(city: str) -> str:
    """
    Returns current weather for a given city.
    Provides temperature, condition, humidity, and wind speed.

    Args:
        city: City name e.g. "Chennai", "Tokyo", "New York"
    Returns:
        Formatted weather report string.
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


# ============================================================
# MCP TOOL 3: System Info
#
# Returns real information about the machine running the server.
# This demonstrates that MCP tools can access the host system —
# something a pure LLM cannot do on its own.
# ============================================================
@mcp.tool()
def get_system_info() -> str:
    """
    Returns current system information including OS, Python version,
    processor, and current date/time. No arguments needed.

    Returns:
        Formatted string with system details.
    """
    now = datetime.now()
    return (
        f"💻  System Information:\n"
        f"    OS           : {platform.system()} {platform.release()}\n"
        f"    Machine      : {platform.machine()}\n"
        f"    Processor    : {platform.processor() or 'Unknown'}\n"
        f"    Python       : {sys.version.split()[0]}\n"
        f"    Date & Time  : {now.strftime('%A, %B %d %Y — %H:%M:%S')}"
    )


# ============================================================
# MCP TOOL 4: Word Counter
#
# Analyses a piece of text and returns word count, character
# count, sentence count, and the most common word.
# Useful for writing assistance scenarios.
# ============================================================
@mcp.tool()
def word_counter(text: str) -> str:
    """
    Counts words, characters, and sentences in the given text.
    Also identifies the most frequently used word.

    Args:
        text: Any text to analyse, e.g. a sentence or paragraph.
    Returns:
        Analysis report as a formatted string.
    """
    if not text.strip():
        return "Error: No text provided."

    words      = text.split()
    word_count = len(words)
    char_count = len(text)
    char_no_spaces = len(text.replace(" ", ""))

    # Count sentences by splitting on . ! ?
    import re
    sentences  = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    sent_count = len(sentences)

    # Most common word (case-insensitive, ignore short words)
    from collections import Counter
    freq = Counter(w.lower().strip(".,!?") for w in words if len(w) > 2)
    top_word = freq.most_common(1)[0][0] if freq else "N/A"

    return (
        f"📝  Word Counter Analysis:\n"
        f"    Words            : {word_count}\n"
        f"    Characters       : {char_count} (with spaces)\n"
        f"    Characters       : {char_no_spaces} (without spaces)\n"
        f"    Sentences        : {sent_count}\n"
        f"    Most common word : '{top_word}'"
    )


# ============================================================
# SERVER ENTRY POINT
#
# mcp.run() starts the server and listens for tool call
# requests on stdio (standard input/output).
# The agent process communicates through stdin/stdout pipes —
# this is the MCP "stdio transport" pattern.
# ============================================================
if __name__ == "__main__":
    # IMPORTANT: Do NOT print anything to stdout in an MCP stdio server.
    # stdout is the JSON-RPC communication channel between client and server.
    # Any non-JSON text written to stdout will corrupt the protocol and
    # cause "Invalid JSON" / "Connection closed" errors on the client side.
    # Use sys.stderr for any debug messages instead.
    import sys
    print("MCP LocalToolsServer starting...", file=sys.stderr, flush=True)
    mcp.run(transport="stdio")
