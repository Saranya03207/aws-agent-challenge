# ============================================================
# Challenge 3 - Memory Agent
# Using: Strands SDK + Ollama (llama3.2:3b) + Mem0 + FAISS
#
# What this does:
#   - Remembers things you tell it (name, preferences, facts)
#   - Recalls them in future messages — even after restarts
#   - Everything runs 100% locally — no API keys needed
#
# Setup commands (run once before starting):
#   pip install mem0ai faiss-cpu strands-agents python-dateutil
#   ollama pull llama3.2:3b
#   ollama pull nomic-embed-text     <-- small model for embeddings
# ============================================================

# --- Standard library ---
import os                         # For file paths
import json                       # For pretty-printing memory list

# --- Strands SDK ---
from strands import Agent
from strands.models.ollama import OllamaModel

# --- Mem0: the persistent memory layer ---
from mem0 import Memory


# ============================================================
# SECTION 1: Configure Mem0 with Ollama + FAISS
#
# Mem0 needs 3 components:
#   llm        -> used to extract/summarise facts from messages
#   embedder   -> converts text to vectors for similarity search
#   vector_store -> where those vectors are stored (FAISS = local file)
# ============================================================

# Path where FAISS will save its index file on disk
# This is what makes memory PERSISTENT across restarts
MEMORY_PATH = os.path.join(os.path.dirname(__file__), "memory_store")
os.makedirs(MEMORY_PATH, exist_ok=True)   # Create folder if it doesn't exist

# Full Mem0 configuration dictionary
MEM0_CONFIG = {
    # LLM: used by Mem0 internally to extract meaningful facts
    # from the conversation (e.g. "user's name is Saranya")
    # Using llama3.2:1b here (not 3b) — it's faster for simple
    # fact extraction and reduces the wait after each message.
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "llama3.2:3b",
            "ollama_base_url": "http://localhost:11434",
            "temperature": 0.1,
            "max_tokens": 1000,
        },
    },

    # EMBEDDER: converts text into numeric vectors
    # nomic-embed-text is a lightweight Ollama model built for embeddings
    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "nomic-embed-text",
            "ollama_base_url": "http://localhost:11434",
        },
    },

    # VECTOR STORE: FAISS stores vectors locally as a file
    # collection_name = the name of your memory "database"
    # path           = folder where the .index file is saved
    # embedding_model_dims = must match nomic-embed-text output (768)
    "vector_store": {
        "provider": "faiss",
        "config": {
            "collection_name": "challenge3_memory",
            "path": MEMORY_PATH,
            "embedding_model_dims": 768,
        },
    },
}

# Initialise the Mem0 Memory object with our config
# This loads the FAISS index from disk if it already exists
print("🧠 Initialising memory (loading existing memories from disk)...")
memory = Memory.from_config(MEM0_CONFIG)
print(f"✅ Memory ready. Store location: {MEMORY_PATH}")


# ============================================================
# SECTION 2: Create the Strands Agent with Ollama
#
# This is the same agent from Challenge 1 — it handles
# the actual conversation. Mem0 is wired in separately.
# ============================================================

model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)

agent = Agent(
    model=model,
    system_prompt=(
        "You are a helpful, concise AI assistant with a great memory. "
        "When the user provides personal information, acknowledge it briefly in one sentence. "
        "When answering questions, use any [Memory context] provided — "
        "especially the user's name and preferences. "
        "Keep all replies short and to the point — no more than 3 sentences. "
        "Do not add disclaimers, confidentiality notes, or unnecessary padding."
    ),
)


# ============================================================
# SECTION 3: Memory helper functions
#
# These wrap Mem0's add/search API so the main loop stays clean
# ============================================================

# A fixed user ID — Mem0 uses this to separate memories per user
# In a real app this would be a login session ID or user account ID
USER_ID = "Saranya"


def save_to_memory(user_message: str, agent_reply: str) -> None:
    """
    Saves the latest exchange to Mem0.
    Mem0 automatically extracts facts (name, preferences, etc.)
    from the conversation and stores them as vector embeddings.

    Note: newer Mem0 versions want a plain string for add(),
    not a list of dicts — so we format the exchange as text.
    """
    # Format conversation as a plain text string
    # This avoids the "type 'dict' is not supported" SQLite error
    # that occurs when Mem0 tries to serialise the messages list
    conversation = (
        f"User said: {user_message}\n"
        f"Assistant replied: {agent_reply}"
    )
    print("Saving memory... ", end="", flush=True)
    memory.add(conversation, user_id=USER_ID)
    print("✅ saved")

def get_relevant_memories(query: str) -> str:
    """
    Searches stored memories for anything relevant to the current query.
    Returns a formatted string to inject into the agent's context.
    """
    results = memory.search(query, filters={"user_id": USER_ID}, limit=5)

    # results is a dict with key "results" containing a list of memory objects
    memories = results.get("results", [])

    if not memories:
        return ""   # Nothing found — don't add anything to context

    # Format the memories as a readable list
    memory_text = "Relevant things I remember about you:\n"
    for i, mem in enumerate(memories, 1):
        memory_text += f"  {i}. {mem['memory']}\n"

    return memory_text


def show_all_memories() -> None:
    """
    Prints every memory stored for this user.
    Useful for debugging or curiosity.
    """
    all_mems = memory.get_all(filters={"user_id": USER_ID})
    memories  = all_mems.get("results", [])

    if not memories:
        print("\n  (No memories stored yet)")
        return

    print(f"\n  📋 All stored memories for user '{USER_ID}':")
    for i, mem in enumerate(memories, 1):
        print(f"     {i}. {mem['memory']}")
    print()


# ============================================================
# SECTION 4: Interactive Chat Loop
#
# Flow for every message:
#   1. Search Mem0 for relevant past memories
#   2. Inject those memories into the prompt as context
#   3. Send the enriched prompt to the Strands agent
#   4. Save the new exchange back to Mem0
# ============================================================

print("\n" + "=" * 60)
print("  Challenge 3 - Memory Agent (Ollama + Mem0 + FAISS)")
print("=" * 60)
print("  Try saying:")
print("  • My name is Shersha")
print("  • I love Python programming")
print("  • What is my name?   (tests memory recall)")
print("  • What do I like?    (tests memory recall)")
print("  • /memories          (show all stored memories)")
print("  • /clear             (clear all memories)")
print("  • quit               (exit)")
print("=" * 60 + "\n")

while True:
    # --- Read user input ---
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        break
w
    # --- Exit commands ---
    if user_input.lower() in ("quit", "exit", ""):
        print("Goodbye! Your memories are saved for next time.")
        break

    # --- Special debug command: show all memories ---
    if user_input.lower() == "/memories":
        show_all_memories()
        continue

    # --- Special command: clear all memories ---
    if user_input.lower() == "/clear":
        memory.delete_all(filters={"user_id": USER_ID})
        print("  🗑️  All memories cleared.\n")
        continue

    # --- STEP 1: Search memory for relevant context ---
    context = get_relevant_memories(user_input)

    # --- STEP 2: Build the enriched prompt ---
    # If we found relevant memories, prepend them so the agent knows them
    if context:
        enriched_prompt = (
            f"[Memory context]\n{context}\n"
            f"[User message]\n{user_input}"
        )
    else:
        enriched_prompt = user_input

    # --- STEP 3: Ask the agent ---
    # agent() streams text to stdout automatically (that's the first print).
    # We call str(response) ONLY to get the text for memory saving —
    # we do NOT print it again to avoid the duplicate output.
    print("\nAgent: ", end="", flush=True)
    response = agent(enriched_prompt)
    reply_text = response.message   # extract text without re-printing

    # --- STEP 4: Save this exchange to memory ---
    # Run silently in the background — user doesn't need to see this
    try:
        save_to_memory(user_input, reply_text)
    except Exception as e:
        # Don't crash the chat if memory saving fails
        print(f"  ⚠️  Memory save warning: {e}")

    print()  # blank line for readability
