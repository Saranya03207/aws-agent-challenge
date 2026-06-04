# ============================================================
# Challenge 1 - My First AI Agent
# Using: Strands SDK + Ollama (llama3.2:3b running locally)
# ============================================================

# Step 1: Import the Agent class from the Strands SDK
from strands import Agent

# Step 2: Import the Ollama model provider from Strands
from strands.models.ollama import OllamaModel

# Step 3: Create an Ollama model instance pointing to your local Ollama server
#   - model_id: the model you pulled with "ollama pull llama3.2:3b"
#   - host:     Ollama runs on localhost port 11434 by default
model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)

# Step 4: Create the Agent and give it a persona via the system_prompt
#   - The system_prompt tells the model HOW to behave in every conversation
agent = Agent(
    model=model,
    system_prompt=(
        "You are a helpful AI assistant. "
        "Answer questions clearly and concisely."
    ),
)

# Step 5: Start a simple interactive chat loop
print("=" * 50)
print("  Simple AI Agent - Powered by Ollama llama3.2:3b")
print("  Type 'quit' or 'exit' to stop")
print("=" * 50)

while True:
    # Read user input from the terminal
    user_input = input("\nYou: ").strip()

    # Allow the user to exit cleanly
    if user_input.lower() in ("quit", "exit", ""):
        print("Goodbye!")
        break

    # Step 6: Send the message to the agent and get a response
    #   agent(user_input) returns an AgentResult object.
    #   Printing it shows the text reply.
    response = agent(user_input)
    print(f"\nAgent: {response}")
