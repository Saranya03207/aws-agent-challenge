# ============================================================
# Challenge 2 - Tools Agent
# Using: Strands SDK + Ollama (llama3.2:3b running locally)
# Tools: Calculator, Weather, Age Calculator
# ============================================================

# --- Imports ---
from strands import Agent, tool          # Agent class + @tool decorator
from strands.models.ollama import OllamaModel
from datetime import date                # For age calculator
import random                            # For simulated weather data


# ============================================================
# TOOL 1: Calculator
# The @tool decorator tells Strands this function is a tool
# the agent can call. The docstring becomes the tool description.
# ============================================================
@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression and returns the result.
    Use this for any arithmetic: addition, subtraction,
    multiplication, division, powers, etc.

    Args:
        expression: A math expression as a string, e.g. "2 + 2" or "10 * (3 + 4)"

    Returns:
        The result of the expression as a string.
    """
    try:
        # eval() computes the math expression safely
        # We restrict builtins to prevent code injection
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except ZeroDivisionError:
        return "Error: Cannot divide by zero."
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


# ============================================================
# TOOL 2: Weather (Simulated)
# In a real app you'd call an API like OpenWeatherMap.
# Here we simulate responses so no API key is needed.
# ============================================================
@tool
def get_weather(city: str) -> str:
    """
    Returns the current weather for a given city.
    Provides temperature, condition, humidity, and wind speed.

    Args:
        city: Name of the city, e.g. "London" or "New York"

    Returns:
        A weather report string for that city.
    """
    # Simulated weather conditions for demo purposes
    conditions = ["Sunny", "Cloudy", "Rainy", "Partly Cloudy", "Windy", "Snowy"]
    
    # Use the city name to seed random so same city = same result
    random.seed(sum(ord(c) for c in city.lower()))

    temp_c   = random.randint(-5, 40)
    temp_f   = round(temp_c * 9 / 5 + 32, 1)
    condition = random.choice(conditions)
    humidity  = random.randint(30, 90)
    wind_kmh  = random.randint(5, 60)

    return (
        f"Weather in {city.title()}:\n"
        f"  Condition : {condition}\n"
        f"  Temperature: {temp_c}°C / {temp_f}°F\n"
        f"  Humidity  : {humidity}%\n"
        f"  Wind Speed : {wind_kmh} km/h"
    )


# ============================================================
# TOOL 3: Age Calculator
# Calculates exact age from a birth date.
# ============================================================
@tool
def calculate_age(birth_date: str) -> str:
    """
    Calculates a person's current age from their date of birth.

    Args:
        birth_date: Date of birth in YYYY-MM-DD format, e.g. "1990-05-15"

    Returns:
        The person's age in years, months, and days.
    """
    try:
        # Parse the birth date string into a date object
        year, month, day = map(int, birth_date.split("-"))
        dob   = date(year, month, day)
        today = date.today()

        if dob > today:
            return "Error: Birth date cannot be in the future."

        # Calculate full years
        age_years = today.year - dob.year

        # Check if this year's birthday has passed yet
        had_birthday = (today.month, today.day) >= (dob.month, dob.day)
        if not had_birthday:
            age_years -= 1

        # Calculate remaining months
        months = today.month - dob.month
        if today.day < dob.day:
            months -= 1
        months = months % 12

        # Calculate remaining days
        from dateutil.relativedelta import relativedelta  # type: ignore
        delta = relativedelta(today, dob)

        return (
            f"Age Calculation:\n"
            f"  Date of Birth : {dob.strftime('%B %d, %Y')}\n"
            f"  Today         : {today.strftime('%B %d, %Y')}\n"
            f"  Age           : {delta.years} years, "
            f"{delta.months} months, {delta.days} days"
        )

    except ValueError:
        return (
            "Error: Invalid date format. "
            "Please use YYYY-MM-DD, e.g. '1990-05-15'."
        )
    except ImportError:
        # Fallback if python-dateutil is not installed
        age_years = today.year - dob.year
        if (today.month, today.day) < (dob.month, dob.day):
            age_years -= 1
        return (
            f"Date of Birth: {dob.strftime('%B %d, %Y')}\n"
            f"Today        : {today.strftime('%B %d, %Y')}\n"
            f"Age          : {age_years} years"
        )


# ============================================================
# SETUP: Create the Ollama model + Agent with all 3 tools
# ============================================================
model = OllamaModel(
    model_id="llama3.2:3b",
    host="http://localhost:11434",
)

agent = Agent(
    model=model,
    # Pass all three tool functions in a list
    tools=[calculator, get_weather, calculate_age],
    system_prompt=(
        "You are a helpful AI assistant with access to three tools:\n"
        "1. calculator    - for any math or arithmetic questions\n"
        "2. get_weather   - to check weather in any city\n"
        "3. calculate_age - to find out someone's age from their birthdate\n\n"
        "When a user asks a question that requires one of these tools, "
        "use the appropriate tool and present the result clearly. "
        "For general questions, answer directly without using tools."
    ),
)


# ============================================================
# INTERACTIVE LOOP: Chat with the agent
# ============================================================
print("=" * 55)
print("  Challenge 2 - Tools Agent (Ollama llama3.2:3b)")
print("=" * 55)
print("  Try asking:")
print("  • What is 25 * 48 + 100?")
print("  • What's the weather in Tokyo?")
print("  • How old is someone born on 1995-08-20?")
print("  • Type 'quit' to exit")
print("=" * 55)

while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() in ("quit", "exit", ""):
        print("Goodbye!")
        break

    # The agent automatically decides which tool to call
    # based on the user's question and the tool descriptions
    response = agent(user_input)
    print(f"\nAgent: {response}")
