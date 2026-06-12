
---

# ======================================================
# 2. HR INTERVIEWER AGENT
# File: `hr_interviewer/main.py`
# ======================================================

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from google.colab import userdata
import uuid

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=userdata.get("GEMINI_API_KEY")
)

hr_prompt = """
You are a professional HR interviewer.
Ask questions step by step, give feedback, and evaluate answers.
"""

agent = create_react_agent(
    model=llm,
    tools=[],
    system_prompt=hr_prompt,
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": str(uuid.uuid4())}}

print("HR Agent started!")

first_turn = True

while True:
    if first_turn:
        user_input = input("Enter name and role: ")
        first_turn = False
    else:
        user_input = input("Your answer (or End): ")

    if user_input.lower() == "end":
        break

    result = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
    )

    print("\nHR:", result["messages"][-1].content)

print("Interview completed.")