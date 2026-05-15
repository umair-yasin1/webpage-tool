
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated
from typing import Literal
import operator
import requests
import os
import time


load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)



@tool 
def web_search(query:str) -> str:
    """Search the web for current events, news, jobs, or facts."""

    try:
        from ddgs import DDGS
        time.sleep(0.5)
        with DDGS() as ddg:
            results = list(ddg.text(query, max_results=2))
            if results:
                output =[]
                for r in results[:2]:
                    title = r.get('title', 'No title')[:100]
                    body = r.get('body', '')[:300]
                    output.append(f"📌 {title}\n   {body}")
                return "\n\n".join(output)
    except Exception as e:
        print(f"⚠️ Search error: {e}")
    
    return f"Information about: {query}"

#  BIND TOOL - Connect Chefs to Waiter

tools = [web_search]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

# SECTION 9: DEFINE STATE (The Order Ticket)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int
    tool_used: bool

# SECTION 10: SYSTEM PROMPT (Instructions for AI)

SYSTEM_PROMPT = """You are a helpful assistant with a web search tool.

INSTRUCTIONS:
1. Use web_search to find current information
2. After receiving search results, ALWAYS provide a clear, concise answer summarizing what you found
3. Include specific numbers, dates, and facts from the search results
4. If the search results don't contain the answer, say so

Available tool:
- web_search: Use for news, jobs, current events, Universal Credit, wages, salaries, etc.

Example format:
- Search results show that Universal Credit standard allowance is £292.11 for single under 25...

Always provide a helpful answer after searching."""

# SECTION 11: NODE 1 - THE WAITER (Decides which tool)

def llm_call(state: AgentState):
    """Waiter reads the question and decides which chef to send it to"""
    response = model_with_tools.invoke(
        [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    )

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
        "tool_used": state.get("tool_used", False)
    }


# SECTION 12: NODE 2 - THE CHEF (Actually runs the tool)
def tool_node(state: AgentState):
    """Chef cooks the dish - runs the actual tool function"""
    results = []  # ← This is a LIST
    last_message = state["messages"][-1]
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        print(f"🔧 Tool used: {tool_name}")

        if tool_name in tools_by_name:
            try:
                # FIXED: use a DIFFERENT variable name (not 'results')
                tool_result = tools_by_name[tool_name].invoke(tool_args)  # ← 'tool_result' not 'results'
                print(f"   Result: {tool_result[:100]}...")  # Debug print
                
                results.append(ToolMessage(
                    content=str(tool_result),  # ← use 'tool_result'
                    tool_call_id=tool_call["id"],
                    name=tool_name
                ))
            except Exception as e:
                print(f"   Error: {e}")
                results.append(ToolMessage(
                    content=f"Tool error: {e}",
                    tool_call_id=tool_call["id"],
                    name=tool_name
                ))
    
    return {
        "messages": results,
        "tool_used": True
    }
# SECTION 13: NODE 3 - THE EXPEDITOR (Decides to continue or stop)

def should_continue(state: AgentState) -> Literal["tool_node", END]:
    """Expeditor decides: 'Serve the food or keep cooking?'"""
    last_message = state["messages"][-1]
    tool_used = state.get("tool_used", False)
    llm_calls = state.get("llm_calls", 0)
    
    if tool_used:
        return END
    
    if llm_calls >= 2:
        return END
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool_node"
    
    return END


# SECTION 14: BUILD THE GRAPH (The Kitchen Layout)
# ═══════════════════════════════════════════════════════════════
# Replace from here down:

graph = StateGraph(AgentState)
graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)
graph.add_edge(START, "llm_call")

graph.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node",
        END: END
    }
)


graph.add_edge("tool_node", "llm_call")
agent = graph.compile()

print("✅ Agent compiled successfully")


# SECTION 15: TEST QUESTIONS (10 varied questions)

test_questions = [
    # DWP and benefits relevant - connects to your background
    "What are the current Universal Credit rates in the UK 2026?",
    "What is the current UK minimum wage in 2026?",
    "What benefits are available for people looking for work in the UK?",

    # AI career relevant - connects to your goal
    "What AI engineering roles are hiring in the UK right now?",
    "What skills do UK employers want for AI engineer jobs in 2026?",
    "What is the average salary for an AI engineer in the UK in 2026?",

    # General UK current affairs
    "What is the Bank of England base rate right now?",
    "What is the current UK unemployment rate?",

    # Stretch questions - tests summarisation
    "What are the latest developments in AI agents in 2026?",
    "What free resources are available to learn AI agent engineering in the UK?"
]

# SECTION 16: RUN THE TESTS

print("\n" + "="*60)
print("🧪 TESTING COMBINED AGENT WITH 10 QUESTIONS")
print("="*60)

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*50}")
    print(f" Q{i}: {question}")
    print(f"\n{'='*50}")

    try:
        result = agent.invoke({
            "messages": [HumanMessage(content=question)],
            "llm_calls": 0,
            "tool_used": False
        })
        final_message = result["messages"][-1]
        print(f"\n✅ Answer: {final_message.content}")
        
    except Exception as e:
        print(f"\n⚠️ Error: {e}")
    
    print("-" * 40)

print("\n" + "="*60)
print("🎉 TEST COMPLETE!")
print("="*60)