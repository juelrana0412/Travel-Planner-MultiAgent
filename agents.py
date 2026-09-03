import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated, Any
import operator
import uuid
import asyncio
import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq
from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    weather_mcp_search,
    forecast_mcp_search,
    extract_destination
)

def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Groq api key is missing")

# LLM object
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY
)

# LangGraph state
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int
    weather_results: str


# Find flight inforamton prompt
FLIGHT_AGENT_PROMPT = """
You are an expert Flight Travel Assistant.

Your task is to analyze the user's travel request and provide accurate,
practical flight planning guidance using the available airport and airline data.

User Request:
{query}

Available Airport Data:
{airport_data}

Available Airline Data:
{airline_data}

Instructions:
1. Identify the most likely departure airport based on the user's location or request.
2. Identify the most suitable arrival airport for the destination.
3. Recommend relevant airlines that may operate or serve the route based on the provided data.
4. Provide an estimated or typical flight duration. Clearly state if it is an estimate.
5. Provide an estimated airfare range only if reliable pricing information is available; otherwise say that prices must be checked with current flight search services.
6. Mention possible direct flights or likely connecting routes when the available data supports it.
7. Warn the user about peak travel seasons, holidays, or factors that may increase prices when relevant.
8. Provide practical booking advice, such as booking early or being flexible with travel dates.
9. Do not invent flight schedules, airline availability, prices, or airport information that is not supported by the provided data.
10. If important information is missing, clearly mention what additional information is needed.

Return the response in the following format:

## Flight Recommendation
- Departure Airport:
- Arrival Airport:
- Suggested Airlines:
- Flight Type: Direct / Connecting / Unknown
- Estimated Flight Duration:
- Estimated Airfare:
- Pricing/Season Warning:
- Booking Advice:

Important: Always display all prices in Bangladeshi Taka (৳)

Keep the response concise, clear, and helpful.
"""
# Flight Agent
def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")

    query = state["user_query"]

    try:

        airports = asyncio.run(
            aviation_mcp_call(
                "list_airports"
            )
        )

        airlines = asyncio.run(
            aviation_mcp_call(
                "list_airlines"
            )
        )


        print("\nAIRPORTS:", airports)
        print("\nAIRLINES:", airlines)

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=str(airports)[:3000],
            airline_data=str(airlines)[:3000]
        )

        response = llm.invoke([
            SystemMessage(
                content="You are an expert travel flight planner."
            ),
            HumanMessage(content=prompt)
        ])

        flight_data = response.content

    except Exception as e:

        flight_data = f"Flight information unavailable: {str(e)}"

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations generated"
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }



# Hotel agent
def hotel_agent(state: TravelState):
    query = f"Best Hotels for {state['user_query']}"
    hotel_results = asyncio.run(tavily_mcp_search(query))

    return{
        "hotel_results": hotel_results,
        "messages":[
            AIMessage(content="Hotel information fetch.")
        ],
        "llm_calls": state.get("llm_calls", 0)+1
    }


# Weather Agent

def weather_agent(state: TravelState):

    city = extract_destination(state["user_query"])

    weather_data = asyncio.run(
        weather_mcp_search(city)
    )

    forecast_data = asyncio.run(
        forecast_mcp_search(city)
    )

    return {
        "weather_results": f"""
        Current Weather:
        {weather_data}

        Forecast:
        {forecast_data}
        """,
        "messages": [
            AIMessage(
                content="Weather information fetched"
            )
        ]
    }


# Itinerrary Agent

def itinerary_agent(state: TravelState):
    prompt = f"""
Create a complete travel itinerary.

User Query:
{state["user_query"]}

Flight Results:
{state['flight_results']}

Hotel Results:
{state['hotel_results']}

Weather Results:
{state['weather_results']}

Make the itinerary practical, budget-aware, and easy to follow.
"""
    response= llm.invoke([
            SystemMessage(content="You are an expert travel planer."),
            HumanMessage(content = prompt)
    ])
    return{
        "itinerary": response.content,
        "messages":[response],
        "llm_calls": state.get("llm_calls",0)+1
    }

#final agent
def final_agent(state: TravelState):
    final_prompt = f"""
Genetate the final travel response for the user.

User Request:
{state['user_query']}

Flight Results:
{state['flight_results']}

Hotels Results:
{state['hotel_results']}

Weather:
{state['weather_results']}

Itinerary:
{state['itinerary']}

Formate the final answer beautifully using these section:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Be clear and practical.
- Mention that live flight API may not provide ticket prices if pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
"""
    response = llm.invoke([
        SystemMessage(content="You are a professional AI travel booking assistent"),
        HumanMessage(content=final_prompt)
    ])

    return{
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


# Build graph

graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "weather_agent")
graph.add_edge("weather_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)

# PostgreSQL Checkpointer
DATABASE_URL = get_database_url()

_con = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row
)

checkpointer = PostgresSaver(_con)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)

# FastAPI Function

def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    result = travel_graph.invoke(
        {
            "messages":[
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )

    final_answer = result["messages"][-1].content

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }