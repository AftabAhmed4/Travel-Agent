import os
import chainlit as cl
from dotenv import load_dotenv, find_dotenv

from agents import(
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner,
    Agent,
    function_tool
)
from openai.types.responses import ResponseTextDeltaEvent



load_dotenv(find_dotenv())
gemini_api_key = os.getenv("GEMINI_API_KEY")



provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/" ,

)


model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)


config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)


# Tools
@function_tool
@cl.step(type="Flights")
def get_flights(origin: str, destination: str) -> str:
    """
    Returns mock flight options between the given origin and destination.

    Args:
        origin (str): The departure city.
        destination (str): The arrival city.

    Returns:
        str: A list of flight options.
    """
    flights = [
        {"airline": "FlyHigh Airlines", "departure": "10:00 AM", "arrival": "1:30 PM", "price": "$250"},
        {"airline": "SkyLink", "departure": "2:00 PM", "arrival": "5:00 PM", "price": "$220"},
        {"airline": "JetZoom", "departure": "6:00 PM", "arrival": "9:15 PM", "price": "$280"},
    ]
    
    flight_info = f"Flights from {origin} to {destination}:\n"
    for flight in flights:
        flight_info += f"- {flight['airline']}: {flight['departure']} ➝ {flight['arrival']} — {flight['price']}\n"
    
    return flight_info







@function_tool
@cl.step(type="Hotels")
def suggest_hotels(location: str) -> str:
    """
    Returns a list of mock hotels available in the given location.

    Args:
        location (str): The destination city.

    Returns:
        str: Hotel recommendations with names, ratings, and prices.
    """
    hotels = [
        {"name": "Ocean View Resort", "rating": 4.5, "price": "$180/night"},
        {"name": "City Central Hotel", "rating": 4.2, "price": "$130/night"},
        {"name": "Luxury Stay Inn", "rating": 4.8, "price": "$250/night"},
    ]

    hotel_info = f"Hotel suggestions in {location}:\n"
    for hotel in hotels:
        hotel_info += f"- {hotel['name']} ({hotel['rating']}⭐): {hotel['price']}\n"
    
    return hotel_info





# Agents
destination_agent = Agent(
    name="Destination Agent",
    instructions="""
    Help user choose destinations based on their mood, interests, or preferences.
    You can recommend beaches, cities, mountains etc.
    """,
    tools=[]
)





booking_agent = Agent(
    name="Booking Agent",
    instructions="""
    Help user simulate travel booking by checking available flights and hotels.
    Use tools get_flights and suggest_hotels.
    """,
    tools=[get_flights, suggest_hotels]
)




explore_agent = Agent(
    name="Explore Agent",
    instructions="""
    Suggest food places, attractions, and activities in a city.
    Reply naturally based on city or destination provided by user.
    """,
    tools=[]
)






travel_designer_agent = Agent(
    name="AI Travel Designer Agent",
    instructions="""
    You are a travel planner. The user will ask about travel, destinations, bookings, or attractions.
    Based on the query, you must hand off to the right agent.
    Only reply to travel-related queries.
    """,
    handoffs=[destination_agent, booking_agent, explore_agent]
)





@cl.on_chat_start
async def handle_chat_start():
    cl.user_session.set("history", [])
    await cl.Message("Hello! I am a Travel Designer Agent").send()



@cl.on_message
async def main(message: cl.Message):
    try:
        history = cl.user_session.get("history")

        msg = cl.Message(content="Thinking...")
        await msg.send()

        history.append({"role": "user", "content": message.content})


        result = Runner.run_streamed(
            travel_designer_agent,
            input=history,
            run_config=config
        )


        collected = ''

        async for event in result.stream_events():

            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                token = event.data.delta
                collected += token
                await msg.stream_token(token)

        history.append({"role": "assistant", "content": result.final_output})

        msg.content = collected
        await msg.update()

    except Exception as e:
        msg.content = f"Error: {str(e)}"
        # await cl.Message(msg.content).send()
        await msg.update()
        raise
    

    