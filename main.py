import asyncio
import json
import os
from datetime import date, datetime, timedelta
from textwrap import dedent
from typing import Any, Dict, Tuple

import streamlit as st
from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.nebius import Nebius
from agno.tools.mcp import MCPTools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

APP_TITLE = "🏨 AI Hotel Discovery Assistant"
APP_SUBTITLE = (
    "Plan smarter stays with AI-powered hotel search, structured filters, "
    "and detailed property insights."
)

DEFAULT_LOCATION = "Austin, Texas"
MODEL_OPTIONS = [
    "deepseek-ai/DeepSeek-V3-0324",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
]

AMENITY_OPTIONS = [
    "WiFi",
    "Pool",
    "Gym",
    "Spa",
    "Restaurant",
    "Bar",
    "Parking",
    "Pet Friendly",
    "Business Center",
    "Airport Shuttle",
    "Room Service",
    "Concierge",
]


st.set_page_config(
    page_title="AI Hotel Discovery Assistant",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def build_quick_query(location: str, search_type: str) -> str:
    location = location.strip()
    query_map = {
        "Find Hotels": f"Find available hotels in {location}",
        "Best Deals": f"Find hotels with the best deals and discounts in {location}",
        "Luxury Hotels": f"Find luxury and premium hotels in {location}",
        "Budget Options": f"Find budget-friendly and affordable hotels in {location}",
    }
    return query_map.get(search_type, "")


def build_advanced_query(
    location: str,
    checkin_date: date,
    checkout_date: date,
    adults: int,
    children: int,
    infants: int,
    pets: int,
    room_type: str,
    star_rating: str,
    amenities: list[str],
) -> str:
    query_parts = [f"Find hotels in {location.strip()}"]

    if checkin_date and checkout_date:
        query_parts.append(f"for dates {checkin_date} to {checkout_date}")

    guests = []
    if adults > 0:
        guests.append(f"{adults} adult{'s' if adults > 1 else ''}")
    if children > 0:
        guests.append(f"{children} child{'ren' if children > 1 else ''}")
    if infants > 0:
        guests.append(f"{infants} infant{'s' if infants > 1 else ''}")
    if pets > 0:
        guests.append(f"{pets} pet{'s' if pets > 1 else ''}")

    if guests:
        query_parts.append(f"for {', '.join(guests)}")

    if room_type != "Any":
        query_parts.append(f"preferably a {room_type.lower()}")

    if star_rating != "Any":
        query_parts.append(f"with {star_rating.lower()}")

    if amenities:
        query_parts.append(f"with amenities such as {', '.join(amenities)}")

    return " ".join(query_parts)


def get_response_template(search_mode: str) -> str:
    if search_mode == "Quick Search":
        return """
        ## Response Structure

        ### Search Summary
        - Location
        - Number of properties found
        - Search style

        ### Recommended Hotels
        For each result, include:
        - Hotel name
        - Rating
        - Location / neighborhood
        - Nightly price
        - Booking link if available
        - 2 to 3 standout amenities
        - A short why-it-stands-out note

        ### Best Picks
        - Best value
        - Highest rated
        - Best location

        Keep the response concise, practical, and easy to scan.
        """

    return """
    ## Response Structure

    ### Search Summary
    Include:
    - Destination
    - Check-in and check-out
    - Guest mix
    - Room preference
    - Star rating preference
    - Requested amenities
    - Total results

    ### Detailed Hotel Recommendations
    For each result, include:
    - Hotel name
    - Rating and review signal
    - Full address if available
    - Nightly price and fees if available
    - Room options
    - Booking link
    - Contact details if available
    - Amenities grouped logically
    - Policies such as cancellation, breakfast, parking, and check-in / check-out
    - Short match analysis explaining why the hotel fits the user's request

    ### Final Recommendations
    Include:
    - Best overall value
    - Luxury pick
    - Budget pick
    - Best for amenities
    - Best for location

    Use clean markdown with headings and bullets.
    """


async def run_hotel_agent(message: str, search_params: Dict[str, Any], api_key: str) -> str:
    if not api_key:
        return "❌ Please add your Nebius API key in the sidebar before running a search."

    try:
        server_params = StdioServerParameters(
            command="npx",
            args=["-y", "@openbnb/mcp-server-airbnb", "--ignore-robots-txt"],
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                mcp_tools = MCPTools(session=session)
                await mcp_tools.initialize()

                search_mode = search_params.get("search_mode", "Quick Search")
                response_template = get_response_template(search_mode)

                agent = Agent(
                    tools=[mcp_tools],
                    instructions=dedent(
                        f"""
                        You are an AI hotel discovery assistant built by Hard Parikh.
                        Help users find the most relevant hotel options based on their query and filters.

                        Current search mode: {search_mode}

                        User query:
                        "{message}"

                        Search parameters:
                        {json.dumps(search_params, indent=2)}

                        Use MCP tools to retrieve real hotel or property results before answering.

                        Rules:
                        - Always search first using MCP tools.
                        - Include actual prices, ratings, amenities, and listing details when available.
                        - Include direct booking links whenever available.
                        - If information is missing, say "Not available".
                        - Keep the response user-friendly and decision-oriented.
                        - Do not invent hotel details.

                        If no good results are found:
                        - Suggest nearby locations, different dates, or broader filters.

                        Format guidance:
                        {response_template}
                        """
                    ),
                    markdown=True,
                    show_tool_calls=True,
                    model=Nebius(
                        id=search_params.get("model_id", MODEL_OPTIONS[0]),
                        api_key=api_key,
                        temperature=search_params.get("temperature", 0.3),
                    ),
                )

                response = await agent.arun(message)
                return response.content

    except asyncio.TimeoutError:
        return (
            "⏰ The hotel search timed out. Try a more specific query or increase the timeout in the sidebar."
        )
    except Exception as exc:
        error_msg = str(exc).lower()

        if "rate limit" in error_msg:
            return "🚦 Rate limit reached. Please wait a moment and try again."
        if "authentication" in error_msg or "unauthorized" in error_msg:
            return "🔐 Authentication failed. Please recheck your Nebius API key."
        if "network" in error_msg or "connection" in error_msg:
            return "🌐 Network issue detected. Please check your connection and try again."

        return f"❌ Unexpected error: {str(exc)}"


def validate_quick_search_params(params: Dict[str, Any]) -> Tuple[bool, str]:
    location = params.get("location", "").strip()

    if not location:
        return False, "Location is required."
    if len(location) < 2:
        return False, "Location must be at least 2 characters long."

    return True, "Quick search parameters are valid."


def validate_advanced_search_params(params: Dict[str, Any]) -> Tuple[bool, str]:
    location = params.get("location", "").strip()

    if not location:
        return False, "Destination is required."
    if len(location) < 2:
        return False, "Destination must be at least 2 characters long."

    try:
        checkin = datetime.strptime(params["checkin"], "%Y-%m-%d").date()
        checkout = datetime.strptime(params["checkout"], "%Y-%m-%d").date()

        if checkin < date.today():
            return False, "Check-in date cannot be in the past."
        if checkin >= checkout:
            return False, "Check-out date must be after check-in date."
    except (KeyError, ValueError):
        return False, "Invalid check-in or check-out date."

    if params.get("adults", 1) < 1:
        return False, "At least 1 adult is required."

    return True, "Advanced search parameters are valid."


def validate_search_params(params: Dict[str, Any], search_mode: str) -> Tuple[bool, str]:
    if search_mode == "Advanced Search":
        return validate_advanced_search_params(params)
    return validate_quick_search_params(params)


st.markdown(f"<h1>{APP_TITLE}</h1>", unsafe_allow_html=True)
st.markdown(APP_SUBTITLE)

with st.sidebar:
    st.markdown("## Configuration")

    api_key = st.text_input(
        "Nebius API Key",
        type="password",
        help="Enter your Nebius API key to enable AI-powered hotel search.",
    )

    if api_key:
        os.environ["NEBIUS_API_KEY"] = api_key

    st.divider()

    st.markdown("#### 🤖 Model Settings")
    model_id = st.selectbox(
        "AI Model",
        MODEL_OPTIONS,
        help="Choose the model used to interpret hotel search queries.",
    )

    temperature = st.slider(
        "Response Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        help="Lower values are more focused. Higher values are more exploratory.",
    )

    st.divider()

    st.markdown("#### ⚙️ Search Settings")
    request_timeout = st.slider(
        "Request Timeout (seconds)",
        min_value=10,
        max_value=60,
        value=30,
    )

    max_results = st.slider(
        "Max Results per Search",
        min_value=5,
        max_value=50,
        value=20,
    )

    st.markdown("---")
    st.caption("Built by Hard Parikh")


tab1, tab2 = st.tabs(["🏨 Quick Search", "🎯 Advanced Search"])

with tab1:
    st.markdown("#### Quick Hotel Search")

    col1, col2 = st.columns([2, 1])

    with col1:
        quick_location = st.text_input(
            "📍 Location",
            value=DEFAULT_LOCATION,
            placeholder="Enter city, neighborhood, state, or region",
        )

    with col2:
        search_type = st.selectbox(
            "Search Type",
            ["Find Hotels", "Best Deals", "Luxury Hotels", "Budget Options", "Custom Query"],
        )

    quick_base_query = build_quick_query(quick_location, search_type)
    quick_query = st.text_area(
        "🗣️ Search Query",
        value=quick_base_query,
        height=100,
        placeholder="Describe the kind of stay you want...",
    )

with tab2:
    st.markdown("#### Advanced Hotel Search")

    col1, col2, col3 = st.columns(3)

    with col1:
        advanced_location = st.text_input(
            "📍 Destination",
            value=DEFAULT_LOCATION,
            help="City, neighborhood, or specific area",
        )

    with col2:
        checkin_date = st.date_input(
            "📅 Check-in",
            value=datetime.now().date(),
        )

    with col3:
        checkout_date = st.date_input(
            "📅 Check-out",
            value=(datetime.now() + timedelta(days=1)).date(),
        )

    st.markdown("#### 👥 Guests")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        adults = st.number_input("Adults", min_value=1, max_value=10, value=2)

    with col2:
        children = st.number_input("Children", min_value=0, max_value=8, value=0)

    with col3:
        infants = st.number_input("Infants", min_value=0, max_value=5, value=0)

    with col4:
        pets = st.number_input("Pets", min_value=0, max_value=5, value=0)

    col1, col2 = st.columns(2)

    with col1:
        room_type = st.selectbox(
            "🏠 Room Type",
            ["Any", "Single Room", "Double Room", "Suite", "Family Room", "Executive Room"],
        )

    with col2:
        star_rating = st.selectbox(
            "⭐ Minimum Star Rating",
            ["Any", "3+ Stars", "4+ Stars", "5 Stars Only"],
        )

    st.markdown("#### 🏊 Preferred Amenities")
    amenities = st.multiselect(
        "Choose amenities",
        AMENITY_OPTIONS,
    )

    advanced_query = build_advanced_query(
        location=advanced_location,
        checkin_date=checkin_date,
        checkout_date=checkout_date,
        adults=adults,
        children=children,
        infants=infants,
        pets=pets,
        room_type=room_type,
        star_rating=star_rating,
        amenities=amenities,
    )

    st.text_area(
        "Generated Query",
        value=advanced_query,
        height=100,
        help="This is the natural language query that will be sent to the agent.",
    )


if "active_search_tab" not in st.session_state:
    st.session_state.active_search_tab = "Quick Search"

query_to_execute = ""
search_mode = ""
search_parameters: Dict[str, Any] = {
    "timeout": request_timeout,
    "max_results": max_results,
    "model_id": model_id,
    "temperature": temperature,
}

if advanced_query.strip():
    query_to_execute = advanced_query
    search_mode = "Advanced Search"
    st.session_state.active_search_tab = search_mode
    search_parameters.update(
        {
            "search_mode": search_mode,
            "location": advanced_location,
            "checkin": checkin_date.strftime("%Y-%m-%d"),
            "checkout": checkout_date.strftime("%Y-%m-%d"),
            "adults": adults,
            "children": children,
            "infants": infants,
            "pets": pets,
            "room_type": room_type,
            "star_rating": star_rating,
            "amenities": amenities,
            "ignoreRobotsText": True,
        }
    )
elif quick_query.strip():
    query_to_execute = quick_query
    search_mode = "Quick Search"
    st.session_state.active_search_tab = search_mode
    search_parameters.update(
        {
            "search_mode": search_mode,
            "location": quick_location,
            "search_type": search_type,
            "ignoreRobotsText": True,
        }
    )
else:
    st.warning("⚠️ Enter a hotel search query to continue.")


col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    execute_search = st.button(
        "🔍 Search Hotels",
        type="primary",
        use_container_width=True,
        disabled=not query_to_execute.strip(),
    )

with col2:
    if st.button("🔄 Clear Results", use_container_width=True):
        if "search_results" in st.session_state:
            del st.session_state["search_results"]
        st.rerun()

with col3:
    export_results = st.button(
        "📊 Export Results",
        use_container_width=True,
        disabled="search_results" not in st.session_state,
    )


if execute_search:
    if not api_key:
        st.error("❌ Please enter your Nebius API key in the sidebar.")
    elif not query_to_execute.strip():
        st.error("❌ Please enter a valid search query.")
    else:
        is_valid, validation_message = validate_search_params(search_parameters, search_mode)

        if not is_valid:
            st.error(f"❌ Validation error: {validation_message}")
            st.stop()

        with st.spinner("Searching hotels and organizing recommendations..."):
            try:
                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("Initializing search...")
                progress_bar.progress(20)

                status_text.text("Connecting to hotel data sources...")
                progress_bar.progress(45)

                status_text.text("Running AI-assisted search...")
                progress_bar.progress(70)

                result = asyncio.run(run_hotel_agent(query_to_execute, search_parameters, api_key))

                status_text.text("Formatting results...")
                progress_bar.progress(100)

                st.session_state["search_results"] = {
                    "query": query_to_execute,
                    "mode": search_mode,
                    "result": result,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "parameters": search_parameters,
                }

                progress_bar.empty()
                status_text.empty()

            except Exception as exc:
                st.error(f"❌ Execution error: {str(exc)}")
                st.info("Try checking your API key, internet connection, Docker status, or simplifying the query.")


if "search_results" in st.session_state:
    st.markdown("---")
    st.markdown("### 📋 Search Results")

    results_data = st.session_state["search_results"]
    st.markdown(results_data["result"])

    if export_results:
        export_data = {
            "search_query": results_data["query"],
            "search_mode": results_data["mode"],
            "timestamp": results_data["timestamp"],
            "results": results_data["result"],
            "parameters": results_data["parameters"],
        }

        st.download_button(
            label="📁 Download Results as JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"hotel_search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )