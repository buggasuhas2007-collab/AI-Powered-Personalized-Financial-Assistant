import os
import re
import logging
from typing import TypedDict, Optional, Dict, List, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph

import db

# === CONFIG ===
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# === CONSTANTS ===
INTENT_DETECTION_NODE = "Intent Detection"
HIGH_RISK_KEYWORDS = ["liquidate", "retirement", "all my savings", "entire portfolio", "emergency fund"]


# === PYDANTIC SCHEMAS (Structured Outputs) ===
class IntentResult(BaseModel):
    intent: Literal["profile", "stock", "expense", "budget", "advice", "unknown"]
    is_high_risk: bool = Field(
        description="True if the user asks to perform irreversible, high-risk, or all-in financial actions."
    )


class ProfileExtraction(BaseModel):
    age: Optional[str] = None
    income: Optional[str] = None
    goals: Optional[str] = None
    risk_tolerance: Optional[str] = None


class ExpenseExtraction(BaseModel):
    amount: Optional[float] = Field(default=None, description="Dollar amount spent")
    category: str = Field(default="general", description="Short category like groceries, dining, transport, rent")
    description: str = Field(default="", description="Brief description of the expense")


# === STATE ===
class FinanceState(TypedDict):
    session_id: str
    user_input: str
    intent: Optional[str]
    data: Optional[dict]
    user_profile: Optional[Dict[str, str]]
    short_term_memory: Optional[Dict[str, str]]
    long_term_memory: Optional[Dict[str, str]]
    recent_messages: Optional[List[Dict[str, str]]]
    hitl_flag: Optional[bool]


# === LLM ===
llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.2,
)
fast_llm = ChatGroq(
    model=GROQ_FAST_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.0,
)
router_llm = fast_llm.with_structured_output(IntentResult).with_fallbacks(
    [llm.with_structured_output(IntentResult)]
)
main_llm = llm.with_fallbacks([fast_llm])

profile_extractor = fast_llm.with_structured_output(ProfileExtraction).with_fallbacks(
    [llm.with_structured_output(ProfileExtraction)]
)
expense_extractor = fast_llm.with_structured_output(ExpenseExtraction).with_fallbacks(
    [llm.with_structured_output(ExpenseExtraction)]
)


# === HELPER: Format recent conversation context ===
def format_history(messages: Optional[List[Dict[str, str]]]) -> str:
    if not messages:
        return "None"
    return "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in messages[-6:]])


# === INTENT DETECTION ===
async def detect_intent(state: FinanceState) -> FinanceState:
    user_input = state["user_input"]
    short_term_memory = state.get("short_term_memory") or {}
    long_term_memory = state.get("long_term_memory") or {}
    history_text = format_history(state.get("recent_messages"))

    prompt = (
        f"Classify the user's PRIMARY ACTION into one intent. Focus on what the user wants to DO, not just nouns they mention.\n\n"
        f"Intents:\n"
        f"- expense: WRITE action — user is reporting or logging a NEW spending transaction that includes an amount (e.g., 'spent 20 on food', 'add $50 groceries', 'bought coffee for 5').\n"
        f"- budget: READ action — user is asking to view, total, filter, compare, or summarize their ALREADY logged spending/expenses/budget (e.g., 'total expenses', 'how much did I spend', 'breakdown by category').\n"
        f"- profile: user is providing or asking about their personal details (age, income, goals, risk tolerance).\n"
        f"- stock: user asks for the price, quote, performance, or info about a specific company/ticker.\n"
        f"- advice: any general financial question, calculation, planning, comparison, or explanation not tied to logging a new transaction.\n"
        f"- unknown: greetings, off-topic chat, or genuinely ambiguous requests.\n\n"
        f"Rule: If a message mentions 'expense'/'spending' WITHOUT a new amount to log, prefer 'budget' or 'advice'.\n"
        f"Rule: If a message is a general question about money, investing, or math, prefer 'advice'.\n\n"
        f"Recent conversation:\n{history_text}\n"
        f"Previous intent: {short_term_memory.get('previous_intent', 'none')}\n"
        f"Long-term context: {long_term_memory.get('last_advice', 'none')}\n"
        f"User input: {user_input}"
    )

    try:
        result: IntentResult = await router_llm.ainvoke(prompt)
        intent = result.intent
        llm_high_risk = result.is_high_risk
    except Exception as e:
        logger.warning(f"Structured intent detection failed, falling back: {e}")
        intent = "unknown"
        llm_high_risk = False

    keyword_risk = any(k in user_input.lower() for k in HIGH_RISK_KEYWORDS)
    hitl_flag = llm_high_risk or keyword_risk
    short_term_memory["previous_intent"] = intent

    return {
        **state,
        "intent": intent,
        "short_term_memory": short_term_memory,
        "hitl_flag": hitl_flag,
    }


# === USER PROFILE COLLECTION (Persisted in SQLite) ===
async def collect_user_data(state: FinanceState) -> FinanceState:
    session_id = state["session_id"]
    user_input = state["user_input"]
    current_profile = db.get_profile(session_id)

    try:
        extracted: ProfileExtraction = await profile_extractor.ainvoke(
            f"Extract any profile details from: '{user_input}'. Only fill fields explicitly mentioned."
        )
        updates = extracted.model_dump()
        updated_profile = db.upsert_profile(session_id, updates)
    except Exception as e:
        logger.warning(f"Profile extraction failed: {e}")
        updated_profile = current_profile

    reply_prompt = (
        f"User said: '{user_input}'. "
        f"Updated profile: {updated_profile}. "
        f"Confirm any saved details warmly, and if any of (age, income, goals, risk_tolerance) are missing, "
        f"ask for one missing detail clearly and empathetically."
    )
    response = await main_llm.ainvoke(reply_prompt)
    message = response.content.strip()

    return {
        **state,
        "user_profile": updated_profile,
        "data": {"response": message},
    }


# === STOCK INFO (Non-blocking httpx) ===
async def get_stock_info(state: FinanceState) -> FinanceState:
    user_input = state["user_input"]
    short_term_memory = state.get("short_term_memory") or {}
    user_profile = db.get_profile(state["session_id"])

    prompt = (
        f"Extract the stock ticker symbol (e.g., 'AAPL' for Apple) from: '{user_input}'. "
        f"Return only the symbol or 'UNKNOWN'."
    )
    response = await fast_llm.ainvoke(prompt)
    stock_symbol = response.content.strip().upper()

    if not re.match(r"^[A-Z]{1,5}$", stock_symbol) or stock_symbol == "UNKNOWN":
        message = f"Sorry, I couldn't identify a valid stock symbol from '{user_input}'. Please specify a ticker (e.g., 'AAPL')."
    else:
        url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={stock_symbol}&apikey={ALPHA_VANTAGE_API_KEY}"
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()

            if "Time Series (Daily)" in data:
                latest_date = list(data["Time Series (Daily)"].keys())[0]
                close_price = data["Time Series (Daily)"][latest_date]["4. close"]
                message = f"The latest closing price for **{stock_symbol}** is **${close_price}** (as of {latest_date})."

                risk_tolerance = user_profile.get("risk_tolerance", "unknown")
                risk_response = await main_llm.ainvoke(
                    f"Provide a brief, clear 2-sentence note on {stock_symbol} for a user with {risk_tolerance} risk tolerance."
                )
                message += f"\n\n{risk_response.content.strip()}"
            elif "Note" in data and "rate limit" in data["Note"].lower():
                message = "Alpha Vantage API rate limit reached (5 calls/min on free tier). Please try again in a minute."
            else:
                message = f"No stock data found for {stock_symbol}. Please double-check the symbol."
        except httpx.HTTPError as e:
            logger.error(f"Stock fetch error for {stock_symbol}: {e}")
            message = f"Could not fetch live data for {stock_symbol} right now. Please try again shortly."

    short_term_memory["last_stock_requested"] = user_input
    return {**state, "data": {"response": message}, "short_term_memory": short_term_memory}


# === REAL EXPENSE TRACKING (SQLite) ===
async def track_expenses(state: FinanceState) -> FinanceState:
    session_id = state["session_id"]
    user_input = state["user_input"]

    try:
        expense: ExpenseExtraction = await expense_extractor.ainvoke(
            f"Extract the expense amount, category, and short description from: '{user_input}'."
        )
        if expense.amount is None or expense.amount <= 0:
            # Self-healing fallback: if user asked a question about spending, route to budget_summary
            if "?" in user_input or any(w in user_input.lower() for w in ("what", "how much", "total", "show", "summary")):
                return await budget_summary(state)
            message = "I couldn't find a valid amount in that expense. Try something like: *'Add $50 for groceries'*."
        else:
            db.add_expense(session_id, expense.category, expense.amount, expense.description)
            message = f"Saved expense: **${expense.amount:.2f}** under **{expense.category}**" + (
                f" ({expense.description})." if expense.description else "."
            )
    except Exception as e:
        logger.error(f"Expense extraction failed: {e}")
        message = "Sorry, I had trouble logging that expense. Try: *'Add $50 for groceries'*."

    return {**state, "data": {"response": message}}


# === REAL BUDGET SUMMARY (SQLite Aggregation) ===
async def budget_summary(state: FinanceState) -> FinanceState:
    session_id = state["session_id"]
    summary = db.get_budget_summary(session_id)
    user_profile = db.get_profile(state["session_id"])

    if not summary["categories"]:
        message = "You haven't logged any expenses yet! Try saying *'Add $50 for groceries'* to start tracking."
    else:
        prompt = (
            f"Summarize this real spending data warmly and clearly:\n"
            f"Total spent: ${summary['total_spent']:.2f}\n"
            f"By category: {summary['categories']}\n"
            f"User profile: {user_profile}"
        )
        response = await main_llm.ainvoke(prompt)
        message = response.content.strip()

    return {**state, "data": {"response": message}}


# === PERSONALIZED ADVICE ===
async def provide_advice(state: FinanceState) -> FinanceState:
    user_input = state["user_input"]
    user_profile = db.get_profile(state["session_id"])
    long_term_memory = state.get("long_term_memory") or {}
    history_text = format_history(state.get("recent_messages"))

    prompt = (
        f"Provide personalized, empathetic financial advice in clear, jargon-free language.\n"
        f"Recent conversation:\n{history_text}\n"
        f"User profile: {user_profile}\n"
        f"Previous advice: {long_term_memory.get('last_advice', 'none')}\n"
        f"Question: {user_input}"
    )
    response = await main_llm.ainvoke(prompt)
    message = response.content.strip()

    long_term_memory["last_advice"] = message
    return {**state, "data": {"response": message}, "long_term_memory": long_term_memory}


# === HUMAN-IN-THE-LOOP ===
async def human_in_the_loop(state: FinanceState) -> FinanceState:
    user_input = state["user_input"]
    message = (
        f"The query **'{user_input}'** has been flagged as high-risk. "
        f"Flagged for human financial advisor review: please confirm whether you'd like to proceed "
        f"using the review banner below, or consult a licensed financial advisor."
    )
    return {**state, "data": {"response": message}}


# === FALLBACK ===
async def fallback(state: FinanceState) -> FinanceState:
    user_input = state["user_input"]
    history_text = format_history(state.get("recent_messages"))
    prompt = (
        f"You are FinAdvise, a helpful personal finance assistant. "
        f"You can log expenses, summarize budgets, look up live stock prices, track user profiles, and give financial advice.\n"
        f"Recent conversation:\n{history_text}\n"
        f"User said: '{user_input}'\n"
        f"Respond naturally, concisely, and helpfully. If it's a greeting or unclear request, answer warmly and suggest 1–2 things you can help with."
    )
    response = await main_llm.ainvoke(prompt)
    return {**state, "data": {"response": response.content.strip()}}


# === BUILD GRAPH ===
def get_next_node(state: FinanceState) -> str:
    if state.get("hitl_flag", False):
        return "human_in_the_loop"
    valid_intents = ["profile", "stock", "expense", "budget", "advice"]
    return state["intent"] if state["intent"] in valid_intents else "fallback"


builder = StateGraph(FinanceState)
builder.add_node(INTENT_DETECTION_NODE, detect_intent)
builder.add_node("Collect User Data", collect_user_data)
builder.add_node("Stock Info", get_stock_info)
builder.add_node("Expense Tracker", track_expenses)
builder.add_node("Budget Summary", budget_summary)
builder.add_node("Provide Advice", provide_advice)
builder.add_node("Human in the Loop", human_in_the_loop)
builder.add_node("Fallback", fallback)
builder.set_entry_point(INTENT_DETECTION_NODE)

builder.add_conditional_edges(
    INTENT_DETECTION_NODE,
    get_next_node,
    {
        "profile": "Collect User Data",
        "stock": "Stock Info",
        "expense": "Expense Tracker",
        "budget": "Budget Summary",
        "advice": "Provide Advice",
        "human_in_the_loop": "Human in the Loop",
        "fallback": "Fallback",
    },
)
finance_bot = builder.compile()