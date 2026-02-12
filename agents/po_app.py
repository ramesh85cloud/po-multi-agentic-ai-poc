
from __future__ import annotations
import os
import urllib.parse
from typing import Dict, Optional
from uuid import uuid4
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI
from azure.core.exceptions import ResourceNotFoundError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi import HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
import uvicorn
from langfuse import observe

# LangGraph (agentic tool-calling)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, MessagesState

# LangChain
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage
from langchain.chat_models import init_chat_model

# Azure OpenAI (embeddings & chat for refine tool)
from openai import AzureOpenAI

# Helpers
from helper.currency_helper import _extract_price_currency
from helper.po_blobstorage import generate_po_pdf, _get_blob_service_client, _abs_pdf_url
from helper.po_helpers import (
    _insert_purchase_order,
    _normalize_product,
    interrupt_text,
    _last_assistant_text,
    validate_generated_sql,
)

# ------------------------- ENV / CLIENTS -------------------------
load_dotenv(find_dotenv(), override=True)

# DB
DB_DATABASE = os.getenv("DB_DATABASE")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DRIVER_PATH = "/opt/homebrew/opt/msodbcsql18/lib/libmsodbcsql.18.dylib"
PO_BLOB_CONTAINER = os.getenv("BLOB_CONTAINER")


ODBC_STR = (
    "Driver={{{driver_path}}};".format(driver_path=DRIVER_PATH) +
    f"Server=tcp:agntdev001.database.windows.net,1433;"
    f"Database={DB_DATABASE};"
    f"Uid={DB_USER};"
    f"Pwd={DB_PASSWORD};"
    "Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
)


# Azure Search + Azure OpenAI
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
AZURE_SEARCH_INDEX = os.getenv("INDEX_NAME") or "po-policy-index"

AOAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AOAI_KEY = os.getenv("AZURE_OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_ENGINE") or "text-embedding-ada-002"
# Chat LLM (tool-calling)
AZURE_CHAT_DEPLOYMENT = os.getenv("DEPLOYMENT_NAME") or "gpt-4o-mini"
llm = init_chat_model("azure_openai:gpt-4o-mini", azure_deployment=AZURE_CHAT_DEPLOYMENT)

# Tavily
TAVILY_ENDPOINT = "https://api.tavily.com/search"
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Timezone for “today”
LOCAL_TZ = ZoneInfo(os.getenv("LOCAL_TZ", "Europe/London"))

if not (AOAI_ENDPOINT and AOAI_KEY and AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_KEY):
    raise ValueError("Missing Azure env vars (OPENAI endpoint/key or SEARCH endpoint/key).")

# Single AOAI client (embeddings + refine-query chat)
aoai_client = AzureOpenAI(
    api_key=AOAI_KEY,
    azure_endpoint=AOAI_ENDPOINT,
    api_version="2024-05-01-preview"
)


# ------------------------- DB Connection -------------------------
_engine = None
@observe
def _get_engine():
    global _engine
    if _engine is not None:
        return _engine
    db_url = "mssql+pyodbc:///?odbc_connect=" + urllib.parse.quote_plus(ODBC_STR)
    _engine = create_engine(db_url, pool_pre_ping=True, pool_recycle=1800)
    return _engine



# ----------------------------- TOOLS -----------------------------

@observe
def generate_sql_query(
    intent: str,
    table_schema: Optional[str] = None,
    filters: Optional[Dict] = None
) -> Dict:
    """
    Generate SQL query based on natural language intent.
    
    Args:
        intent: Natural language description (e.g., "check stock for laptops")
        table_schema: Optional schema info to help LLM understand tables
        filters: Optional filters like date ranges, product names
    
    Returns: {"sql": str, "explanation": str}
    """
    
    # Define your database schema for context
    schema_context = table_schema or """
    Tables available:
    - procurement.Inventory (Product, Available, UnitPrice)
    - procurement.PurchaseOrders (PoNumber, Product, Quantity, UnitPrice, 
      VendorName, VendorUrl, CreatedAt)
    """
    
    prompt = f"""You are a SQL expert. Generate a safe, read-only SQL query for Azure SQL Database.

Database Schema:
{schema_context}

User Intent: {intent}
Filters: {filters or 'None'}

Requirements:
- Use parameterized queries (use :param_name for parameters)
- Only SELECT queries (no INSERT/UPDATE/DELETE)
- Handle UPPER() for case-insensitive matching
- Use LIKE for partial matches
- Include proper WHERE clauses for date filtering
- Return TOP N results when appropriate

Generate the SQL query:"""

    try:
        resp = aoai_client.chat.completions.create(
            model=AZURE_CHAT_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "You are a SQL expert. Generate only the SQL query without explanations or markdown formatting."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=300,
        )
        sql = (resp.choices[0].message.content or "").strip()
        
        # Remove markdown code blocks if present
        sql = sql.replace("```sql", "").replace("```", "").strip()
        
        return {"sql": sql, "explanation": f"Generated SQL for: {intent}"}
    except Exception as e:
        return {"error": f"SQL generation failed: {e}", "sql": None}

# ---------- Refine Query tool ----------
@tool
@observe
def refine_query(text: str) -> Dict:
    """
    Normalize a noisy user query into a clear, intent-focused form.
    Returns: {"refined": str}
    """
    try:
        prompt = f"""
You are a smart assistant that refines casual or vague user queries into clear, structured intent statements.
Rephrase the input for clarity and remove filler words.

Original Query: "{(text or '').strip()}"
Refined Intent:
""".strip()

        resp = aoai_client.chat.completions.create(
            model=AZURE_CHAT_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "You are a query refiner that restructures raw user questions into clean, intent-focused queries."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=60,
        )
        content = (resp.choices[0].message.content or "").strip()
        refined = content if content else "No refined query generated."
        return {"refined": refined}
    except Exception as e:
        fallback = (text or "").strip()
        print(f"[refine_query] ⚠️ error: {e}; fallback='{fallback}'")
        return {"refined": fallback or "purchase order request"}


# ---------- Policy lookup ----------
@tool
@observe
def policy_lookup(query: str) -> str:
    """policy guidelines/rules/restrictions; returns policy_summary."""
    emb = aoai_client.embeddings.create(model=EMBEDDING_MODEL, input=query)
    query_vector = emb.data[0].embedding
    url = f"{AZURE_SEARCH_ENDPOINT}/indexes/{AZURE_SEARCH_INDEX}/docs/search?api-version=2024-07-01"
    headers = {"Content-Type": "application/json", "api-key": AZURE_SEARCH_KEY}
    payload = {
        "vectorQueries": [{"kind":"vector","vector":query_vector,"fields":"contentVector","k":5}],
        "select": "title,content"
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        if resp.status_code != 200:
            return f"Policy lookup error: {resp.text}"
        data = resp.json()
    except Exception as e:
        return f"Policy lookup error: {e}"
    policy_summary = []
    for doc in data.get("value", []):
        policy_summary.append(f"- {doc.get('title','')}: {doc.get('content','')}")
    return "\n".join(policy_summary) if policy_summary else "No relevant policy found."


# ---------- Inventory check ----------
@tool
@observe
def check_availability(product: str) -> Dict:
    """Return availability + unit price from procurement.Inventory."""

      # Generate SQL using LLM
    intent = f"Find product availability and unit price for product: {product}"
    sql_result = generate_sql_query(
        intent=intent,
        filters={"product": product}
    )
    print(f"[check_availability] SQL result: {sql_result}")
    eng = _get_engine()
    if "error" in sql_result or not sql_result.get("sql"):
        # Fallback to original hardcoded query
        return {"error": "SQL execution failed"}
    
    norm = _normalize_product(product)
    if sql_result.get("sql") and validate_generated_sql(sql_result["sql"]):
        try:
            with eng.connect() as conn:
                # Execute LLM-generated SQL
                generated_sql = sql_result["sql"]
                print(f"[check_availability] SQL: {generated_sql}")
            
                # Security: Validate SQL is SELECT only
                if not generated_sql.upper().strip().startswith("SELECT"):
                    raise ValueError("Generated query is not a SELECT statement")
            
                row = conn.execute(text(generated_sql), {"p": norm}).first()
            
                if row:
                    return {
                        "product": row.Product,
                        "available": int(row.Available),
                        "unit_price": float(row.UnitPrice)
                    }
                return {"product": norm, "available": 0, "unit_price": 0.0}
            
        except Exception as e:
            print(f"[check_availability] SQL generation error: {e}")
            # Fallback to original implementation
            return sql_result.get("error", {"error": f"SQL execution failed: {e}"})
    
    # Default return to ensure all code paths return a value
    return {"error": "Unexpected error occurred", "product": product, "available": 0, "unit_price": 0.0}


# ---------- Web product search ----------
TRUSTED_VENDOR_DOMAINS = {
    "store.apple.com", "www.apple.com", "www.lenovo.com", "store.lenovo.com",
    "www.dell.com", "www.hp.com", "www.currys.co.uk", "www.box.co.uk",
    "www.scan.co.uk", "www.amazon.co.uk"  
}

@tool
@observe
def search_products(product: str, filters: Optional[Dict] = None) -> Dict:
    """Search web for price to approve/order/create PO using product in the trusted Retailer, officail web sites for accurate price. Returns {candidates[], unit_price_hint, vendor_name, vendor_url}."""
    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if not api_key:
        return {"error": "TAVILY_API_KEY missing/invalid", "candidates": [], "unit_price_hint": None, "vendor_name": None, "vendor_url": None}

    filters = filters or {}
    currency = (filters.get("currency") or "GBP").upper()
    max_results = int(filters.get("max_results") or 8)
    include_domains = sorted(TRUSTED_VENDOR_DOMAINS)

    TAVILY_ENDPOINT = "https://api.tavily.com/search"
    headers = {"Content-Type":"application/json","Accept":"application/json","Authorization":f"Bearer {api_key}"}
    payload = {
        "query": product, "search_depth": "advanced",
        "max_results": max(1, min(max_results, 10)),
        "include_answer": False, "include_images": False, "topic": "general",
        "include_domains": include_domains
    }

    try:
        session = requests.Session(); session.trust_env = False
        resp = session.post(TAVILY_ENDPOINT, headers=headers, json=payload, timeout=30)
        if resp.status_code != 200:
            return {"error": f"Tavily error {resp.status_code}: {resp.text}", "candidates": [], "unit_price_hint": None, "vendor_name": None, "vendor_url": None}
        data = resp.json()
    except Exception as e:
        return {"error": f"Tavily request failed: {e}", "candidates": [], "unit_price_hint": None, "vendor_name": None, "vendor_url": None}

    results = data.get("results", []) or []
    candidates = []
    best = None
    for r in results:
        url = r.get("url","") or ""
        title = r.get("title","") or ""
        content = r.get("content","") or ""
        domain = urllib.parse.urlparse(url).netloc
        price, cur = _extract_price_currency(f"{title} {content}", currency_hint=currency)
        cand = {"title": title[:200], "vendor": domain, "price": price, "currency": cur or currency, "url": url, "source": "tavily"}
        candidates.append(cand)
        if isinstance(price, (int, float)) and best is None:
            best = cand

    priced = [c for c in candidates if isinstance(c.get("price"), (int,float))]
    priced.sort(key=lambda x: x["price"])
    if priced:
        best = priced[0]
    
    
    return {
        "query": product,
        "candidates": (priced if priced else candidates)[:max_results],
        "unit_price_hint": (best.get("price") if best else None),
        "vendor_name": (best.get("vendor") if best else None),
        "vendor_url": (best.get("url") if best else None),
    }


# ---------- PO activity summary ----------
@tool
@observe
def po_activity_summary(date_str: Optional[str] = None) -> Dict:
    """Summarize Purchase Orders using LLM-generated SQL."""
    
    # Parse dates (keep your existing date logic)
    try:
        if date_str:
            y, m, d = map(int, date_str.split("-"))
            start_local = datetime(y, m, d, 0, 0, 0, tzinfo=LOCAL_TZ)
        else:
            now_local = datetime.now(LOCAL_TZ)
            start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end_local = start_local + timedelta(days=1)
    except Exception:
        now_local = datetime.now(LOCAL_TZ)
        start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end_local = start_local + timedelta(days=1)
    
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)
    
    # Generate SQL using LLM
    intent = f"Get all purchase orders between {start_utc} and {end_utc}"
    sql_result = generate_sql_query(
        intent=intent,
        filters={"start_date": str(start_utc), "end_date": str(end_utc)}
    )
    
    if "error" in sql_result or not sql_result.get("sql"):
        return {"error": "SQL execution failed", "details": sql_result.get("error")}
    
    eng = _get_engine()
    rows = []
    
    try:
        with eng.connect() as conn:
            generated_sql = sql_result["sql"]
            print(f"[po_activity_summary] SQL: {generated_sql}")
            
            # Validate SELECT only
            if not generated_sql.upper().strip().startswith("SELECT"):
                raise ValueError("Not a SELECT statement")
            
            res = conn.execute(
                text(generated_sql),
                {"start_date": start_utc, "end_date": end_utc}
            ).fetchall()
            
            # Process results (keep your existing processing logic)
            for r in res:
                rows.append({
                    "po": r.PoNumber,
                    "product": r.Product,
                    "qty": int(r.Quantity),
                    "unit": float(r.UnitPrice),
                    "total": float(r.Quantity) * float(r.UnitPrice),
                    "vendor": getattr(r, "VendorName", None),
                    "url": getattr(r, "VendorUrl", None),
                    "ts": str(getattr(r, "CreatedAt", "")),
                }) 
                
    except Exception as e:
        print(f"[po_activity_summary] SQL error: {e}")
        return sql_result.get("error", {"error": f"SQL execution failed: {e}"})
    
    # Calculate aggregates (keep your existing logic)
    total_orders = len(rows)
    total_units = sum(r["qty"] for r in rows)
    total_spend = sum(r["total"] for r in rows)

    top_map: Dict[str, Dict[str, float]] = {}
    for r in rows:
        p = r["product"]
        t = top_map.setdefault(p, {"qty": 0, "spend": 0.0})
        t["qty"] += r["qty"]
        t["spend"] += r["total"]
    top_items = sorted(
        [{"product": k, "qty": int(v["qty"]), "spend": float(v["spend"])} for k, v in top_map.items()],
        key=lambda x: (x["qty"], x["spend"]), reverse=True
    )[:5]

    result = {
        "date": start_local.date().isoformat(),
        "total_orders": total_orders,
        "total_units": total_units,
        "total_spend": round(total_spend, 2),
        "top_items": top_items,
        "orders": rows,
    }
    if total_orders == 0:
        result["note"] = f"No orders found and last table error: {sql_result.get('error','N/A')}"
    return result


# ---------- PO approval (HITL) ----------
@tool
@observe
def purchaseorder_approval(
    product: str,
    quantity: int,
    policy_summary: Optional[str] = None,
    unit_price_hint: Optional[float] = 100,
    vendor_name: Optional[str] = None,
    vendor_url: Optional[str] = None
) -> Dict:
    
    """Apporve and create a PO for the given product and quantity."""

    eng = _get_engine()
    norm = _normalize_product(product)
    vendor_name = (vendor_name or "N/A")[:200]
    vendor_url = vendor_url or "N/A"
    policy_summary = policy_summary or "Spending thresholds: Orders up to £500 total is auto-approved. Orders above £5,000 require finance Team approval and cannot be auto-approved"

    with eng.connect() as conn:
        row = conn.execute(
            text("SELECT Product, Available, UnitPrice FROM procurement.Inventory WHERE UPPER(Product)=:p"),
            {"p": norm}
        ).first()

        if not row:
            if unit_price_hint is None:
                price_input = interrupt(f"'{product}' is not in inventory.\nPlease provide a unit price (number only)?")
                unit_price = float(str(price_input).strip())
            else:
                unit_price = float(unit_price_hint)


            Product = norm; 
            total = unit_price * quantity
            available = 0

            if total <= 500:
                approve = "yes"
            elif total <= 5000 and quantity <= 50:
                approve = interrupt(
                    f"Approve buying {quantity} {Product} (stock: {available}) and Proposed Price is £{unit_price:.2f} each "
                    f"(total £{total:.2f})? (Yes/No)\n\nPolicy Summary:\n{policy_summary}"
                )
            else:
                return {"message": f"Order total/units £{total:.2f} and {quantity}  and Proposed Price is £{unit_price:.2f}  exceeds limit and requires finance approval.", "__end__": True}
            
            if str(approve).strip().lower() != "yes":
                return {"message": "Buying declined.", "__end__": True}
            
            # insert inventory + PO
            conn.execute(
                text("INSERT INTO procurement.Inventory (Product, Available, UnitPrice) VALUES (:Product, :available, :unit_price)"),
                {"Product": norm, "available": quantity, "unit_price": unit_price}
            ); conn.commit()
            
            po_number, _ = _insert_purchase_order(
                eng, Product=Product, quantity=quantity, unit_price=unit_price,
                vendor_name=vendor_name, vendor_url=vendor_url
            )

            pdf_info = generate_po_pdf(
                po_id=po_number,
                Product=Product,
                quantity=quantity,
                unit_price=unit_price,
                total_price=total,
                vendor_name=vendor_name,
                vendor_url=vendor_url,
                )
            
            pdf_url = pdf_info["api_url"]     
            p_url = _abs_pdf_url(pdf_url) 
            #return {"message": f"Order placed and inventory seeded. PO Number: {po_number}", "__end__": True}
            return {"message": f"Order placed, inventory seeded. PO generated. PO Number: {po_number}","View PDF": p_url ,"__end__": True}


        # in inventory
        Product, available, unit_price = row.Product, int(row.Available), float(row.UnitPrice)
        total = unit_price * quantity

        if total <= 500:
            approve = "yes"
        elif total <= 5000 and quantity <= 50:
            approve = interrupt(
                f"Approve buying {quantity} {Product} (stock: {available}) at £{unit_price:.2f} each "
                f"(total £{total:.2f})? (Yes/No)\n\nPolicy Summary:\n{policy_summary}"
            )
        else:
            return {"message": f"Order total/units £{total:.2f} and {quantity} exceeds limit and requires finance approval.", "__end__": True}

        if str(approve).strip().lower() != "yes":
            return {"message": "Buying declined.", "__end__": True}

        po_number, _ = _insert_purchase_order(
            eng, Product=Product, quantity=quantity, unit_price=unit_price,
            vendor_name=vendor_name, vendor_url=vendor_url
        )

        pdf_info = generate_po_pdf(
                po_id=po_number,
                Product=Product,
                quantity=quantity,
                unit_price=unit_price,
                total_price=total,
                vendor_name=vendor_name,
                vendor_url=vendor_url,
                )

       
        with eng.connect() as conn2:
            conn2.execute(text("UPDATE procurement.Inventory SET Available = Available + :qty WHERE UPPER(Product) = :Product"),
                          {"qty": quantity, "Product": Product.upper()})
            conn2.commit()
         
 
        pdf_url = pdf_info["api_url"]
        p_url = _abs_pdf_url(pdf_url) 
        #return {"message": f"Order placed, inventory updated, and PO generated. PO: {po_number}", "__end__": True}
        return {"message": f"Order placed, inventory updated, and PO generated. PO Number: {po_number}", "View/Download PDF": p_url,"__end__": True}


# ---------------------- AGENTIC TOOL-CALLING GRAPH ----------------------
# Register tools (refine_query first so the LLM tends to call it early)
TOOLS = [refine_query, policy_lookup, check_availability, search_products, po_activity_summary, purchaseorder_approval]

AGENTIC_SYSTEM= (
    "You are a procurement assistant. Use tools to stay factual.\n"
    "Workflow guidance:\n"
    "1) For unclear queries, call refine_query(text) first.\n"
    "2) For policy/rules, call policy_lookup.\n"
    "3) For stock/price checks, call check_availability (now uses dynamic SQL).\n"
    "4) For complex inventory queries, use generate_sql_query for custom searches.\n"
    "5) For PO summaries, call po_activity_summary (now uses dynamic SQL).\n"
    "6) Use purchaseorder_approval for creating POs.\n"
    "The system now dynamically generates SQL, allowing more flexible queries."
)

@observe
def agent_node(state: MessagesState) -> dict:
    msgs = state.get("messages", [])
    #ßprint("[agent_node] Invoking LLM with messages:", msgs)
    ai = llm.bind_tools(TOOLS).invoke(msgs)
    print("[agent_node] tool_calls:", getattr(ai, "tool_calls", None))
    return {"messages": [ai]}   # append assistant message

tool_node = ToolNode(TOOLS)

@observe
def msg_router(state: MessagesState) -> str:
    msgs = state.get("messages", [])
    if msgs:
        last = msgs[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        if isinstance(last, dict) and last.get("tool_calls"):
            return "tools"
    return "finalize"

def finalize_node(state: MessagesState) -> MessagesState:
    return state

# Build graph
po_agent_wf = StateGraph(MessagesState)
po_agent_wf.add_node("agent", agent_node)
po_agent_wf.add_node("tools", tool_node)
po_agent_wf.add_node("finalize", finalize_node)
po_agent_wf.set_entry_point("agent")
po_agent_wf.add_conditional_edges("agent", msg_router, {
    "tools": "tools",
    "finalize": "finalize",
})

po_agent_wf.add_edge("tools", "agent")
agent_memory = MemorySaver()
agent_graph = po_agent_wf.compile(checkpointer=agent_memory)



# ----------------------------- FASTAPI -----------------------------

app = FastAPI(title="PO_Agent_API", version="3.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class ChatRequest(BaseModel):
  Question: Optional[str] = Field(None)
  decision: Optional[str] = Field(None)
  conversation_id: Optional[str] = Field(None)

@observe
@app.post("/agnt/chat")
def agnt_agent(req: ChatRequest):
    thread_id = req.conversation_id or f"agent_thread:{uuid4()}"
    config = RunnableConfig(configurable={"thread_id": thread_id})

    # Resume HITL interrupts (e.g., approvals / manual price)
    if req.decision:
        state = agent_graph.invoke(Command(resume=str(req.decision).strip().lower()), config=config)
        return JSONResponse({"status":"DONE","thread_id":thread_id,"message":_last_assistant_text(state.get("messages", []))})

    question = (req.Question or "").strip()
    if not question:
        return JSONResponse({"status":"ERROR","error":"Question is required"}, status_code=400)

    # Initial messages
    msgs = [{"role": "user", "content": question}]
    if not req.conversation_id:
        msgs = [{"role": "system", "content": AGENTIC_SYSTEM}] + msgs

    # Run agentic loop
    state = agent_graph.invoke({"messages": msgs}, config=config)  # type: ignore

    if "__interrupt__" in state:
        prompt = interrupt_text(state["__interrupt__"])
        return JSONResponse({"status":"APPROVAL_REQUIRED", "thread_id": thread_id, "prompt": prompt})

    return JSONResponse({"status":"DONE","thread_id":thread_id,"message":_last_assistant_text(state.get("messages", []))})

@observe
@app.get("/po/{po_id}/pdf")
def download_po_pdf(po_id: str, download: bool = False):
    """
    Stream the PO document from Azure Blob Storage.
    Tries PDF first, then TXT fallback if PDF doesn't exist.
    Use ?download=true to force 'attachment' download; otherwise renders inline.
    """
    svc = _get_blob_service_client()
    container = svc.get_container_client(PO_BLOB_CONTAINER) # type: ignore
    print(f"Fetching PO document for id '{po_id}' from blob container '{PO_BLOB_CONTAINER}'")

    # Our generate_po_pdf stores as: purchaseorders/PO_<po_id>/PO_<po_id>.pdf (or .txt)
    candidates = [
        (f"{po_id}/{po_id}.pdf", "application/pdf"),
        (f"{po_id}/{po_id}.txt", "text/plain; charset=utf-8"),
    ]

    last_err = None
    for blob_name, default_type in candidates:
        try:
            bc = container.get_blob_client(blob_name)
            props = bc.get_blob_properties()  # will raise if not found
            content_type = (props.content_settings.content_type or default_type)
            # Stream the blob in chunks to the client
            downloader = bc.download_blob()
            filename = blob_name.split("/")[-1]
            disp = "attachment" if download else "inline"
            headers = {
                "Content-Disposition": f'{disp}; filename="{filename}"'
            }
            return StreamingResponse(downloader.chunks(), media_type=content_type, headers=headers)
        except ResourceNotFoundError as e:
            last_err = e
            continue
        except Exception as e:
            # Any other unexpected error
            raise HTTPException(status_code=500, detail=f"Error streaming blob: {e}")

    # If neither PDF nor TXT was found
    raise HTTPException(status_code=404, detail=f"PO document not found for id '{po_id}'.")


if __name__ == "__main__":
    uvicorn.run("po_app:app", host="0.0.0.0", port=8000, reload=True)
