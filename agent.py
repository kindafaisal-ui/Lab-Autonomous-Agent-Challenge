"""
Lead Qualification Agent - Minimal Prototype
=============================================
Demonstrates the core architecture:
  Lead Input → RAG Knowledge Retrieval → LangGraph Workflow → Decision → Output

HOW TO RUN:
    pip install langchain langgraph langchain-openai chromadb
    export OPENAI_API_KEY=your_key_here
    python agent.py

ARCHITECTURE:
    Node 1: retrieve_context   → RAG: fetch agency knowledge relevant to the lead
    Node 2: ask_questions      → Generate qualification questions (simulated answered)
    Node 3: make_decision      → Qualify or disqualify with reasoning
"""

import os
from typing import TypedDict, Annotated
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END


# ─────────────────────────────────────────────
# 1. AGENCY KNOWLEDGE BASE (RAG Documents)
# ─────────────────────────────────────────────
# In production this would be loaded from real agency PDFs/docs.
# For the prototype we define it inline.

AGENCY_KNOWLEDGE = [
    """
    AGENCY: BrightSpark Marketing & Consulting
    SERVICES: Brand strategy, digital marketing campaigns, SEO, paid media (Google/Meta),
    content marketing, marketing audits, and go-to-market consulting.
    PRICING: Projects start at $5,000/month for retainer engagements.
    One-off projects start at $3,000.
    """,
    """
    IDEAL CLIENT PROFILE (ICP):
    - B2B companies in tech, SaaS, or professional services
    - Annual revenue of $1M or above
    - Has an internal team but lacks dedicated marketing leadership
    - Looking for strategic guidance, not just execution
    - Decision maker is CEO, CMO, or VP of Marketing
    - Ready to invest $5,000+ per month in marketing
    """,
    """
    DISQUALIFICATION CRITERIA:
    - B2C e-commerce companies (not our specialty)
    - Startups with less than $500K annual revenue (cannot afford our fees)
    - Companies only looking for one-time logo/design work
    - Leads who want to pay less than $2,000/month
    - Companies already working with a full-service agency they are happy with
    """,
    """
    QUALIFICATION QUESTIONS WE ASK:
    1. What is your company's annual revenue range?
    2. What industry are you in?
    3. What marketing challenges are you facing right now?
    4. Do you have an internal marketing team?
    5. What is your monthly marketing budget?
    6. What is your timeline to get started?
    7. Who will be the primary decision-maker for this engagement?
    """,
]


# ─────────────────────────────────────────────
# 2. AGENT STATE
# ─────────────────────────────────────────────
# This is the "memory" that flows through every node in the LangGraph workflow.
# Each node reads from and writes to this shared state.

class AgentState(TypedDict):
    lead_info: dict           # Raw data from the website form
    retrieved_context: str    # RAG output: relevant agency knowledge
    questions_asked: list     # Follow-up questions generated
    lead_answers: dict        # Lead's answers to follow-up questions
    decision: str             # "QUALIFIED" or "DISQUALIFIED"
    reasoning: str            # Agent's explanation of its decision
    summary: str              # Final summary for Slack notification


# ─────────────────────────────────────────────
# 3. VECTOR DATABASE SETUP (RAG)
# ─────────────────────────────────────────────

def build_knowledge_base():
    """Load agency documents into ChromaDB vector store."""
    print("\n📚 Building agency knowledge base...")

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = []
    for text in AGENCY_KNOWLEDGE:
        chunks = splitter.create_documents([text.strip()])
        docs.extend(chunks)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="agency_knowledge"
    )

    print(f"   ✅ Loaded {len(docs)} knowledge chunks into vector DB")
    return vectorstore


# ─────────────────────────────────────────────
# 4. LANGGRAPH NODES
# ─────────────────────────────────────────────

def retrieve_context(state: AgentState, vectorstore) -> AgentState:
    """
    NODE 1: RAG Retrieval
    Query the vector DB for agency knowledge relevant to this lead.
    This grounds the LLM in real agency data instead of making things up.
    """
    print("\n🔍 Node 1: Retrieving relevant agency knowledge (RAG)...")

    lead = state["lead_info"]
    query = f"""
    Lead from {lead.get('industry', 'unknown industry')}.
    Company size: {lead.get('company_size', 'unknown')}.
    Message: {lead.get('message', '')}
    """

    results = vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in results])

    print(f"   ✅ Retrieved {len(results)} relevant knowledge chunks")
    return {**state, "retrieved_context": context}


def generate_and_answer_questions(state: AgentState, llm) -> AgentState:
    """
    NODE 2: Question Generation
    Generate tailored qualifying questions based on the lead's initial info.
    In production: these questions are emailed to the lead and answers collected.
    In prototype: we simulate realistic answers for demonstration.
    """
    print("\n❓ Node 2: Generating qualification questions...")

    lead = state["lead_info"]

    prompt = f"""
You are a sales qualification assistant for a marketing agency.

Agency Knowledge:
{state['retrieved_context']}

A new lead submitted this form:
- Name: {lead.get('name')}
- Company: {lead.get('company')}
- Industry: {lead.get('industry')}
- Message: {lead.get('message')}

Generate exactly 4 concise qualifying questions to ask this lead.
Return ONLY a numbered list, nothing else.
"""

    response = llm.invoke(prompt)
    questions = [
        line.strip()
        for line in response.content.strip().split("\n")
        if line.strip() and line[0].isdigit()
    ]

    print(f"   ✅ Generated {len(questions)} qualifying questions")
    for q in questions:
        print(f"      {q}")

    # Simulate realistic lead answers (in production, these come via email)
    simulated_answers = {
        questions[0] if len(questions) > 0 else "Q1": lead.get("sim_answer_1", "We generate about $3M annually."),
        questions[1] if len(questions) > 1 else "Q2": lead.get("sim_answer_2", "We have one junior marketer but no strategy leadership."),
        questions[2] if len(questions) > 2 else "Q3": lead.get("sim_answer_3", "Our budget is $6,000-8,000 per month."),
        questions[3] if len(questions) > 3 else "Q4": lead.get("sim_answer_4", "We want to start within 30 days."),
    }

    print("\n   📨 Simulated lead answers received:")
    for q, a in simulated_answers.items():
        print(f"      Q: {q}")
        print(f"      A: {a}\n")

    return {**state, "questions_asked": questions, "lead_answers": simulated_answers}


def make_qualification_decision(state: AgentState, llm) -> AgentState:
    """
    NODE 3: Decision Making
    Use the RAG context + lead answers to make a final qualify/disqualify decision.
    The agent must explain its reasoning — this is shown in the Slack notification.
    """
    print("\n🧠 Node 3: Making qualification decision...")

    qa_pairs = "\n".join([f"Q: {q}\nA: {a}" for q, a in state["lead_answers"].items()])
    lead = state["lead_info"]

    prompt = f"""
You are a senior sales qualification specialist for a marketing agency.

Agency Knowledge (ICP, pricing, disqualification criteria):
{state['retrieved_context']}

Lead Information:
- Name: {lead.get('name')}
- Company: {lead.get('company')}
- Industry: {lead.get('industry')}

Qualifying Q&A:
{qa_pairs}

Based strictly on the agency's ICP and criteria above, make a decision.

Respond in EXACTLY this format:
DECISION: QUALIFIED or DISQUALIFIED
REASONING: [2-3 sentences explaining why, referencing specific ICP criteria]
NEXT_STEP: [One specific recommended action for the sales team]
"""

    response = llm.invoke(prompt)
    content = response.content.strip()

    # Parse structured response
    lines = {
        line.split(":")[0].strip(): ":".join(line.split(":")[1:]).strip()
        for line in content.split("\n")
        if ":" in line
    }

    decision = lines.get("DECISION", "DISQUALIFIED").upper()
    reasoning = lines.get("REASONING", content)
    next_step = lines.get("NEXT_STEP", "Review manually.")

    # Build Slack-style summary
    emoji = "✅" if "QUALIFIED" in decision else "❌"
    summary = f"""
{emoji} LEAD QUALIFICATION RESULT {emoji}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
👤 Lead:     {lead.get('name')} @ {lead.get('company')}
🏭 Industry: {lead.get('industry')}
📋 Decision: {decision}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💬 Reasoning:
{reasoning}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
👉 Next Step: {next_step}
"""

    print(f"   ✅ Decision made: {decision}")
    return {**state, "decision": decision, "reasoning": reasoning, "summary": summary}


# ─────────────────────────────────────────────
# 5. BUILD THE LANGGRAPH WORKFLOW
# ─────────────────────────────────────────────

def build_agent(vectorstore, llm):
    """
    Wire the 3 nodes into a LangGraph state machine.

    Flow:
        retrieve_context → generate_and_answer_questions → make_decision → END
    """

    # Wrap nodes so they only take `state` as argument (LangGraph requirement)
    def node_retrieve(state):
        return retrieve_context(state, vectorstore)

    def node_questions(state):
        return generate_and_answer_questions(state, llm)

    def node_decide(state):
        return make_qualification_decision(state, llm)

    # Build the graph
    graph = StateGraph(AgentState)
    graph.add_node("retrieve_context", node_retrieve)
    graph.add_node("ask_questions", node_questions)
    graph.add_node("make_decision", node_decide)

    # Define the flow
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "ask_questions")
    graph.add_edge("ask_questions", "make_decision")
    graph.add_edge("make_decision", END)

    return graph.compile()


# ─────────────────────────────────────────────
# 6. SAMPLE LEADS TO TEST
# ─────────────────────────────────────────────

SAMPLE_LEADS = [
    {
        "name": "Sarah Chen",
        "company": "CloudSync SaaS",
        "industry": "B2B SaaS / Technology",
        "message": "We're a growing SaaS company looking for strategic marketing leadership. Currently no CMO.",
        "sim_answer_1": "We generate about $4M ARR.",
        "sim_answer_2": "We have two junior marketers but no strategic direction.",
        "sim_answer_3": "Our budget is around $7,000 per month.",
        "sim_answer_4": "We're ready to start immediately.",
    },
    {
        "name": "Mike Torres",
        "company": "FashionDrop Store",
        "industry": "B2C E-commerce / Fashion",
        "message": "We sell clothes online and need help with Instagram ads.",
        "sim_answer_1": "We make about $200K per year.",
        "sim_answer_2": "It's just me running everything.",
        "sim_answer_3": "I can spend maybe $800-1000 per month.",
        "sim_answer_4": "No rush, just exploring options.",
    },
]


# ─────────────────────────────────────────────
# 7. MAIN RUNNER
# ─────────────────────────────────────────────

def run_prototype():
    print("=" * 60)
    print("  LEAD QUALIFICATION AGENT — MINIMAL PROTOTYPE")
    print("  Marketing & Consulting Agency")
    print("=" * 60)

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ ERROR: Set your OpenAI API key first:")
        print("   export OPENAI_API_KEY=your_key_here")
        return

    # Initialize LLM and knowledge base
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # mini = cheaper for prototype
    vectorstore = build_knowledge_base()
    agent = build_agent(vectorstore, llm)

    # Run each sample lead through the agent
    for i, lead in enumerate(SAMPLE_LEADS, 1):
        print(f"\n{'=' * 60}")
        print(f"  PROCESSING LEAD {i} of {len(SAMPLE_LEADS)}")
        print(f"  {lead['name']} @ {lead['company']}")
        print(f"{'=' * 60}")

        initial_state = AgentState(
            lead_info=lead,
            retrieved_context="",
            questions_asked=[],
            lead_answers={},
            decision="",
            reasoning="",
            summary=""
        )

        result = agent.invoke(initial_state)

        print("\n" + "=" * 60)
        print("  SLACK NOTIFICATION PREVIEW")
        print("=" * 60)
        print(result["summary"])

    print("\n✅ Prototype run complete!")
    print("\nNEXT STEPS TO MAKE THIS PRODUCTION-READY:")
    print("  1. Connect n8n webhook to receive real form submissions")
    print("  2. Replace simulated answers with real Gmail integration")
    print("  3. Send result['summary'] to actual Slack via n8n")
    print("  4. Replace ChromaDB with Pinecone for cloud persistence")
    print("  5. Add error handling, logging, and cost monitoring")


if __name__ == "__main__":
    run_prototype()
