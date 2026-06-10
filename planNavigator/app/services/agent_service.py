import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from google.cloud import aiplatform, storage
from langchain_core.tools import Tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from sqlalchemy import text
from vertexai.generative_models import GenerativeModel
from langchain_google_vertexai import VertexAIEmbeddings

from app.configs.db import get_engine
from app.configs.setting_env import (
    GCP_PROJECT_ID,
    GCP_PROJECT,
    GCP_LOCATION,
    VECTOR_BUCKET,
    VECTOR_INDEX_ENDPOINT,
    VECTOR_METADATA_FILE,
)
from app.configs.setting_llm import get_dlp_client, get_llm, init_vertexai
from app.schemas.schema import AgentState


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------

class RAGPipeline:
    """Retrieval-Augmented Generation pipeline backed by Vertex AI Matching Engine."""

    def __init__(self, index_endpoint_name: str, bucket_name: str, metadata_file: str):
        self.endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name)
        self.bucket_name = bucket_name
        self.metadata_file = metadata_file
        self.embeddings = VertexAIEmbeddings(
            model_name="gemini-embedding-001",
            project=GCP_PROJECT or "adv-lighthouse-plnv",
            location=GCP_LOCATION,
        )
        self.llm = GenerativeModel("gemini-2.5-flash")

    def search_documents(self, query: str, num_results: int = 5) -> List[Dict]:
        query_embedding = self.embeddings.embed_query(query)
        response = self.endpoint.find_neighbors(
            deployed_index_id="financial_products_deployed",
            queries=[query_embedding],
            num_neighbors=num_results,
        )

        client = storage.Client()
        bucket = client.bucket(self.bucket_name)
        blob = bucket.blob(self.metadata_file)
        metadata_dict = json.loads(blob.download_as_text())

        results = []
        for neighbor in response[0]:
            metadata = metadata_dict.get(neighbor.id, {})
            results.append(
                {
                    "id": neighbor.id,
                    "distance": neighbor.distance,
                    "text": metadata.get("text", ""),
                    "source": metadata.get("source", ""),
                }
            )
        return results

    def format_context(self, search_results: List[Dict]) -> str:
        parts = []
        for i, result in enumerate(search_results, 1):
            parts.append(
                f"[Document {i} - Source: {result['source']}]\n{result['text']}\n"
            )
        return "\n".join(parts)

    def generate_answer(
        self, query: str, context: str, system_prompt: str = None
    ) -> str:
        if system_prompt is None:
            system_prompt = (
                "You are a helpful financial advisor assistant. "
                "Use the provided context to answer questions about financial plans "
                "and retirement products. Base your answers only on the provided "
                "context. If the information is not in the context, say so clearly. "
                "Be specific and cite the source documents when possible."
            )
        prompt = (
            f"{system_prompt}\n\n"
            f"Context from financial documents:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Please provide a comprehensive answer based on the context above. "
            "If specific recommendations are mentioned in the documents, include them."
        )
        response = self.llm.generate_content(prompt)
        return response.text

    def answer_question(self, query: str, num_sources: int = 5) -> Dict:
        """Complete RAG pipeline: search → format → generate."""
        print("Searching for relevant information...")
        search_results = self.search_documents(query, num_sources)
        context = self.format_context(search_results)
        print(f"Generating answer based on {len(search_results)} sources...")
        answer = self.generate_answer(query, context)
        return {
            "query": query,
            "answer": answer,
            "sources": search_results,
            "num_sources": len(search_results),
        }


# ---------------------------------------------------------------------------
# LangGraph Orchestrator
# ---------------------------------------------------------------------------

class LangGraphOrchestrator:
    VALID_ROUTE_KEYS = {"sql", "recommend", "simulate", "multi"}

    def __init__(self, config: dict):
        self.config = config

        # LLM and DLP guardrails
        self._llm = get_llm()
        self.dlp_client = get_dlp_client()
        self.project_id = GCP_PROJECT_ID

        # Database engine
        self.engine = get_engine()

        # LangChain tools
        self.sql_tool = Tool(
            name="sql_query",
            func=self._execute_sql,
            description="Query PostgreSQL database",
        )
        self.recommendation_tool = Tool(
            name="ml_recommend",
            func=self._get_recommendations,
            description="Get ML-based recommendations",
        )
        self.vector_tool = Tool(
            name="vector_search",
            func=self._vector_search,
            description="Search vector database",
        )

        # Vertex AI + RAG
        init_vertexai()
        self.rag_pipeline = self._initialize_rag_pipeline()
        self.vector_tool = Tool(
            name="vector_search",
            func=self._vector_search_with_rag,
            description="Search vector database and generate comprehensive answers",
        )

        self.app = self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _initialize_rag_pipeline(self) -> RAGPipeline:
        return RAGPipeline(VECTOR_INDEX_ENDPOINT, VECTOR_BUCKET, VECTOR_METADATA_FILE)

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("router", self.route_query)
        workflow.add_node("sql_agent", self.sql_agent)
        workflow.add_node("recommendation_agent", self.recommendation_agent)
        workflow.add_node("simulator_agent", self.simulator_agent)
        workflow.add_node("synthesizer", self.synthesize_response)

        workflow.set_entry_point("router")

        workflow.add_conditional_edges(
            "router",
            self.determine_next_agent,
            {
                "sql": "sql_agent",
                "recommend": "recommendation_agent",
                "simulate": "simulator_agent",
                "multi": "sql_agent",
            },
        )
        workflow.add_conditional_edges(
            "sql_agent",
            self.after_sql,
            {
                "recommend": "recommendation_agent",
                "synthesize": "synthesizer",
                "end": END,
            },
        )
        workflow.add_conditional_edges(
            "recommendation_agent",
            self.after_recommendation,
            {
                "simulate": "simulator_agent",
                "synthesize": "synthesizer",
                "end": END,
            },
        )
        workflow.add_edge("simulator_agent", "synthesizer")
        workflow.add_edge("synthesizer", END)

        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    def route_query(self, state: AgentState) -> AgentState:
        """Analyse query intent and determine routing."""
        query = state["query"]
        analysis_prompt = f"""
        Analyze this query and determine which agents are needed:
        Query: {query}

        Respond with one of: 'sql', 'recommend', 'simulate', 'multi'
        - sql: Needs database query (participant data, balances, etc.)
        - recommend: Needs ML recommendations or predictions
        - simulate: Needs document search about plans, policies, or general financial advice
        - multi: Needs multiple agents

        If the query asks about:
        - Retirement plans, investment options, plan health → simulate
        - Specific participants, balances, contributions → sql
        - Predictions, optimal amounts, forecasting → recommend
        - Combination of above → multi

        Also identify if user_id is mentioned.
        """
        response = self._invoke_llm_with_guardrails(analysis_prompt)
        intent = self._normalize_route_intent(response.content)
        print(f"Routing intent: {intent}")

        update: dict = {
            "messages": [f"Query analyzed. Intent: {intent}"],
            "next_agent": intent,
        }
        if "user" in query.lower():
            user_id = self._extract_user_id(query)
            if user_id:
                update["user_id"] = user_id
        return update

    def determine_next_agent(self, state: AgentState) -> str:
        next_agent = state.get("next_agent", "sql")
        if next_agent not in self.VALID_ROUTE_KEYS:
            return "sql"
        return next_agent

    def _normalize_route_intent(self, raw_intent: str) -> str:
        normalized = raw_intent.strip().lower()
        if normalized in self.VALID_ROUTE_KEYS:
            return normalized
        match = re.search(r"\b(sql|recommend|simulate|multi)\b", normalized)
        if match:
            return match.group(1)
        return "sql"

    def sql_agent(self, state: AgentState) -> AgentState:
        """Generate and execute a SQL query based on the user's request."""
        try:
            query = state["query"]
            sql_prompt = f"""
            Generate a PostgreSQL query to answer this request: {query}
            Ignore the columns if it has redacted from the Guardrail.

            Available Schema:
            - plans (plan_id, name, sponsor_id, plan_type)
            - sponsors (id, industry)
            - participants (id, plan_id, compensation, status, birth_date, hire_date)
            - participant_balances (participant_id, balance_amount, as_of_date)
            - contributions (participant_id, amount, contribution_date, type)
            - investment_options (plan_id, option_name, asset_class)

            Instructions:
            - Use explicit JOINs when data spans tables (e.g., plans and participants join on plan_id).
            - For "401(k)" plan types, filter using plans.plan_type = '401(k)'.
            - Return ONLY the raw SQL query. Do not include markdown fences or explanation.
            """
            sql_query = self._invoke_llm_with_guardrails(sql_prompt).content
            print(f"Generated SQL: {sql_query}")
            results = self._execute_sql(sql_query)

            update: dict = {
                "sql_results": results,
                "messages": [f"SQL executed: {sql_query}"],
            }
            if (
                any(word in query.lower() for word in ["recommend", "predict"])
                and results.get("data")
            ):
                update["next_agent"] = "recommend"
            else:
                update["next_agent"] = "synthesize"
            return update
        except Exception as e:
            return {"error": str(e), "next_agent": "synthesize"}

    def recommendation_agent(self, state: AgentState) -> AgentState:
        """Generate ML-based recommendations using available context."""
        try:
            context = {
                "user_id": state.get("user_id"),
                "sql_data": state.get("sql_results", {}),
            }
            recommendations = self._get_recommendations(context)
            update: dict = {
                "recommendations": recommendations,
                "messages": ["ML recommendations generated"],
            }
            if "similar" in state["query"].lower():
                update["next_agent"] = "simulate"
            else:
                update["next_agent"] = "synthesize"
            return update
        except Exception as e:
            return {"error": str(e), "next_agent": "synthesize"}

    def simulator_agent(self, state: AgentState) -> AgentState:
        """Vector / RAG search using the RAGPipeline."""
        try:
            enhanced_query = self._enhance_query_with_context(state)
            rag_result = self.rag_pipeline.answer_question(enhanced_query, num_sources=5)
            vector_results = {
                "answer": rag_result["answer"],
                "sources": [
                    {
                        "id": s["id"],
                        "source": s["source"],
                        "relevance": s["distance"],
                        "preview": (
                            s["text"][:200] + "..."
                            if len(s["text"]) > 200
                            else s["text"]
                        ),
                    }
                    for s in rag_result["sources"]
                ],
                "num_sources": rag_result["num_sources"],
            }
            return {
                "vector_results": vector_results,
                "messages": [
                    f"RAG search completed with {rag_result['num_sources']} sources"
                ],
            }
        except Exception as e:
            return {
                "error": f"RAG Pipeline error: {str(e)}",
                "vector_results": {},
                "messages": [f"Error in RAG pipeline: {str(e)}"],
            }

    def synthesize_response(self, state: AgentState) -> AgentState:
        """Synthesise a final answer from all agent outputs."""
        if state.get("vector_results") and state["vector_results"].get("answer"):
            rag_answer = state["vector_results"]["answer"]
            synthesis_prompt = f"""
            Combine these results into a comprehensive response:

            Original Query: {state['query']}
            Database Results: {self._format_sql_results(state.get('sql_results', {}))}
            ML Recommendations: {state.get('recommendations', 'None')}
            RAG Analysis: {rag_answer}
            Sources Used: {len(state['vector_results'].get('sources', []))} documents

            Provide a unified, clear response that leverages all available information.
            """
        else:
            synthesis_prompt = f"""
            Create a comprehensive response based on these results:

            Original Query: {state['query']}
            SQL Results: {state.get('sql_results', 'None')}
            ML Recommendations: {state.get('recommendations', 'None')}
            Messages: {state.get('messages', [])}

            Provide a clear, helpful response to the user.
            """
        final_response = self._invoke_llm_with_guardrails(synthesis_prompt).content
        return {"final_response": final_response}

    # ------------------------------------------------------------------
    # Edge helpers
    # ------------------------------------------------------------------

    def after_sql(self, state: AgentState) -> str:
        return state.get("next_agent", "end")

    def after_recommendation(self, state: AgentState) -> str:
        return state.get("next_agent", "end")

    # ------------------------------------------------------------------
    # PII guardrails
    # ------------------------------------------------------------------

    def _apply_redaction(self, text: str) -> str:
        """Redact PII from text using Google Cloud DLP."""
        if not isinstance(text, str) or not text.strip():
            return text
        if not self.dlp_client or not self.project_id:
            return text

        parent = f"projects/{self.project_id}/locations/global"
        info_types = [
            {"name": "EMAIL_ADDRESS"},
            {"name": "PHONE_NUMBER"},
            {"name": "PERSON_NAME"},
        ]
        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {"primitive_transformation": {"replace_with_info_type_config": {}}}
                ]
            }
        }
        try:
            response = self.dlp_client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": {"info_types": info_types},
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception as e:
            print(f"DLP Redaction failed: {e}")
            return text

    def _invoke_llm_with_guardrails(self, prompt: str):
        """Apply DLP redaction to both prompt and response."""
        redacted_prompt = self._apply_redaction(prompt)
        print(f"Redacted Prompt: {redacted_prompt}")
        response = self._llm.invoke(redacted_prompt)
        if hasattr(response, "content") and isinstance(response.content, str):
            response.content = self._apply_redaction(response.content)
        return response

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _execute_sql(self, query: str) -> dict:
        clean_query = query.strip()
        clean_query = re.sub(r"```sql|```", "", clean_query).strip()
        sql_match = re.search(
            r"(SELECT|INSERT|UPDATE|DELETE|WITH)\b.*",
            clean_query,
            re.IGNORECASE | re.DOTALL,
        )
        if sql_match:
            clean_query = sql_match.group(0).rstrip(";") + ";"
        try:
            with self.engine.connect() as connection:
                result = connection.execute(text(clean_query))
                rows = [dict(row) for row in result.mappings()]
                return {"data": rows, "count": len(rows)}
        except Exception as e:
            return {"error": str(e), "query": clean_query}

    def _get_recommendations(self, context: dict) -> list:
        return ["Recommendation 1", "Recommendation 2"]

    def _vector_search(self, context: dict) -> list:
        return []

    def _vector_search_with_rag(self, context: dict) -> list:
        query = context.get("query", "")
        try:
            result = self.rag_pipeline.answer_question(query, num_sources=5)
            return [
                {
                    "content": result["answer"],
                    "sources": result["sources"],
                    "type": "rag_response",
                }
            ]
        except Exception as e:
            return [{"error": str(e), "type": "rag_error"}]

    def _enhance_query_with_context(self, state: AgentState) -> str:
        query = state["query"]
        if state.get("sql_results") and state["sql_results"].get("data"):
            query += (
                f"\n\nAdditional context from database: "
                f"{json.dumps(state['sql_results']['data'][:3])}"
            )
        if state.get("recommendations"):
            query += f"\n\nML recommendations: {state['recommendations'][:3]}"
        return query

    def _format_sql_results(self, sql_results: dict) -> str:
        if not sql_results or "error" in sql_results:
            return "No database results"
        data = sql_results.get("data", [])
        if not data:
            return "Empty result set"
        return f"{len(data)} rows found. Sample: {json.dumps(data[:3], indent=2)}"

    def _extract_user_id(self, query: str) -> str | None:
        match = re.search(
            r"user[_\s]*(?:id)?[_\s]*[:=]?\s*(\w+)", query, re.IGNORECASE
        )
        return match.group(1) if match else None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def process_query(self, query: str, thread_id: str = "default") -> dict:
        """Run a user query through the full LangGraph pipeline."""
        input_data = {"query": query, "messages": []}
        config = {"configurable": {"thread_id": thread_id}}
        return await self.app.ainvoke(input_data, config)


# ---------------------------------------------------------------------------
# Advanced orchestrator (parallel / sequential execution variant)
# ---------------------------------------------------------------------------

class AdvancedLangGraphOrchestrator(LangGraphOrchestrator):
    """Extended orchestrator supporting sequential and parallel execution paths."""

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("router", self.route_query)
        workflow.add_node("sql_agent", self.sql_agent)
        workflow.add_node("recommendation_agent", self.recommendation_agent)
        workflow.add_node("simulator_agent", self.simulator_agent)
        workflow.add_node("synthesizer", self.synthesize_response)

        workflow.set_entry_point("router")

        workflow.add_conditional_edges(
            "router",
            self._routing_decision,
            {"single": "sql_agent", "sequential": "sql_agent"},
        )
        workflow.add_conditional_edges(
            "sql_agent",
            lambda x: "recommendation_agent" if x.get("needs_ml") else "synthesizer",
        )
        workflow.add_edge("recommendation_agent", "synthesizer")
        workflow.add_edge("simulator_agent", "synthesizer")
        workflow.add_edge("synthesizer", END)

        return workflow.compile()

    def _routing_decision(self, state: AgentState) -> str:
        """Determine whether to run a single or sequential agent path."""
        intent = state.get("next_agent", "sql")
        if intent == "multi":
            return "sequential"
        return "single"

    def parallel_execute(self, state: AgentState) -> AgentState:
        """Execute multiple agents concurrently and merge results."""
        agents_to_run = state.get("agents_to_run", [])
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures: dict = {}
            if "sql" in agents_to_run:
                futures[executor.submit(self.sql_agent, state)] = "sql"
            if "recommend" in agents_to_run:
                futures[executor.submit(self.recommendation_agent, state)] = "recommend"
            if "simulate" in agents_to_run:
                futures[executor.submit(self.simulator_agent, state)] = "simulate"
            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    result = future.result()
                    state.update(result)
                except Exception as e:
                    state["messages"].append(f"Error in {agent_name}: {str(e)}")
        return state


# ---------------------------------------------------------------------------
# Module-level singleton factory
# ---------------------------------------------------------------------------

_orchestrator: LangGraphOrchestrator | None = None
_config: dict = {"sql_config": {}, "ml_config": {}, "vector_config": {}}


def get_orchestrator() -> LangGraphOrchestrator:
    """Return the global orchestrator instance, initialising it on first call."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = LangGraphOrchestrator(_config)
    return _orchestrator
