import os
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse
from vertexai.preview import rag
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Initialize the MCP
mcp = FastMCP(name="Redadair RAG MCP", version="1.0.0", auth=None)

# Configuration
CORPUS_NAME = os.getenv("RAG_CORPUS_NAME", "redadair-rag")
RAG_CORPUS = os.getenv("RAG_CORPUS", "projects/optical-net-469506-a3/locations/us-east4/ragCorpora/3379951520341557248")
DEFAULT_TOP_K = 20
DEFAULT_VECTOR_DISTANCE_THRESHOLD = 0.6

# Provide details about the service
@mcp.custom_route("/", methods=["GET"])
async def service_info(request: Request) -> JSONResponse:
    return JSONResponse(
        {"service": "Redadair RAG MCP", "status": "running", "version": "1.0"}
    )

# Health check endpoint
@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    return JSONResponse({"status": "healthy", "service": "Redadair RAG MCP"})

# RAG Query Tool
@mcp.tool()
def rag_query(query: str) -> dict:
    """
    Query a Vertex AI RAG corpus with a user question and return relevant information.

    Args:
        query (str): The text query to search for in the corpus

    Returns:
        dict: The query results and status
    """
    try:
        # Perform the query
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(
                    rag_corpus=RAG_CORPUS
                )
            ],
            text=query,
            rag_retrieval_config=rag.RagRetrievalConfig(
                top_k=DEFAULT_TOP_K,
                filter=rag.Filter(vector_distance_threshold=DEFAULT_VECTOR_DISTANCE_THRESHOLD),
            ),
        )

        # Process the response into a more usable format
        results = []
        if hasattr(response, "contexts") and response.contexts:
            for ctx_group in response.contexts.contexts:
                result = {
                    "text": ctx_group.text if hasattr(ctx_group, "text") else "",
                    "score": ctx_group.score if hasattr(ctx_group, "score") else 0.0,
                }
                results.append(result)

        # If we didn't find any results
        if not results:
            return {
                "status": "warning",
                "message": f"No results found in corpus '{CORPUS_NAME}' for query: '{query}'",
                "query": query,
                "corpus_name": CORPUS_NAME,
                "results": [],
                "results_count": 0,
            }

        return {
            "status": "success",
            "message": f"Successfully queried corpus '{CORPUS_NAME}'",
            "query": query,
            "corpus_name": CORPUS_NAME,
            "results": results,
            "results_count": len(results),
        }

    except Exception as e:
        error_msg = f"Error querying corpus: {str(e)}"
        return {
            "status": "error",
            "message": error_msg,
            "query": query,
            "corpus_name": CORPUS_NAME,
        }

if __name__ == "__main__":
    mcp.run(transport='streamable-http', host='0.0.0.0', port=8080)