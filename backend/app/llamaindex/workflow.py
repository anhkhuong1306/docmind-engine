from dataclasses import dataclass, field
from typing import Any

from llama_index.core.llms import LLM
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

from app.llamaindex.query import DOCMIND_QA_TEMPLATE
from app.rag.prompts import NO_CONTEXT_ANSWER


class RetrievedEvent(Event):
    """Internal event for changing list filtered nodes from the retrieval step to synthesize."""
    
    query: str
    nodes: list[NodeWithScore]
    streaming: bool = False
    
    
class SourcesStreamEvent(Event):
    """Streaming event to client after retrieving citations."""
    
    sources: list[dict[str, Any]]
    
    
class TokenStreamEvent(Event):
    """Streaming tokens to the client token by token"""
    
    delta: str
    
    
@dataclass(frozen=True, slots=True)
class WorkflowRAGResult:
    """The final result of DocMindRAGWorkflow (returned from StopEvent.result)."""
    
    query: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    
    
def _node_to_source(index: int, item: NodeWithScore) -> dict[str, Any]:
    """Convert a LlamaIndex NodeWithScore to a dict (concise format for API/SSE)."""
    
    meta = dict(item.node.metadata or {})
    text = item.node.get_content()
    compact = " ".join(text.split())
    snippet = compact if len(compact) <= 240 else f"{compact[:239].rstrip()}..."
    return {
        "index": index,
        "node_id": item.node.node_id,
        "document_id": meta.get("document_id"),
        "title": meta.get("title", "Untitled"),
        "score": round(float(item.score or 0.0), 4),
        "snippet": snippet,
        "metadata": meta,
    }
    
    
def _format_nodes_as_context(nodes: list[NodeWithScore]) -> str:
    """Compact all nodes into a context numbered as [1], [2]..."""
    
    blocks: list[str] = []
    for idx, item in enumerate(nodes, start=1):
        title = (item.node.metadata or {}).get("title", "Untitled")
        blocks.append(f"[{idx}] ({title})\n{item.node.get_content()}")
    return "\n\n---\n\n".join(blocks)

class DocMindRAGWorkflow(Workflow):
    """Event-driven RAG Workflow with 0-cost short-circuit, sync execution, and SSE streaming."""
       
    def __init__(
        self,
        *,
        retriever: BaseRetriever,
        llm: LLM,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self._retriever = retriever
        self._llm = llm
        
    @step
    async def retrieve(
        self,
        ctx: Context,
        ev: StartEvent,
    ) -> RetrievedEvent | StopEvent:
        """Step 1: Retrieve and filter by min_score; short-circuit with 0 LLM cost if empty."""
        
        query: str = ev.get("query")
        min_score: float = float(ev.get("min_score", 0.0))
        streaming: bool = bool(ev.get("streaming", False))
        
        nodes = await self._retriever.aretrieve(query)
        if min_score > 0:
            postprocessor = SimilarityPostprocessor(similarity_cutoff=min_score)
            nodes = postprocessor.postprocess_nodes(nodes)
            
        if not nodes:
            ctx.write_event_to_stream(SourcesStreamEvent(sources=[]))
            return StopEvent(
                result=WorkflowRAGResult(
                    query=query,
                    answer=NO_CONTEXT_ANSWER,
                    sources=[],
                )
            )
            
        return RetrievedEvent(query=query, nodes=nodes, streaming=streaming)
        
    @step
    async def synthesize(
        self,
        ctx: Context,
        ev: RetrievedEvent,
    ) -> StopEvent:
        """Step 2: Format prompt from nodes, call LLM (sync/stream), and return StopEvent."""

        sources = [_node_to_source(idx, item) for idx, item in enumerate(ev.nodes, start=1)]
        ctx.write_event_to_stream(SourcesStreamEvent(sources=sources))
        
        context_str = _format_nodes_as_context(ev.nodes)
        prompt = DOCMIND_QA_TEMPLATE.format(context_str=context_str, query_str=ev.query)
        
        if ev.streaming:
            parts: list[str] = []
            stream = await self._llm.astream_complete(prompt)
            async for chunk in stream:
                delta = chunk.delta or ""
                if delta:
                    parts.append(delta)
                    ctx.write_event_to_stream(TokenStreamEvent(delta=delta))
            answer = "".join(parts)
        else:
            response = await self._llm.acomplete(prompt)
            answer = response.text
            
        return StopEvent(
            result=WorkflowRAGResult(
                query=ev.query,
                answer=answer,
                sources=sources,
            )
        )
    