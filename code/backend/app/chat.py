"""LangGraph workflow for retrieving paper passages and answering chat questions."""

import re
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app import database, gemini_service

RETRIEVAL_LIMIT = gemini_service.MAX_ANSWER_CHUNKS
MAX_RECENT_TURNS = 5


class ChatState(TypedDict, total=False):
    chat_id: str
    question: str
    paper_ids: list[str]
    mode: Literal["question", "comparison", "synthesis"]
    summary: str
    summary_embedding: list[float]
    recent_turns: list[dict]
    query_embedding: list[float]
    retrieved_chunks: list[dict]
    sources: list[dict]
    answer: str


def _load_conversation(state: ChatState) -> dict:
    conversation = database.get_conversation(state["chat_id"])
    if not conversation or set(conversation["selected_paper_ids"] or []) != set(state["paper_ids"]):
        return {"summary": "", "recent_turns": []}
    return {
        "summary": conversation["summary"] or "",
        "recent_turns": conversation["recent_turns"] or [],
    }


def _embed_question(state: ChatState) -> dict:
    if state.get("mode", "question") != "question":
        return {"query_embedding": []}
    return {"query_embedding": gemini_service.embed_query(state["question"])}


def _retrieve_chunks(state: ChatState) -> dict:
    mode = state.get("mode", "question")
    if mode == "question":
        results = database.search_chunks(
            state["query_embedding"],
            state["paper_ids"],
            limit=RETRIEVAL_LIMIT,
        )
    else:
        results = database.get_paper_chunks(state["paper_ids"])

    chunks = []
    sources = []
    for index, result in enumerate(results, start=1):
        chunk = {**result, "label": f"S{index}"}
        chunks.append(chunk)
        metadata = chunk["metadata"]
        sources.append({
            "label": chunk["label"],
            "chunk_id": chunk["id"],
            "paper_id": metadata.get("paper_id"),
            "filename": metadata.get("filename", "Unknown paper"),
            "page_start": metadata.get("page_start"),
            "page_end": metadata.get("page_end"),
            "section": metadata.get("section"),
            "chunk_type": metadata.get("chunk_type", "text"),
            "similarity": float(chunk.get("similarity", 0.0)),
        })
    return {"retrieved_chunks": chunks, "sources": sources}


def _generate_answer(state: ChatState) -> dict:
    mode = state.get("mode", "question")
    if mode == "question":
        answer = gemini_service.answer_question(
            state["question"],
            state["summary"],
            state["recent_turns"],
            state["retrieved_chunks"],
        )
    else:
        answer = gemini_service.analyze_collection(
            mode,
            state["question"],
            state["retrieved_chunks"],
        )

    cited_labels = set(re.findall(r"\[(S\d+)\]", answer))
    cited_sources = [
        source for source in state["sources"]
        if source["label"] in cited_labels
    ]
    return {"answer": answer, "sources": cited_sources}


def _update_memory(state: ChatState) -> dict:
    recent_turns = (
        state["recent_turns"]
        + [{
            "question": state["question"],
            "answer": state["answer"],
            "sources": state["sources"],
        }]
    )[-MAX_RECENT_TURNS:]
    summary = gemini_service.summarize_conversation(state["summary"], recent_turns)
    summary_embedding = gemini_service.embed_documents([summary])[0]
    return {
        "recent_turns": recent_turns,
        "summary": summary,
        "summary_embedding": summary_embedding,
    }


def _save_memory(state: ChatState) -> dict:
    database.save_conversation(
        state["chat_id"],
        state["summary"],
        state["summary_embedding"],
        state["recent_turns"],
        state["paper_ids"],
    )
    return {}


def build_chat_graph():
    graph = StateGraph(ChatState)
    graph.add_node("load_conversation", _load_conversation)
    graph.add_node("embed_question", _embed_question)
    graph.add_node("retrieve_chunks", _retrieve_chunks)
    graph.add_node("generate_answer", _generate_answer)
    graph.add_node("update_memory", _update_memory)
    graph.add_node("save_memory", _save_memory)

    graph.add_edge(START, "load_conversation")
    graph.add_edge("load_conversation", "embed_question")
    graph.add_edge("embed_question", "retrieve_chunks")
    graph.add_edge("retrieve_chunks", "generate_answer")
    graph.add_edge("generate_answer", "update_memory")
    graph.add_edge("update_memory", "save_memory")
    graph.add_edge("save_memory", END)
    return graph.compile()


chat_graph = build_chat_graph()
