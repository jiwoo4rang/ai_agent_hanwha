# tests/test_graph.py — STEP 06 그래프를 가짜 LLM으로 확인한다 (API 비용 없이 돈다)
import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from app.graph.self_rag import build_checked_retriever
from app.agent.tools import add_business_days
from app.graph.agent_graph import build_agent_graph
from tests.test_agent import ANSWER, ScriptedModel, call  # STEP 05의 가짜 LLM과 도우미를 다시 쓴다

CFG = {"configurable": {"thread_id": "t1"}}  # 같은 대화방(thread)을 가리키는 설정


def test_graph_runs_same_script_as_simple_agent():
    model = ScriptedModel(messages=iter([call("add_business_days", {"start": "2026-12-04", "days": 5}, "c1"),
                                         call("ChatAnswer", ANSWER, "c2")]))
    graph = build_agent_graph(model, [add_business_days], "테스트")
    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("5영업일 뒤는?")]}))
    assert state["answer"]["answer"] == "12월 11일까지입니다."
    assert state["messages"][2].content == "2026-12-11 (금요일)"  # 질문 → 도구 호출 → 도구 결과 → …
    assert state["messages"][-1].tool_call_id == "c2"  # 답하기 호출에도 짝(ToolMessage)을 붙였다


def test_tool_error_becomes_observation():
    model = ScriptedModel(messages=iter([call("delete_all", {}, "c1"),
                                         call("add_business_days", {"start": "12월 4일", "days": 5}, "c2"),
                                         call("ChatAnswer", ANSWER, "c3")]))
    state = asyncio.run(build_agent_graph(model, [add_business_days], "테스트").ainvoke({"messages": [HumanMessage("?")]}))
    tool_texts = [m.content for m in state["messages"] if m.type == "tool"]
    assert "delete_all" in tool_texts[0] and "형식" in tool_texts[1]  # 없는 도구 · 잘못된 인자도 멈추지 않고 글로 알려 준다
    assert state["answer"] is not None
    
    
    # tests/test_graph.py — 파일 끝에 추가
class FakeSearch:
    """질문에 '병가'가 있을 때만 조항을 찾는 가짜 검색기"""

    def __init__(self):
        self.queries = []

    async def ainvoke(self, query):
        from langchain_core.documents import Document

        self.queries.append(query)
        return [Document("제29조 (병가) …")] if "병가" in query else [Document("제70조 (포상) …")]


async def fake_grade(question, doc):
    return "병가" in doc.page_content


async def fake_rewrite(question):
    return "질병으로 인한 병가 연차 차감"


def test_checked_retriever_rewrites_once():
    search = FakeSearch()
    rag = build_checked_retriever(search=search, grade=fake_grade, rewrite=fake_rewrite, max_retries=1)
    state = asyncio.run(rag.ainvoke({"question": "감기로 이틀 쉬면 연차에서 빠져?"}))
    assert state["attempts"] == 2 and [d.page_content for d in state["kept"]] == ["제29조 (병가) …"]
    assert state["tried"] == ["감기로 이틀 쉬면 연차에서 빠져?", "질병으로 인한 병가 연차 차감"]


def test_checked_retriever_gives_up():
    async def never(question, doc):
        return False

    rag = build_checked_retriever(search=FakeSearch(), grade=never, rewrite=fake_rewrite, max_retries=1)
    state = asyncio.run(rag.ainvoke({"question": "회사 주차장은 몇 대?"}))
    assert state["attempts"] == 2 and state["kept"] == []  # 한 번만 다시 찾고 멈춘다
    
    
    # tests/test_graph.py — 파일 끝에 추가
def test_memory_keeps_thread():
    model = ScriptedModel(messages=iter([call("ChatAnswer", ANSWER, f"c{i}") for i in range(3)]))
    graph = build_agent_graph(model, [add_business_days], "테스트", checkpointer=InMemorySaver())
    asyncio.run(graph.ainvoke({"messages": [HumanMessage("첫 질문")]}, CFG))
    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("두 번째 질문")]}, CFG))
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["첫 질문", "두 번째 질문"]
    other = asyncio.run(graph.ainvoke({"messages": [HumanMessage("다른 방")]}, {"configurable": {"thread_id": "t2"}}))
    assert len([m for m in other["messages"] if isinstance(m, HumanMessage)]) == 1  # 대화방이 다르면 기억도 다르다


def test_long_conversation_is_summarized(monkeypatch):
    from app.graph import agent_graph

    monkeypatch.setattr(agent_graph, "MEMORY_KEEP_TURNS", 2)
    model = ScriptedModel(messages=iter([call("ChatAnswer", ANSWER, f"c{i}") for i in range(4)]))
    summarizer = GenericFakeChatModel(messages=iter([AIMessage("직원이 출장 보고서 기한(5영업일)을 물었다.")] * 2))
    graph = build_agent_graph(model, [add_business_days], "테스트", checkpointer=InMemorySaver(), summarizer=summarizer)
    for q in ["질문1", "질문2", "질문3"]:
        state = asyncio.run(graph.ainvoke({"messages": [HumanMessage(q)]}, CFG))
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["질문2", "질문3"]
    assert state["summary"].startswith("직원이 출장 보고서")