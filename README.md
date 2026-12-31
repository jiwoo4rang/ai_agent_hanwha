# 사내 규정 도우미 (Company Rules Assistant)

사내 규정 문서를 검색해 **근거 조항과 함께** 답하고, 필요하면 도구(연차 조회 · 날짜 계산 · 웹 검색 · 연차 신청)를 골라 쓰는 LLM 챗봇입니다.
단순 챗봇에서 시작해 RAG → 검색 고도화 → 에이전트 → LangGraph(기억 · 사람 승인 · Self-RAG)까지 단계적으로 발전시킨 학습 · 실습 프로젝트입니다.

- **화면**: Streamlit / **서버**: FastAPI (분리 구조)
- **문서**: 가상 회사 "에이랩" 취업규칙 (62개 조항, PDF · TXT · HWP · MD)
- **평가 중심 개발**: 평가셋 · 채점기 · 점수표로 버전마다 개선 여부를 숫자로 확인

## 주요 기능

| 기능 | 설명 |
|---|---|
| 규정 Q&A (`/ask`) | 조항 단위로 쪼갠 규정을 검색해 근거 조항(contexts)과 함께 답변 |
| 하이브리드 검색 | 벡터(Chroma) + 키워드(BM25, Kiwi 한국어 형태소) 결과를 RRF로 결합 |
| 질문 다시 쓰기 | 구어체 질문을 규정 용어로 바꿔 검색 (rewrite / multi-query) |
| 리랭커 | FlashRank · Cross-Encoder 선택 가능 |
| 대화 이어 묻기 | "그럼 반차는?" 같은 후속 질문을 독립 질문으로 재구성 |
| 업무 도우미 (`/agent`) | LangGraph 에이전트가 도구를 골라 사용 |
| 대화 기억 | SQLite 체크포인터로 대화방별 저장, 오래된 대화는 자동 요약 |
| 사람 승인 (HITL) | 연차 신청 같은 쓰기 작업은 승인 · 수정 · 거절 후에만 실행 |
| Self-RAG | 검색 결과를 LLM이 채점하고 부족하면 다시 검색 (옵션) |
| MCP | 시간 서버(MCP 클라이언트) 연동, 규정 검색을 MCP 서버로 노출 |
| 보호 장치 | 프롬프트 인젝션 탐지, 답변 점검(guards) |

## 에이전트 도구

| 도구 | 하는 일 | 조건 |
|---|---|---|
| `search_rules` | 사내 규정 검색 (RAG_CHECK=true면 채점 후 재검색) | 항상 |
| `my_leave` | 본인 연차 현황 조회 (읽기 전용) | 항상 |
| `submit_leave_request` | 연차 신청. **실행 전 승인 필수** (3일 전 · 주말 · 잔여 연차 검사) | 항상 |
| `add_business_days` | 영업일 계산 | 항상 |
| `get_current_time` (MCP) / `today` | 오늘 날짜 | MCP_ENABLED |
| `web_search` | 규정 밖 공개 정보 (Tavily) | TAVILY_API_KEY |

## 기술 스택

Python 3.13 · FastAPI · Streamlit · LangChain · LangGraph · OpenAI (`ChatOpenAI`, `text-embedding-3-small`) · Chroma · rank-bm25 · kiwipiepy · FlashRank / sentence-transformers · MCP (`langchain-mcp-adapters`) · Tavily · LangSmith · SQLite · pytest · uv

## 빠른 시작

```bash
# 1. 의존성 설치
uv sync

# 2. .env 생성 후 API 키 입력 (OPENAI_API_KEY, 선택: LANGSMITH_*, TAVILY_API_KEY)

# 3. 실습용 인사 DB와 신청 테이블 생성
uv run python -m step05.make_hr_db
uv run python -m step06.add_requests_table

# 4. 실행
uv run uvicorn app.main:app --reload   # 서버  http://127.0.0.1:8000/docs
uv run streamlit run ui.py             # 화면  http://127.0.0.1:8501
```

MCP 시간 서버를 쓰려면 `uvx mcp-server-time --help`를 한 번 실행하고 `MCP_ENABLED=true`로 설정합니다.
규정 검색을 MCP 서버로 띄우려면 `uv run python -m app.mcp_server` (`--http` 옵션 가능).

## 설정 (.env)

### 검색

| 키 | 값 | 권장 | 설명 |
|---|---|---|---|
| `RULES_PATH` | 문서 경로 | `data/docs/alab_rules.txt` | PDF는 줄바꿈 때문에 낱말에 빈칸이 들어감 |
| `CHUNK_HEADER` | none / chapter | chapter | 조항 앞에 장 이름을 붙여 저장 |
| `VECTORDB_DIR` | 폴더 | `data/vectordb_v04` | 저장 설정을 바꾸면 새 폴더로 |
| `SEARCH_MODE` | vector / keyword / hybrid | hybrid | 검색 방법 |
| `QUERY_REWRITE` | none / rewrite / multi | rewrite | 검색 전 질문 다시 쓰기 |
| `RERANKER` | none / flashrank / cross-encoder | none | 후보를 다시 줄 세우기 |
| `FETCH_K` / `TOP_K` | 숫자 | 12 / 4 | 리랭커 후보 수 / LLM에 넣을 조항 수 |

### 에이전트

| 키 | 기본값 | 설명 |
|---|---|---|
| `AGENT_MAX_STEPS` | 6 | 도구 호출 차례 상한 |
| `MCP_ENABLED` | false | MCP 시간 서버 사용 |
| `RAG_CHECK` | false | 검색 결과 채점 후 재검색 (검색당 LLM 호출 +4) |
| `RAG_MAX_RETRIES` | 1 | 재검색 최대 횟수 |
| `MEMORY_KEEP_TURNS` | 3 | 요약하지 않고 두는 최근 질문 수 |
| `CHECKPOINT_DB` | `data/checkpoints.db` | 대화 · 승인 대기 저장 파일 |
| `HR_DB_PATH` | `data/hr.db` | 실습용 인사 DB |

## API

| 메서드 | 주소 | 설명 |
|---|---|---|
| POST | `/agent` | 업무 도우미. `question` + `employee_id` + `thread_id` → 답변 + `steps`, 승인이 필요하면 `pending` |
| POST | `/agent/resume` | 승인 대기 재개. `type` = approve · edit(args) · reject(reason) |
| POST | `/ask` | 규정 검색 답변 + 근거 조항 + 검색 질문 (`history`로 앞 대화 전달) |
| POST | `/chat` | 자유 대화 |
| GET | `/chat/{session_id}/history` | 대화 기록 |
| DELETE | `/chat/{session_id}` | 대화 초기화 |

## 프로젝트 구조

```
.
├── app/
│   ├── main.py            # FastAPI 앱
│   ├── config.py          # 모델 · 검색 · 에이전트 설정
│   ├── llm.py             # ChatOpenAI + 구조화 출력
│   ├── guards.py / judge.py   # 답변 점검 · 인젝션 탐지 / LLM 채점자
│   ├── mcp_server.py      # 규정 MCP 서버
│   ├── rag/               # loader · hwp_loader · splitter · store · hybrid · rewrite · rerank · grade · chain
│   ├── graph/             # agent_graph(LangGraph 에이전트) · self_rag
│   ├── agent/             # tools · simple_agent · mcp_tools · service
│   └── routers/           # ask · chat · agent · memos
├── prompts/               # system · grounded · judge · rewrite · multi_query · condense · grade_docs · agent · summarize
├── data/docs/             # 에이랩 취업규칙 (pdf · txt · hwp · md)
├── evals/                 # 평가셋 · 채점기 · 검색 점수 · 에이전트 평가 · history.csv
├── tests/                 # pytest (대부분 API 키 · 비용 없이 실행)
├── step05/ step06/        # 장별 실습 코드
└── ui.py                  # Streamlit 화면 (업무 도우미 / 규정 검색 / 자유 대화)
```

## 평가

프롬프트나 검색 설정을 바꿀 때마다 평가셋으로 점수를 확인합니다. (3회 평균)

```bash
uv run python -m evals.retrieval --search hybrid --rewrite rewrite --reranker none --label 이름  # 검색 점수 (저렴)
uv run python -m evals.run_eval --rag --runs 3 --label 이름                                     # 전체 점수
uv run python -m evals.agent_eval --runs 3 --label 이름                                         # 에이전트 점수
uv run pytest tests/test_agent.py tests/test_graph.py tests/test_hybrid.py tests/test_rag.py tests/test_graders.py
```

### 검색 성능 (평가셋 v0.4, 검색 문항 35개, k=4)

| 설정 | Hit@4 | MRR | 문항당 시간 |
|---|---|---|---|
| vector (기본) | 89% | 0.80 | 0.22초 |
| hybrid | 97% | 0.88 | 0.20초 |
| **hybrid + rewrite (권장)** | **100%** | 0.93 | 1.94초 |
| hybrid + cross-encoder | 100% | 0.97 | 3.20초 |

### 답변 성능

| 버전 | 바꾼 것 | 전체 통과율 | 비고 |
|---|---|---|---|
| v0.2 | 프롬프트 개선 | 92% | 규정 문서 없음 |
| v0.4 | txt + 장 머리말 + hybrid + rewrite | 96% | 출처 정확도 99% |
| v0.6 | 그래프 + 기억 + 승인 (에이전트 17문항) | 98% | 승인 처리 100%, 문항당 4.2초 |

## 버전 이력

| 버전 | 내용 |
|---|---|
| v0.1 | Streamlit + FastAPI 분리 챗봇 |
| v0.2 | 평가셋 · LLM 채점자 · 프롬프트 개선 |
| v0.3 | 규정 문서 RAG (조항 단위 분할 · 임베딩 · Chroma) |
| v0.4 | 하이브리드 검색 · 질문 다시 쓰기 · 리랭커 · 후속 질문 |
| v0.5 | 도구를 고르는 에이전트 · MCP 시간 서버 |
| v0.6 | LangGraph · 대화 기억 · 사람 승인 · Self-RAG · 규정 MCP 서버 |

## 알려진 한계

- `employee_id`를 요청으로 받아 누구나 다른 직원 번호를 넣을 수 있음 (실습용, 인증은 이후 단계)
- 연차 신청 취소 · 부서장 승인 흐름 없음, 법정 공휴일 미반영
- `data/checkpoints.db`가 계속 커짐 (오래된 대화방 정리 규칙 없음)
- 대화 요약은 내용을 잃을 수 있어 중요한 숫자는 도구로 재조회
- MCP HTTP 모드에는 인증이 없음 (127.0.0.1에서만 사용)
- 남은 실패 사례: 표로 정리 시 "최대 3문장" 초과, 영어 질문에 정답 조항을 찾고도 "찾을 수 없다"고 답하는 경우
- FlashRank 기본 모델은 한국어 규정에서 변별력이 없어 권장하지 않음

> 본 프로젝트의 회사 · 규정 · 직원 데이터는 모두 실습용 가상 데이터입니다.
