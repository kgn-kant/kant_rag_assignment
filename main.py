"""KANT NEXT DevDesk RAG. 이 파일의 빈칸만 작성하세요."""
from qdrant_client import models

import support


def todo(message):
    raise NotImplementedError(message)


# 필수 1. 문서를 저장하고 현행 자료만 검색하기
def prepare_chunks(documents):
    chunks = []
    for document in documents:
        seen = set()
        number = 0
        for paragraph in document["paragraphs"]:
            #text = todo("문단의 연속 공백을 한 칸으로 정리하세요.")
            text = " ".join(paragraph.split())
            if not text or text == "KANT NEXT | 내부 문서" or text in seen:
                continue
            seen.add(text)
            #chunk = todo("문서 정보 5개와 chunk_id, text를 담은 사전을 만드세요.")
            meta = {k:document[k] for k in ("document_id", "title", "category", "status", "source")}
            chunk = {**meta, "chunk_id" : f"{document['document_id']}:{number}", "text" : text }
            chunks.append(chunk)
            number += 1
    # 이유: 문단을 유지하는 이유와 보존해야 할 메타데이터를 한두 줄로 적으세요.
    # LLM에 넘겨줄 context생성시 무작위로 짜르면 문맥을 유지하기 힘드므로 문액을 온전히 유지하기 위해
    # 보존할 메타데이터: document_id, title, category, status, source, chunk_id (검색 조건 필터링 및 답변의 정확한 출처 표기를 위해 보존)
    return chunks


def build_index(chunks, embedder):
    texts = ["passage: " + row["title"] + "\n" + row["text"] for row in chunks]
    #vectors = todo("texts를 정규화된 문서 벡터로 바꾸세요.")
    vectors = embedder.encode(texts)
    client = support.empty_store(len(vectors[0]))
    points = []
    for i, (row, vector) in enumerate(zip(chunks, vectors, strict=True)):
        #point = todo("i, vector, row를 Qdrant PointStruct에 연결하세요.")
        point = models.PointStruct(id=i, vector=vector, payload=row)
        points.append(point)
    client.upsert(collection_name="devdesk", points=points, wait=True)
    return client


def search(client, embedder, question, category, top_k=2):
    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("top_k는 1~5의 정수여야 합니다.")
    vector = embedder.encode(["query: " + question], normalize_embeddings=True)[0]
    #scope = todo("현행 문서이면서 지정한 category인 Qdrant 필터를 만드세요.")
    scope = models.Filter(
                must=[
                        models.FieldCondition(
                            key="status",
                            match=models.MatchValue(value="current"),
                        ),
                        models.FieldCondition(
                            key="category",
                            match=models.MatchValue(value=category),
                        ),
                    ]
                )
    hits = client.query_points(collection_name="devdesk", query=list(vector),
                               query_filter=scope, limit=top_k, with_payload=True).points
    return [{**hit.payload, "score": hit.score} for hit in hits]


# 필수 2. 별칭 검색을 개선하고 답변을 비교하기
def rewrite_query(question, aliases):
    rewritten = question
    for alias, formal_name in aliases.items():
        #rewritten = todo("현재 문자열에서 alias를 formal_name으로 바꾸세요.")
        rewritten = rewritten.replace(alias, formal_name)
    return rewritten


def answer_question(question, rows, generate):
    if not rows:
        return {"answer": "확인할 문서가 없습니다.", "citations": [], "needs_human": True}
    #context = todo("각 검색 결과를 [chunk_id] 본문으로 묶고 빈 줄로 연결하세요.")
    context = "\n\n".join(f"[{row['chunk_id']}] {row['text']}" for row in rows)
    reply = support.validate_shape(generate(question, context))
    allowed = {row["chunk_id"] for row in rows}
    #if todo("검색 결과에 없는 출처가 하나라도 있는지 검사하세요."):
    valid = {row["chunk_id"] for row in rows}
    if any(r not in valid for r in reply["citations"]):
        raise ValueError("검색하지 않은 출처가 있습니다.")
    if reply["needs_human"] == bool(reply["citations"]):
        raise ValueError("답변에는 출처가 필요하며 담당자 확인에는 출처를 비웁니다.")
    return reply


def make_golden():
    #return todo("답이 있는 사례와 자료가 없는 사례를 하나씩 작성하세요.")
    rows = [
            {
                "question_id": "custom-vpn",
                "question": "초록문을 사용하려면 어디에 승인을 요청해야 하나요?",
                "category": "access",
                "reference_answer": "보안팀에 승인을 요청해야 합니다.",
                "relevant_document_ids": ["vpn"],
                "required_terms": ["보안팀"]
            },
            {
                "question_id": "custom-missing",
                "question": "사내 와이파이(Wi-Fi) 비밀번호는 어디서 확인하나요?",
                "category": "overseas",
                "reference_answer": "제공된 자료에서 확인할 수 없습니다.",
                "relevant_document_ids": [],
                "required_terms": []
            }
        ]
    return rows


def measure(case, rows, reply):
    expected = set(case["relevant_document_ids"])
    found = {row["document_id"] for row in rows}
    #recall = todo("필요한 문서 중 찾은 비율을 계산하세요. 필요한 문서가 없으면 None입니다.")
    
    recall = len(found) / len(expected) if expected else None
    answer_ok = (all(term in reply["answer"] for term in case["required_terms"])
                 and not reply["needs_human"]) if expected else reply["needs_human"]
    failure = "없음"
    if expected and recall < 1:
        failure = "검색 누락"
    elif not answer_ok:
        failure = "답변 확인 필요" if expected else "보류 실패"
    # 관측: 실제 evaluate 결과에서 개선, 악화 질문과 답변 본문을 확인해 기록합니다.
    return {"document_recall": recall, "answer_check": bool(answer_ok), "failure": failure}


# 선택 심화 1. 두 검색 순위를 합쳐 근거를 모으기
def fuse_rankings(rankings, top_k=2):
    # 선택 심화: 문제의 RRF 규칙에 맞춰 직접 작성하세요.
    #return todo("검색 순위 목록을 RRF 점수로 합치세요.")

    if top_k == 0: 
        raise ValueError    
    
    scores = {}
    for row in rankings:
        seen = set()
        rank = 1
        for i, r in enumerate(row, start=1):
            cid = r["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(r["chunk_id"], 0.0) + 1/(60+rank)
            rank += 1
    sorted_scores_t = sorted(scores.items(), key=lambda x:x[1], reverse=True)
    sorted_scores = [{"chunk_id" : k , "score": v} for k,v in sorted_scores_t]
    return sorted_scores[:top_k]
if __name__ == "__main__":
    support.cli(globals())
