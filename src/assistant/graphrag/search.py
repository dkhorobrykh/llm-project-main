"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

from itertools import combinations, pairwise

import networkx as nx
from pydantic import BaseModel, ValidationError

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NOT_FOUND = "В базе знаний не найдено."


class _PartialAnswer(BaseModel):
    answer: str
    score: int


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники

    graph = kb.graph
    codes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(code not in graph for code in codes):
        return Answer(NOT_FOUND, refused=True)

    names = [f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary)]
    anchors = [node for node in dict.fromkeys(codes + names) if node in graph]
    if not anchors:
        return Answer(NOT_FOUND, refused=True)

    undirected = graph.to_undirected(as_view=True)
    edges = set()
    priority = set()
    if len(anchors) == 1:
        anchor = anchors[0]
        nearby = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
        edges.update(graph.subgraph(nearby).edges)
        priority.update(edge for edge in edges if anchor in edge)
    else:
        parts = set()
        for start, end in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                parts.update(node for node in path if graph.nodes[node]["type"] == "Part")
                for left, right in pairwise(path):
                    if graph.has_edge(left, right):
                        edges.add((left, right))
                    if graph.has_edge(right, left):
                        edges.add((right, left))

        pending = list(parts)
        seen = set(parts)
        while pending:
            part = pending.pop()
            for _, replacement, edge in graph.out_edges(part, data=True):
                if edge["type"] != "REPLACED_BY":
                    continue
                priority.add((part, replacement))
                if replacement not in seen:
                    seen.add(replacement)
                    pending.append(replacement)

    facts = []
    lines = []
    sources = set()
    size = 0
    for start, end in sorted(priority) + sorted(edges - priority):
        edge = graph.edges[start, end]
        fact = f"{graph.nodes[start]['name']} -{edge['type']}-> {graph.nodes[end]['name']}"
        line = f"{len(lines) + 1}. {fact}"
        new_size = size + len(line) + bool(lines)
        if new_size > 8000:
            break
        size = new_size
        facts.append(fact)
        lines.append(line)
        sources.update(source.split("#", 1)[0] for source in edge["sources"])

    if not facts:
        return Answer(NOT_FOUND, refused=True)

    context = "\n".join(lines)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Дай короткий ответ по-русски только на заданный вопрос, опираясь на факты ниже. "
                    "FIXED_BY указывает на регламент, INDICATES — на отказавший узел. "
                    "Если спрашивают актуальную деталь, назови последнюю в цепочке REPLACED_BY. "
                    f"Если фактов для ответа нет, напиши: «{NOT_FOUND}»"
                ),
            },
            {"role": "user", "content": f"Факты:\n{context}\n\nВопрос: {question}"},
        ]
    )
    text = response.content.strip()
    if not text or "в базе знаний не найдено" in text.lower():
        return Answer(NOT_FOUND, refused=True)
    return Answer(text, sources=sorted(sources), facts=facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение

    partials = []
    sources = set()
    for community in kb.communities:
        response = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь на вопрос по одной сводке. Верни JSON с ответом answer и оценкой "
                        "полезности score от 0 до 10. Поставь 0, если сводка не помогает ответить."
                    ),
                },
                {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial = _PartialAnswer.model_validate_json(response.content, strict=True)
        except ValidationError:
            continue
        if not 0 < partial.score <= 10 or not partial.answer.strip():
            continue
        partials.append(partial.answer)

        for _, node in kb.graph.subgraph(community.nodes).nodes(data=True):
            sources.update(source.split("#", 1)[0] for source in node.get("sources", []))

    if not partials:
        return Answer(NOT_FOUND, refused=True)

    context = "\n\n".join(partials)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Собери ответ по-русски только из частичных ответов. "
                    f"Если в них нет ответа на вопрос, напиши: «{NOT_FOUND}»"
                ),
            },
            {"role": "user", "content": f"Частичные ответы:\n{context}\n\nВопрос: {question}"},
        ]
    )
    text = response.content.strip()
    if not text or "в базе знаний не найдено" in text.lower():
        return Answer(NOT_FOUND, refused=True)
    return Answer(text, sources=sorted(sources))
