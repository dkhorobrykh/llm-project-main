"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку

    groups = nx.community.louvain_communities(graph.to_undirected(), weight="weight", seed=42)
    return [Community(number, sorted(nodes)) for number, nodes in enumerate(groups)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку

    facts = []
    failures = {}
    for start, end, edge in graph.subgraph(community.nodes).edges(data=True):
        kind = edge["type"]
        weight = edge["weight"]
        facts.append(f"{start} -{kind}-> {end} (вес: {weight})")
        if kind == "FAILED":
            name = graph.nodes[end]["name"]
            failures[name] = failures.get(name, 0) + weight

    facts_text = "\n".join(facts)
    failures_text = "\n".join(f"{name}: {count}" for name, count in failures.items())
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Напиши сводку сообщества на русском, не больше 150 слов. "
                    "Опиши важные сущности, связи и частые отказы. "
                    "Используй только данные ниже и не пересчитывай готовые числа."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Узлы: {', '.join(community.nodes)}\n"
                    f"Связи:\n{facts_text}\n"
                    f"Сумма весов отказов по узлам:\n{failures_text}"
                ),
            },
        ]
    )
    return " ".join(response.content.split()[:150])
