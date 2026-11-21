"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен

    graph = nx.DiGraph()

    def add_entity(entity, source):
        node = entity.node_id
        if node not in graph:
            graph.add_node(node, type=entity.type, name=entity.name, sources=[])
        sources = graph.nodes[node]["sources"]
        if source not in sources:
            sources.append(source)

    for result in results:
        source = result.chunk_id
        for entity in result.entities:
            add_entity(entity, source)

        for relation in result.relations:
            if not relation.matches_schema():
                continue
            add_entity(relation.subject, source)
            add_entity(relation.object, source)
            start = relation.subject.node_id
            end = relation.object.node_id
            if not graph.has_edge(start, end):
                graph.add_edge(start, end, type=relation.type, sources=[])
            edge = graph.edges[start, end]
            if source not in edge["sources"]:
                edge["sources"].append(source)
            edge["weight"] = len(edge["sources"])

    conflicts = 0
    for start, end in list(graph.edges):
        if start >= end or not graph.has_edge(end, start):
            continue
        forward = graph.edges[start, end]
        backward = graph.edges[end, start]
        if forward["type"] != "REPLACED_BY" or backward["type"] != "REPLACED_BY":
            continue
        conflicts += 1
        if forward["weight"] <= backward["weight"]:
            graph.remove_edge(start, end)
        if backward["weight"] <= forward["weight"]:
            graph.remove_edge(end, start)

    graph.graph["conflicts"] = conflicts
    return graph
