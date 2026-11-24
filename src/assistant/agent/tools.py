"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


def _tool_schema(name: str, description: str, **properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
TOOL_SCHEMAS: list[dict] = [
    _tool_schema("search_knowledge", "Найти факт или актуальную замену детали.", question={"type": "string"}),
    _tool_schema("summarize_topic", "Ответить на обзорный вопрос по сводкам.", question={"type": "string"}),
    _tool_schema(
        "check_stock",
        "Узнать остаток детали на складе.",
        part_id={"type": "string"},
        warehouse={"type": "string", "enum": WAREHOUSES},
    ),
    _tool_schema("get_price", "Узнать цену детали в рублях.", part_id={"type": "string"}),
    _tool_schema(
        "create_service_order",
        "Создать заказ на деталь для указанной модели.",
        part_id={"type": "string"},
        warehouse={"type": "string", "enum": WAREHOUSES},
        qty={"type": "integer", "minimum": 1},
        model={"type": "string"},
    ),
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    # TODO: пять функций поверх local_search, global_search и клиента ERP
    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос."}
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос."}
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def part_code(part_id: str) -> str | None:
        code = normalize_code(part_id) if isinstance(part_id, str) else None
        return code if code and code.startswith("P-") else None

    def call_erp(method, *args) -> dict:
        try:
            return method(*args)
        except ErpNotFound as error:
            return {"error": f"В ERP нет данных: {error}"}
        except ErpRejected as error:
            return {"error": f"ERP отклонила запрос: {error}"}

    def check_stock(part_id: str, warehouse: str) -> dict:
        code = part_code(part_id)
        if code is None:
            return {"error": "Укажите номер детали вида P-1042 или P-1042B."}
        if warehouse not in WAREHOUSES:
            return {"error": "Укажите склад из списка."}
        return call_erp(erp.get_stock, code, warehouse)

    def get_price(part_id: str) -> dict:
        code = part_code(part_id)
        if code is None:
            return {"error": "Укажите номер детали вида P-1042 или P-1042B."}
        return call_erp(erp.get_price, code)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        code = part_code(part_id)
        if code is None:
            return {"error": "Укажите номер детали вида P-1042 или P-1042B."}
        if warehouse not in WAREHOUSES:
            return {"error": "Укажите склад из списка."}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество должно быть целым числом больше нуля."}
        if not isinstance(model, str) or not model.strip():
            return {"error": "Укажите модель оборудования."}
        return call_erp(erp.create_order, code, warehouse, qty, model)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
