"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, WAREHOUSES
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

NOT_FOUND = "В базе знаний не найдено."
ERP_FAILED = "Данные ERP получить не удалось."
ORDER = "create_service_order"

_NUMBER = re.compile(r"(?<![\w.,-])-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?![\w-]|[.,]\d)")
_ORDER_ID = re.compile(r"\bSO-\d+\b", re.I)


def _amounts(text: str) -> tuple[set[str], set[str], set[str]]:
    prices, stocks, quantities = set(), set(), set()
    text = text.lower()
    for match in _NUMBER.finditer(text):
        number = "".join(match.group().split()).replace(",", ".")
        before = text[:match.start()].rstrip(" :—–*").rsplit(maxsplit=1)
        after = text[match.end():].lstrip(" *").split(maxsplit=1)
        label = before[-1] if before else ""
        unit = after[0].rstrip(".,:;!?)]»*") if after else ""

        if unit in {"руб", "рубль", "рубля", "рублей", "₽"} or label in {"цена", "стоимость"}:
            prices.add(number)
        elif label in {"остаток", "наличии"}:
            stocks.add(number)
        elif unit in {"шт", "штука", "штуки", "штук", "единица", "единицы", "единиц"}:
            stocks.add(number)
            quantities.add(number)
        elif label in {"заказ", "закажи", "закажите", "количество", "количестве"}:
            quantities.add(number)
        elif unit in {"деталь", "детали", "деталей"}:
            quantities.add(number)
    return prices, stocks, quantities


def _call_tool(tool: Callable[..., dict], args: dict) -> dict:
    for _ in range(3):
        try:
            return tool(**args)
        except ErpUnavailable:
            pass
    return {"error": ERP_FAILED}


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа
    messages = [
        {
            "role": "system",
            "content": (
                "Ты помощник диспетчера. Для конкретного вопроса по документам используй search_knowledge, "
                "для обзора — summarize_topic. Если номер детали неизвестен, сначала найди её в документах. "
                "Используй актуальную замену. За остатком и ценой обращайся в ERP; не путай ноль с отсутствием данных. "
                "Создавай заказ только если об этом прямо попросили, а не если спросили, какую деталь заказать. "
                "Не придумывай количество. Отвечай по-русски, только по вопросу и результатам действий. "
                "Цену пиши в рублях («руб.»), остаток — в штуках («шт.»). "
                f"Если данных нет, ответь: «{NOT_FOUND}»"
            ),
        },
        {"role": "user", "content": question},
    ]
    required = {item["function"]["name"]: set(item["function"]["parameters"]["required"]) for item in TOOL_SCHEMAS}
    steps = []
    found_results = []
    known_codes = set(find_codes(question))
    prices, stocks, order_quantities = _amounts(question)
    order_ids = set(_ORDER_ID.findall(question.upper()))

    def grounded(text: str) -> bool:
        answer_prices, answer_stocks, _ = _amounts(text)
        return (
            set(find_codes(text)) <= known_codes
            and set(_ORDER_ID.findall(text.upper())) <= order_ids
            and answer_prices <= prices
            and answer_stocks <= stocks
        )

    def finish(text: str, **flags) -> AgentResult:
        if any(step.error == ERP_FAILED for step in steps) and ERP_FAILED.lower() not in text.lower():
            text = f"{text} {ERP_FAILED}"
        sources = set()
        for result in found_results:
            sources.update(result.get("sources", []))
            order_id = result.get("order_id")
            if order_id and order_id not in text:
                text = f"{text} Заказ {order_id} создан."
        return AgentResult(text, steps=steps, sources=sorted(sources), **flags)

    while len(steps) < max_steps:
        reply = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(reply.as_message())
        if not reply.tool_calls:
            text = reply.content.strip()
            if not steps and "search_knowledge" in tools and (
                not text or "в базе знаний не найдено" in text.lower()
            ):
                args = {"question": question}
                result = _call_tool(tools["search_knowledge"], args)
                steps.append(ToolStep("search_knowledge", args, result=result, error=result.get("error")))
                if result.get("refused") or result.get("error"):
                    return finish(NOT_FOUND, refused=True)
                found_results.append(result)
                known_codes.update(find_codes(str(result)))
                text = result.get("answer", "").strip()
                messages.append({"role": "user", "content": f"Результат поиска по документам: {result}"})

            if not grounded(text):
                messages.append(
                    {"role": "user", "content": "Исправь ответ: оставь только подтверждённые коды, цены и остатки."}
                )
                text = llm.chat(messages).content.strip()
                if not grounded(text):
                    return finish(NOT_FOUND, refused=True)
            no_data = any(
                (step.result or {}).get("refused") or (step.error or "").startswith("В ERP нет данных:")
                for step in steps
            )
            if not text or "в базе знаний не найдено" in text.lower() or (no_data and not found_results):
                return finish(NOT_FOUND, refused=True)
            return finish(text)

        for call in reply.tool_calls:
            if len(steps) >= max_steps:
                break
            name = call.name
            args = call.arguments
            part = args.get("part_id")
            code = normalize_code(part) if isinstance(part, str) else None
            error = None
            if name not in tools or name not in required:
                error = "Неизвестный инструмент."
            elif args.keys() != required[name]:
                error = "Неверные аргументы инструмента."
            elif "part_id" in args and (not code or not code.startswith("P-") or code not in known_codes):
                error = "Номер детали не подтверждён. Сначала вызови search_knowledge."
            elif "warehouse" in args and args["warehouse"] not in WAREHOUSES:
                error = "Укажи допустимый склад."
            elif name == ORDER and (not isinstance(args["model"], str) or not args["model"].strip()):
                error = "Укажи модель оборудования."
            if error:
                steps.append(ToolStep(name, args, error=error))
                messages.append(tool_message(call, {"error": error}))
                continue

            if name == ORDER:
                qty = args["qty"]
                if type(qty) is not int or qty <= 0 or str(qty) not in order_quantities:
                    steps.append(ToolStep(name, args, error="В вопросе не указано это количество."))
                    return finish("Сколько штук заказать?")
                if not confirm:
                    steps.append(ToolStep(name, args, error="Требуется подтверждение."))
                    return finish(
                        f"Подтвердите заказ: {part}, количество {qty}, склад {args['warehouse']}.",
                        needs_confirmation=True,
                        pending_action={"tool": name, "args": args},
                    )

            # Шагов мало, поэтому повтор ищем прямо в списке уже сделанных вызовов.
            result = next(
                (step.result for step in steps if step.tool == name and step.args == args and step.result is not None),
                None,
            )
            if result is None:
                result = _call_tool(tools[name], args)
                if "error" not in result and not result.get("refused"):
                    found_results.append(result)
                    known_codes.update(find_codes(str(result)))
                    if type(result.get("price_rub")) is int:
                        prices.add(str(result["price_rub"]))
                    if name == "check_stock" and type(result.get("qty")) is int:
                        stocks.add(str(result["qty"]))
                    if result.get("order_id"):
                        order_ids.add(result["order_id"].upper())
            steps.append(ToolStep(name, args, result=result, error=result.get("error")))
            messages.append(tool_message(call, result))

    found = []
    for result in found_results:
        if result.get("answer"):
            found.append(result["answer"])
        if "price_rub" in result:
            found.append(f"{result['part_id']}: цена {result['price_rub']} руб.")
        if "qty" in result and "warehouse" in result and "order_id" not in result:
            found.append(f"{result['part_id']}, склад {result['warehouse']}: остаток {result['qty']} шт.")
    found.append("Работа прервана: достигнут предел шагов.")
    return finish(" ".join(found))
