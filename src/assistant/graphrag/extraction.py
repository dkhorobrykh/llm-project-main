"""Извлечение сущностей и связей из чанка. Требование FR-1."""

from typing import Literal

from pydantic import BaseModel, ValidationError

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

EntityType = Literal[*ENTITY_TYPES]
RelationType = Literal[*RELATION_SIGNATURES]


class _EntityData(BaseModel):
    type: EntityType
    name: str


class _RelationData(BaseModel):
    subject_type: EntityType
    subject: str
    type: RelationType
    object_type: EntityType
    object: str


class _ExtractionData(BaseModel):
    entities: list[_EntityData]
    relations: list[_RelationData]


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю

    result = ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)
    meanings = {
        "BELONGS_TO": "модель входит в линейку",
        "HAS_PART": "деталь установлена в модели",
        "IS_A": "деталь с этим номером относится к указанному виду узлов",
        "INDICATES": "код ошибки указывает на отказ узла",
        "FIXED_BY": "для устранения ошибки применяется регламент",
        "REPLACED_BY": "старую деталь заменили новой, от старой к новой",
        "SUPPLIED_BY": "деталь поставляет указанная компания",
        "FAILED": "в отчёте зафиксирован реальный отказ узла у модели, а не возможная поломка",
    }
    directions = "\n".join(
        f"{start} -{relation}-> {end}: {meanings[relation]}."
        for relation, (start, end) in RELATION_SIGNATURES.items()
    )
    part_example = "«AR-900: установлен компрессор P-9000» → Model:AR-900 -HAS_PART-> Part:P-9000.\n"
    if chunk.doc_id.startswith("manual_"):
        part_example = (
            "«AR-900: установлен компрессор P-9000» → две связи: "
            "Model:AR-900 -HAS_PART-> Part:P-9000 и Part:P-9000 -IS_A-> Component:компрессор.\n"
            "В списке узлов для каждой детали извлекай обе эти связи; SUPPLIED_BY их не заменяет.\n"
        )
    instructions = (
        "Извлеки только факты из документа и верни JSON со списками entities и relations.\n"
        f"Типы сущностей: {', '.join(ENTITY_TYPES)}.\n"
        "Model — код оборудования (AR-900), ProductLine — название линейки («Арктика»).\n"
        "В каждой связи subject — начало стрелки, object — её конец. Не меняй их местами.\n"
        f"Направления связей:\n{directions}\n"
        "Примеры:\n"
        f"{part_example}"
        "«E-90 — отказ компрессора» → ErrorCode:E-90 -INDICATES-> Component:компрессор.\n"
        "«Вместо P-9000 устанавливается P-9000B» → старая деталь в subject, новая в object:\n"
        '{"subject_type":"Part","subject":"P-9000","type":"REPLACED_BY",'
        '"object_type":"Part","object":"P-9000B"}.\n'
        "Не добавляй коды из примеров в результат.\n"
        "Для регламента только о плановых работах без кода ошибки верни пустые списки."
    )

    for attempt in range(2):
        if attempt:
            instructions += "\nИсправь формат: верни только JSON без пояснений."
        response = llm.chat(
            [{"role": "system", "content": instructions}, {"role": "user", "content": chunk.text}],
            json_schema=EXTRACTION_SCHEMA,
            max_tokens=2048,
        )
        try:
            data = _ExtractionData.model_validate_json(response.content)
        except ValidationError:
            continue
        break
    else:
        return result

    codes = set(find_codes(chunk.text))
    names = vocabulary()

    def checked_entity(kind: str, name: str) -> Entity | None:
        canonical = canonical_name(kind, name, names)
        if canonical is None or (kind in CODE_TYPES and canonical not in codes):
            return None
        return Entity(kind, canonical)

    for item in data.entities:
        entity = checked_entity(item.type, item.name)
        if entity is None:
            result.dropped += 1
        elif entity not in result.entities:
            result.entities.append(entity)

    for item in data.relations:
        subject = checked_entity(item.subject_type, item.subject)
        target = checked_entity(item.object_type, item.object)
        if subject is None or target is None:
            result.dropped += 1
            continue
        relation = Relation(subject, item.type, target)
        if not relation.matches_schema():
            result.dropped += 1
            continue
        result.relations.append(relation)
        for entity in (subject, target):
            if entity not in result.entities:
                result.entities.append(entity)

    return result
