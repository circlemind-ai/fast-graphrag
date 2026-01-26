from itertools import chain
from typing import Any, Dict, Iterable, List, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic._internal import _model_construction
from enum import Enum

####################################################################################################
# LLM Models
####################################################################################################


def _json_schema_slim(schema: dict[str, Any]) -> None:
    schema.pop("required")
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)


class _BaseModelAliasMeta(_model_construction.ModelMetaclass):
    def __new__(
        cls, name: str, bases: tuple[type[Any], ...], dct: Dict[str, Any], alias: Optional[str] = None, **kwargs: Any
    ) -> type:
        if alias:
            dct["__qualname__"] = alias
            name = alias
        return super().__new__(cls, name, bases, dct, json_schema_extra=_json_schema_slim, **kwargs)


class BaseModelAlias:
    class Model(BaseModel, metaclass=_BaseModelAliasMeta):
        @staticmethod
        def to_dataclass(pydantic: Any) -> Any:
            raise NotImplementedError

    def to_str(self) -> str:
        raise NotImplementedError


####################################################################################################
# LLM Dumping to strings
####################################################################################################


def dump_to_csv(
    data: Iterable[object],
    fields: List[str],
    separator: str = "\t",
    with_header: bool = False,
    **values: Dict[str, List[Any]],
) -> List[str]:
    rows = list(
        chain(
            (separator.join(chain(fields, values.keys())),) if with_header else (),
            chain(
                separator.join(
                    chain(
                        (str(getattr(d, field)).replace("\n", "  ").replace("\t", " ") for field in fields),
                        (str(v).replace("\n", "  ").replace("\t", " ") for v in vs),
                    )
                )
                for d, *vs in zip(data, *values.values())
            ),
        )
    )
    return rows


def dump_to_reference_list(data: Iterable[object], separator: str = "\n=====\n\n"):
    return [f"[{i + 1}]  {d}{separator}" for i, d in enumerate(data)]


####################################################################################################
# Response Models
####################################################################################################


class TAnswer(BaseModel):
    answer: str


class TEditRelation(BaseModel):
    ids: List[int] = Field(..., description="Ids of the facts that you are combining into one")
    description: str = Field(
        ..., description="Summarized description of the combined facts, in detail and comprehensive"
    )


class TEditRelationList(BaseModel):
    groups: List[TEditRelation] = Field(
        ...,
        description="List of new fact groups; include only groups of more than one fact",
        alias="grouped_facts",
    )


class TEntityDescription(BaseModel):
    description: str


class TQueryEntities(BaseModel):
    named: List[str] = Field(
        ...,
        description=("List of named entities extracted from the query"),
    )
    generic: List[str] = Field(
        ...,
        description=("List of generic entities extracted from the query"),
    )

    @field_validator("named", mode="before")
    @classmethod
    def uppercase_named(cls, value: List[str]):
        return [e.upper() for e in value] if value else value

    # @field_validator("generic", mode="before")
    # @classmethod
    # def uppercase_generic(cls, value: List[str]):
    #     return [e.upper() for e in value] if value else value


####################################################################################################
# Metadata Filter Models
####################################################################################################


class FilterOperator(str, Enum):
    """Supported metadata filter operators"""
    EQUALS = "eq"
    NOT_EQUALS = "ne"
    IN = "in"
    NOT_IN = "not_in"
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    GREATER_EQUAL = "gte"
    LESS_EQUAL = "lte"
    CONTAINS = "contains"
    EXISTS = "exists"


class MetadataFilter(BaseModel):
    """Represents a single metadata filter condition"""
    field: str = Field(..., description="The metadata field to filter on")
    operator: FilterOperator = Field(..., description="The comparison operator to use")
    value: Any = Field(default=None, description="The value to compare against (not needed for EXISTS operator)")
    
    class Config:
        use_enum_values = True

    def evaluate(self, metadata: Dict[str, Any]) -> bool:
        """Evaluate this filter against a metadata dictionary.
        
        Args:
            metadata: The metadata dictionary to test
            
        Returns:
            True if the metadata passes the filter, False otherwise
        """
        field_value = metadata.get(self.field)
        
        if self.operator == FilterOperator.EXISTS:
            return self.field in metadata
        
        # For all other operators, if field doesn't exist, return False
        if self.field not in metadata:
            return False
        
        if self.operator == FilterOperator.EQUALS:
            return field_value == self.value
        elif self.operator == FilterOperator.NOT_EQUALS:
            return field_value != self.value
        elif self.operator == FilterOperator.IN:
            return field_value in self.value if isinstance(self.value, (list, tuple, set)) else False
        elif self.operator == FilterOperator.NOT_IN:
            return field_value not in self.value if isinstance(self.value, (list, tuple, set)) else True
        elif self.operator == FilterOperator.GREATER_THAN:
            return field_value > self.value
        elif self.operator == FilterOperator.LESS_THAN:
            return field_value < self.value
        elif self.operator == FilterOperator.GREATER_EQUAL:
            return field_value >= self.value
        elif self.operator == FilterOperator.LESS_EQUAL:
            return field_value <= self.value
        elif self.operator == FilterOperator.CONTAINS:
            return self.value in field_value if isinstance(field_value, (str, list, tuple)) else False
        
        return False


def evaluate_metadata_filters(metadata: Dict[str, Any], filters: Optional[List[MetadataFilter]]) -> bool:
    """Evaluate multiple filters against metadata (AND logic).
    
    Args:
        metadata: The metadata dictionary to test
        filters: List of filters to evaluate (all must pass)
        
    Returns:
        True if metadata passes all filters, False otherwise
    """
    if not filters:
        return True
    
    return all(f.evaluate(metadata) for f in filters)
