<h1 align="center">
  <img width="800" src="banner.png" alt="circlemind fast-graphrag">
</h1>
<h4 align="center">
  <a href="https://github.com/circlemind-ai/fast-graphrag/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="fast-graphrag is released under the MIT license." alt="Fast GraphRAG by Circlemind"/>
  </a>
  <a href="https://github.com/circlemind-ai/fast-graphrag/blob/main/CONTRIBUTING.md">
    <img src="https://img.shields.io/badge/PRs-Welcome-brightgreen" alt="PRs welcome!" />
  </a>
  <a href="https://circlemind.co">
    <img src="https://img.shields.io/badge/Project-Page-Green" alt="Circlemind Page" />
  </a>
  <img src="https://img.shields.io/badge/python->=3.10.1-blue">
</h4>
<p align="center">
  <p align="center"><b>Streamlined and promptable Fast GraphRAG framework designed for interpretable, high-precision, agent-driven retrieval workflows. </b> </p>
</p>

<h4 align="center">
  <a href="#install">Install</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="https://discord.gg/DvY2B8u4sA">Community</a> |
  <a href="https://github.com/circlemind-ai/fast-graphrag/issues/new?assignees=&labels=&projects=&template=%F0%9F%90%9E-bug-report.md&title=">Report Bug</a> |
  <a href="https://github.com/circlemind-ai/fast-graphrag/issues/new?assignees=&labels=&projects=&template=%F0%9F%92%A1-feature-request.md&title=">Request Feature</a>
</h4>

> [!NOTE]
> Using *The Wizard of Oz*, `fast-graphrag` costs $0.08 vs. `graphrag` $0.48 — **a 6x costs saving** that further improves with data size and number of insertions.

## Features

- **Interpretable and Debuggable Knowledge:** Graphs offer a human-navigable view of knowledge that can be queried, visualized, and updated.
- **Fast, Low-cost, and Efficient:** Designed to run at scale without heavy resource or cost requirements.
- **Dynamic Data:** Automatically generate and refine graphs to best fit your domain and ontology needs.
- **Incremental Updates:** Supports real-time updates as your data evolves.
- **Intelligent Exploration:** Leverages PageRank-based graph exploration for enhanced accuracy and dependability.
- **Asynchronous & Typed:** Fully asynchronous, with complete type support for robust and predictable workflows.

Fast GraphRAG is built to fit seamlessly into your retrieval pipeline, giving you the power of advanced RAG, without the overhead of building and designing agentic workflows.

## Install

**Install from source (recommended for best performance)**

```bash
# clone this repo first
cd fast_graphrag
poetry install
```

**Install from PyPi (recommended for stability)**

```bash
pip install fast-graphrag
```

## Quickstart

Set the OpenAI API key in the environment:

```bash
export OPENAI_API_KEY="sk-..."
```

Download a copy of *A Christmas Carol* by Charles Dickens:

```bash
curl https://raw.githubusercontent.com/circlemind-ai/fast-graphrag/refs/heads/main/mock_data.txt > ./book.txt
```

Optional: Set the limit for concurrent requests to the LLM (i.e., to control the number of tasks processed simultaneously by the LLM, this is helpful when running local models)
```bash
export CONCURRENT_TASK_LIMIT=8
```

Use the Python snippet below:

```python
from fast_graphrag import GraphRAG

DOMAIN = "Analyze this story and identify the characters. Focus on how they interact with each other, the locations they explore, and their relationships."

EXAMPLE_QUERIES = [
    "What is the significance of Christmas Eve in A Christmas Carol?",
    "How does the setting of Victorian London contribute to the story's themes?",
    "Describe the chain of events that leads to Scrooge's transformation.",
    "How does Dickens use the different spirits (Past, Present, and Future) to guide Scrooge?",
    "Why does Dickens choose to divide the story into \"staves\" rather than chapters?"
]

ENTITY_TYPES = ["Character", "Animal", "Place", "Object", "Activity", "Event"]

grag = GraphRAG(
    working_dir="./book_example",
    domain=DOMAIN,
    example_queries="\n".join(EXAMPLE_QUERIES),
    entity_types=ENTITY_TYPES
)

with open("./book.txt") as f:
    grag.insert(f.read())

print(grag.query("Who is Scrooge?").response)
```

The next time you initialize fast-graphrag from the same working directory, it will retain all the knowledge automatically.

## Examples
Please refer to the `examples` folder for a list of tutorials on common use cases of the library:
- `custom_llm.py`: a brief example on how to configure fast-graphrag to run with different OpenAI API compatible language models and embedders;
- `checkpointing.ipynb`: a tutorial on how to use checkpoints to avoid irreversible data corruption;
- `query_parameters.ipynb`: a tutorial on how to use the different query parameters. In particular, it shows how to include references to the used information in the provided answer (using the `with_references=True` parameter). 

## Contributing

Whether it's big or small, we love contributions. Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are greatly appreciated. Check out our [guide](https://github.com/circlemind-ai/fast-graphrag/blob/main/CONTRIBUTING.md) to see how to get started.

Not sure where to get started? You can join our [Discord](https://discord.gg/DvY2B8u4sA) and ask us any questions there.

## Philosophy

Our mission is to increase the number of successful GenAI applications in the world. To do that, we build memory and data tools that enable LLM apps to leverage highly specialized retrieval pipelines without the complexity of setting up and maintaining agentic workflows.

Fast GraphRAG currently exploit the personalized pagerank algorithm to explore the graph and find the most relevant pieces of information to answer your query. For an overview on why this works, you can check out the HippoRAG paper [here](https://arxiv.org/abs/2405.14831).

## Open-source or Managed Service

This repo is under the MIT License. See [LICENSE.txt](https://github.com/circlemind-ai/fast-graphrag/blob/main/LICENSE) for more information.

The fastest and most reliable way to get started with Fast GraphRAG is using our managed service. Your first 100 requests are free every month, after which you pay based on usage.

<h1 align="center">
  <img width="800" src="demo.gif" alt="circlemind fast-graphrag demo">
</h1>

To learn more about our managed service, [book a demo](https://circlemind.co/demo) or see our [docs](https://docs.circlemind.co/quickstart).


# Metadata Filtering in fast-graphrag

## Overview

Metadata filtering allows you to filter query results based on document and chunk-level metadata. This feature enables you to narrow down search results to specific subsets of your data based on attributes like date ranges, categories, authors, or any custom metadata fields.

## How It Works

### Metadata Flow

1. **Document Level**: When inserting documents, you provide metadata as a dictionary
2. **Chunk Level**: During chunking, metadata is automatically inherited from documents to chunks
3. **Entity Level**: When entities are extracted from chunks, they inherit the metadata from their source chunks
4. **Query Time**: Filters are applied during vector search to only return entities matching the criteria

### Architecture

```
Document (with metadata)
    ↓ (chunking)
Chunks (inherit metadata)
    ↓ (entity extraction)
Entities (inherit chunk metadata)
    ↓ (vector search with filters)
Filtered Results
```

## Usage

### Basic Example

```python
from fast_graphrag import GraphRAG, FilterOperator, MetadataFilter, QueryParam

# Initialize GraphRAG
grag = GraphRAG(
    working_dir="./workspace",
    domain="Document Analysis",
    example_queries="What documents are available?",
    entity_types=["DOCUMENT", "AUTHOR", "TOPIC"]
)

# Insert documents with metadata
documents = [
    "Document content 1...",
    "Document content 2...",
]

metadata = [
    {"year": 2020, "category": "research", "author": "John Doe"},
    {"year": 2021, "category": "tutorial", "author": "Jane Smith"},
]

await grag.async_insert(documents, metadata=metadata)

# Query with metadata filters
filters = [
    MetadataFilter(field="year", operator=FilterOperator.GREATER_THAN, value=2020),
    MetadataFilter(field="category", operator=FilterOperator.EQUALS, value="tutorial")
]

params = QueryParam(metadata_filters=filters)
response = await grag.async_query("What information is available?", params=params)
```

## Filter Operators

### Comparison Operators

- **EQUALS** (`eq`): Field equals value
  ```python
  MetadataFilter(field="status", operator=FilterOperator.EQUALS, value="published")
  ```

- **NOT_EQUALS** (`ne`): Field does not equal value
  ```python
  MetadataFilter(field="status", operator=FilterOperator.NOT_EQUALS, value="draft")
  ```

- **GREATER_THAN** (`gt`): Field is greater than value
  ```python
  MetadataFilter(field="year", operator=FilterOperator.GREATER_THAN, value=2020)
  ```

- **LESS_THAN** (`lt`): Field is less than value
  ```python
  MetadataFilter(field="year", operator=FilterOperator.LESS_THAN, value=2025)
  ```

- **GREATER_EQUAL** (`gte`): Field is greater than or equal to value
  ```python
  MetadataFilter(field="rating", operator=FilterOperator.GREATER_EQUAL, value=4.0)
  ```

- **LESS_EQUAL** (`lte`): Field is less than or equal to value
  ```python
  MetadataFilter(field="price", operator=FilterOperator.LESS_EQUAL, value=100.0)
  ```

### Collection Operators

- **IN**: Field value is in the provided list
  ```python
  MetadataFilter(field="category", operator=FilterOperator.IN, value=["tech", "science", "ai"])
  ```

- **NOT_IN**: Field value is not in the provided list
  ```python
  MetadataFilter(field="status", operator=FilterOperator.NOT_IN, value=["archived", "deleted"])
  ```

### String Operators

- **CONTAINS**: Value is contained in the field (works for strings, lists, tuples)
  ```python
  MetadataFilter(field="tags", operator=FilterOperator.CONTAINS, value="python")
  ```

### Existence Operators

- **EXISTS**: Checks if the field exists in metadata
  ```python
  MetadataFilter(field="verified", operator=FilterOperator.EXISTS, value=None)
  ```

## Multiple Filters (AND Logic)

All filters in a list are combined with AND logic, meaning all conditions must be met:

```python
filters = [
    MetadataFilter(field="year", operator=FilterOperator.GREATER_THAN, value=2020),
    MetadataFilter(field="year", operator=FilterOperator.LESS_THAN, value=2024),
    MetadataFilter(field="category", operator=FilterOperator.EQUALS, value="research")
]
# Returns only items where: year > 2020 AND year < 2024 AND category == "research"
```

## Complete Example: Book Library

```python
import asyncio
from fast_graphrag import GraphRAG, FilterOperator, MetadataFilter, QueryParam

async def main():
    # Initialize
    grag = GraphRAG(
        working_dir="./book_library",
        domain="Literature Analysis",
        example_queries="What books discuss specific themes?",
        entity_types=["BOOK", "AUTHOR", "CHARACTER", "THEME"]
    )
    
    # Insert books with rich metadata
    books = [
        "Pride and Prejudice explores themes of love, class, and society in Regency England.",
        "1984 depicts a dystopian future with totalitarian surveillance and thought control.",
        "To Kill a Mockingbird addresses racial injustice in the American South."
    ]
    
    metadata = [
        {
            "title": "Pride and Prejudice",
            "author": "Jane Austen",
            "year": 1813,
            "genre": "romance",
            "setting": "England",
            "themes": ["love", "class", "marriage"]
        },
        {
            "title": "1984",
            "author": "George Orwell",
            "year": 1949,
            "genre": "dystopian",
            "setting": "Oceania",
            "themes": ["surveillance", "totalitarianism", "freedom"]
        },
        {
            "title": "To Kill a Mockingbird",
            "author": "Harper Lee",
            "year": 1960,
            "genre": "drama",
            "setting": "Alabama",
            "themes": ["justice", "racism", "morality"]
        }
    ]
    
    await grag.async_insert(books, metadata=metadata)
    
    # Query 1: 19th century books
    filters = [
        MetadataFilter(field="year", operator=FilterOperator.GREATER_EQUAL, value=1800),
        MetadataFilter(field="year", operator=FilterOperator.LESS_THAN, value=1900)
    ]
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("What themes are explored?", params=params)
    print(f"19th Century Books:\n{response.response}\n")
    
    # Query 2: Books about specific themes
    filters = [
        MetadataFilter(field="themes", operator=FilterOperator.CONTAINS, value="justice")
    ]
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("Tell me about the books", params=params)
    print(f"Books about Justice:\n{response.response}\n")
    
    # Query 3: Books by setting
    filters = [
        MetadataFilter(field="setting", operator=FilterOperator.EQUALS, value="England")
    ]
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("What books are there?", params=params)
    print(f"Books set in England:\n{response.response}\n")

if __name__ == "__main__":
    asyncio.run(main())
```

## Performance Considerations

1. **Filtering Overhead**: When filters are applied, the system fetches 10x more candidates from the vector store to account for filtering, then applies filters to return the requested number of results.

2. **Metadata Storage**: Metadata is stored alongside embeddings in the vector storage, so there's minimal overhead for storing and retrieving metadata.

3. **Filter Selectivity**: More selective filters (fewer results) are processed more efficiently than filters that match most documents.

## Best Practices

1. **Consistent Metadata Schema**: Use consistent field names and types across all documents
2. **Index Important Fields**: Design your metadata schema with filtering in mind
3. **Combine Semantic + Metadata**: Use both semantic search and metadata filtering for best results
4. **Test Filter Performance**: Monitor query performance when using multiple filters

## Limitations

1. **AND Logic Only**: Currently only supports AND logic between multiple filters (no OR support)
2. **No Nested Filters**: Filters work on top-level metadata fields only
3. **Type Matching**: Comparison operators require compatible types (e.g., can't compare string to number)

## Troubleshooting

**No results returned with filters:**
- Verify metadata is being stored correctly during insert
- Check that filter field names match metadata keys exactly
- Ensure filter values match the data types in metadata

**Unexpected results:**
- Remember all filters use AND logic
- Check if metadata was properly inherited from documents to chunks

## API Reference

### MetadataFilter

```python
class MetadataFilter(BaseModel):
    field: str          # The metadata field to filter on
    operator: FilterOperator  # The comparison operator
    value: Any         # The value to compare (not needed for EXISTS)
```

### FilterOperator

```python
class FilterOperator(str, Enum):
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
```

### QueryParam

```python
@dataclass
class QueryParam:
    with_references: bool = False
    only_context: bool = False
    entities_max_tokens: int = 4000
    relations_max_tokens: int = 3000
    chunks_max_tokens: int = 9000
    metadata_filters: Optional[List[MetadataFilter]] = None  # NEW
```
