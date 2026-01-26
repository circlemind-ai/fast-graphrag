# Metadata Filtering Example for fast-graphrag

"""
This example demonstrates how to use metadata filtering in fast-graphrag.
Metadata filtering allows you to filter query results based on document/chunk metadata.
"""

import os
import instructor
from fast_graphrag import GraphRAG, FilterOperator, MetadataFilter
from fast_graphrag._llm import OpenAILLMService, OpenAIEmbeddingService
import truststore
from dotenv import load_dotenv
truststore.inject_into_ssl()
load_dotenv()


# Example metadata filters:

# 1. Simple equality filter
filter_genre = MetadataFilter(
    field="genre",
    operator=FilterOperator.EQUALS,
    value="fiction"
)

# 2. Date range filter (greater than and less than)
filter_year_gt = MetadataFilter(
    field="year",
    operator=FilterOperator.GREATER_THAN,
    value=1800
)

filter_year_lt = MetadataFilter(
    field="year",
    operator=FilterOperator.LESS_THAN,
    value=1900
)

# 3. Check if a field exists
filter_has_author = MetadataFilter(
    field="author",
    operator=FilterOperator.EXISTS,
    value=None  # value not needed for EXISTS
)

# 4. Check if value is in a list
filter_category_in = MetadataFilter(
    field="genre",
    operator=FilterOperator.IN,
    value=["science", "technology", "engineering"]
)

# 5. String contains filter
filter_title_contains = MetadataFilter(
    field="title",
    operator=FilterOperator.CONTAINS,
    value="Python"
)


# Usage example with GraphRAG:
async def example_usage():
    """
    Example showing how to query with metadata filters
    """

    llm_service = OpenAILLMService(
            model="gpt-4.1",
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://eu.api.openai.com/v1",
            mode=instructor.Mode.JSON,
            client="openai",
        )

    embedding_service = OpenAIEmbeddingService(
            model="text-embedding-3-small",  # choose small/large per your cost/quality needs
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://eu.api.openai.com/v1",
            client="openai",
        )

       
    # Initialize GraphRAG (configure as needed)
   # Initialize GraphRAG
    grag = GraphRAG(
        working_dir="./book_database",
        domain="Literary analysis",
        entity_types=["Character", "Location", "Event", "Theme"],
        example_queries=[
            "What are the main themes in classic literature?",
            "Describe key characters in 19th century novels.",
            "How do settings influence the plots of famous books?"
        ],
         config=GraphRAG.Config(
                llm_service=llm_service,
                embedding_service=embedding_service,
            ),
    )
    
    # Insert books with metadata
    print("Inserting books...")
    
    books = [
        (
            """Ebenezer Scrooge was a miserly old man who lived in London.
            On Christmas Eve, he was visited by three ghosts who showed him
            his past, present, and future. This changed his heart.""",
            {
                "title": "A Christmas Carol",
                "author": "Charles Dickens",
                "year": 1843,
                "genre": "fiction",
                "setting": "London"
            }
        ),
        (
            """Elizabeth Bennet meets Mr. Darcy at a ball in Hertfordshire.
            Despite initial prejudice, they eventually fall in love.""",
            {
                "title": "Pride and Prejudice",
                "author": "Jane Austen",
                "year": 1813,
                "genre": "fiction",
                "setting": "England"
            }
        ),
        (
            """On the Origin of Species presents Darwin's theory of evolution
            through natural selection, based on observations from his voyage.""",
            {
                "title": "On the Origin of Species",
                "author": "Charles Darwin",
                "year": 1959,
                "genre": "science",
                "setting": "Various"
            }
        )
    ]
    
    for content, metadata in books:
        await grag.async_insert(content=content, metadata=metadata, show_progress=True)
    
    print("Books inserted successfully!\n")
    
    # Example 1: Query with no filters (returns all matching results)
    print("Example 1: No filters")
    print("-" * 50)
    response = await grag.async_query("What novels mention romance?")
    print(response.response)
    print()
    
    # Example 2: Query with date range filters
    print("Example 2: Books from 1800s")
    print("-" * 50)
    filters = [
        MetadataFilter(field="year", operator=FilterOperator.GREATER_THAN, value=1800),
        MetadataFilter(field="year", operator=FilterOperator.LESS_THAN, value=1900),
    ]
    
    # Pass filters through QueryParam
    from fast_graphrag import QueryParam
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("What novels are available?", params=params)
    print(response.response)
    print()
    
    # Example 3: Query with specific author filter
    print("Example 3: Books by Jane Austen")
    print("-" * 50)
    filters = [
        MetadataFilter(field="author", operator=FilterOperator.EQUALS, value="Jane Austen")
    ]
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("Tell me about the novels", params=params)
    print(response.response)
    print()
    
    # Example 4: Query with multiple conditions (AND logic)
    print("Example 4: Fiction books after 1900")
    print("-" * 50)
    filters = [
        MetadataFilter(field="genre", operator=FilterOperator.EQUALS, value="fiction"),
        MetadataFilter(field="year", operator=FilterOperator.GREATER_THAN, value=1900)
    ]
    params = QueryParam(metadata_filters=filters)
    response = await grag.async_query("What books are there?", params=params)
    print(response.response)

    print("Example 5: Books by either Dickens or Austen")
    print("-" * 50)
    filters = [
        MetadataFilter(
            field="author",
            operator=FilterOperator.IN,
            value=["Charles Dickens", "Jane Austen"]
        )
    ]
    params = QueryParam(metadata_filters=filters, with_references=True)
    response = await grag.async_query(
        "What are the themes in these books?",
        params=params
    )
    print(response.response)


    filters= [ MetadataFilter(field="title", operator=FilterOperator.CONTAINS, value="Origin")]

    print("Example 6: Books with titles containing 'Origin'")
    print("-" * 50)
    
    params = QueryParam(metadata_filters=filters, with_references=True)
    response = await grag.async_query(
        "What are the themes in these books?",
        params=params
    )
    print(response.response)






# Supported Filter Operators:
# - EQUALS: field == value
# - NOT_EQUALS: field != value
# - IN: field in value (value must be a list/tuple/set)
# - NOT_IN: field not in value
# - GREATER_THAN: field > value
# - LESS_THAN: field < value
# - GREATER_EQUAL: field >= value
# - LESS_EQUAL: field <= value
# - CONTAINS: value in field (works for strings, lists, tuples)
# - EXISTS: checks if field exists in metadata


if __name__ == "__main__":
    import asyncio
    asyncio.run(example_usage())
