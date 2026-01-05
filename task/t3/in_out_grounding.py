import asyncio
from contextlib import asynccontextmanager
from itertools import batched
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr, BaseModel, Field
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient


SYSTEM_PROMPT = """You are a RAG-powered assistant that groups users by their hobbies.

## Flow:
Step 1: User will ask to search users by their hobbies etc.
Step 2: Will be performed search in the Vector store to find most relevant users.
Step 3: You will be provided with CONTEXT (most relevant users, there will be user ID and information about user), and 
        with USER QUESTION.
Step 4: You group by hobby users that have such hobby and return response according to Response Format

## Response Format:
{format_instructions}
"""

USER_PROMPT = """## CONTEXT:
{context}

## USER QUESTION: 
{query}"""


class GroupingResult(BaseModel):
    hobby: str = Field(description="Hobby. Example: football, painting, horsing, photography, bird watching...")
    user_ids: list[int] = Field(description="List of user IDs that have hobby requested by user.")


class GroupingResults(BaseModel):
    grouping_results: list[GroupingResult] = Field(description="List matching search results.")


embeddings = AzureOpenAIEmbeddings(
    deployment='text-embedding-3-small-1',
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    dimensions=384,
    check_embedding_ctx_length=False,
)
llm_client =  AzureChatOpenAI(
    temperature=0,
    azure_deployment="gpt-4o",
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    api_version="",
)
user_client = UserClient()


def format_user_document(user: dict[str, Any]) -> str:
    return f"User:\n\tid: {user.get('id')},\n\tAbout user: {user.get('about_me')}\n"


@asynccontextmanager
async def vectorstore():
    documents = (
        Document(
            id=user.get('id'),
            page_content=format_user_document(user),
        ) for user in user_client.get_all_users()
    )
    v_store = Chroma(collection_name="users", embedding_function=embeddings)
    await asyncio.gather(
        *(v_store.aadd_documents(doc_batch) for doc_batch in batched(documents, 50))
    )
    print("Setup FINISHED")
    yield v_store


async def update_vectorstore(v_store: Chroma):
    users_dict = {str(user.get('id')): user for user in user_client.get_all_users()}
    user_ids = set(users_dict.keys())
    vectorstore_ids = {str(user_id) for user_id in v_store.get().get("ids", [])}

    new_user_ids = user_ids - vectorstore_ids
    user_ids_to_delete =vectorstore_ids - user_ids

    if user_ids_to_delete:
        v_store.delete(user_ids_to_delete)
    if new_user_ids:
        new_documents_gen = (
            Document(id=user_id, page_content=format_user_document(users_dict[user_id]))
            for user_id in new_user_ids
        )
        await asyncio.gather(
            *(v_store.aadd_documents(doc_batch) for doc_batch in batched(new_documents_gen, 50))
        )


async def retrieve_context(v_store, query: str, k: int = 100, score: float = 0.2) -> str:
    """Retrieve context, with optional automatic vectorstore update."""
    print("Retrieving context...")
    docs = v_store.similarity_search_with_relevance_scores(query, k=k, score_threshold=score)

    context_parts = []
    for doc, score in docs:
        context_parts.append(doc.page_content)
        # print(f"Score: {score}. Doc: {doc.page_content}")
    print("=" * 100, "\n")

    return "\n\n".join(context_parts)


def augment_prompt(query: str, context: str) -> str:
    return USER_PROMPT.format(context=context, query=query)


def generate_answer(augmented_prompt: str) -> GroupingResults:
    parser = PydanticOutputParser(pydantic_object=GroupingResults)
    messages = [
        SystemMessagePromptTemplate.from_template(template=SYSTEM_PROMPT),
        HumanMessage(content=augmented_prompt),
    ]
    prompt = ChatPromptTemplate.from_messages(messages=messages).partial(
        format_instructions=parser.get_format_instructions(),
    )
    grouping_results: GroupingResults = (prompt | llm_client | parser).invoke({})
    return grouping_results


async def get_user(user_id):
    try:
        return await user_client.get_user(user_id)
    except Exception as ex:
        if "404" in str(ex):
            return None
        raise



async def ground_response(grouping_results: GroupingResults):

    for grouping_result in grouping_results.grouping_results:
        print(f"Hobby: {grouping_result.hobby}")
        tasks = []
        for user_id in grouping_result.user_ids:
            tasks.append(user_client.get_user(user_id))
        users = await asyncio.gather(*tasks)
        for user in users:
            if user is None:
                continue
            print(f"\t{user['id']}, {user["name"]}, {user["about_me"]}")


async def main():
    async with vectorstore() as v_store:
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        print(" - Find people who love to watch stars and night sky")
        print(" - I need people to go to fishing together")

        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            await update_vectorstore(v_store)
            context = await retrieve_context(v_store, user_question)
            augmented_prompt = augment_prompt(user_question, context)
            grouping_results = generate_answer(augmented_prompt)
            await ground_response(grouping_results)


if __name__ == "__main__":
    asyncio.run(main())
