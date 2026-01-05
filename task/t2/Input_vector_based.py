import asyncio
from itertools import batched
from typing import Any, Iterable, Generator
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient


SYSTEM_PROMPT = """\
The user message will provide rag context that is retrieved based on user question.
You need to answer to user based on provided context.
"""

USER_PROMPT = """\
## RAG Context:
{context}

## USER QUESTION: 
{query}
"""


user_client = UserClient()


def format_user_document(user: dict[str, Any]) -> str:
    def parse_dict(d: dict, tab_number: int = 0) -> Generator[str, None, None]:
        for k, v in d.items():
            if isinstance(v, dict):
                yield f"{k}:"
                yield from parse_dict(v, tab_number + 1)
            else:
                yield f"{"\t" * tab_number}{k}: {v}"
        if tab_number == 0:
            yield "-" * 100

    return "\n".join(row for row in parse_dict(user))


class UserRAG:
    def __init__(self, embeddings: AzureOpenAIEmbeddings, llm_client: AzureChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        def get_documents():
            for user in user_client.get_all_users():
                yield Document(format_user_document(user))

        self.vectorstore = await self._create_vectorstore_with_batching(get_documents())

        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: Iterable[Document], batch_size: int = 100):
        tasks = []
        for batch in batched(documents, batch_size):
            tasks.append(FAISS.afrom_documents(batch, self.embeddings))
        gathered_tasks = await asyncio.gather(*tasks)
        vectorstore = gathered_tasks[0]
        for vs in gathered_tasks[1:]:
            vectorstore.merge_from(vs)
        return vectorstore


    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        context_parts = []
        result = self.vectorstore.similarity_search_with_relevance_scores(query, k, score_threshold=score)
        for doc, score in result:
            context_parts.append(doc.page_content)
            # print(score, doc)
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(query=query, context=context)

    def generate_answer(self, augmented_prompt: str) -> str:
        messages = [
            SystemMessage(SYSTEM_PROMPT),
            HumanMessage(augmented_prompt),
        ]
        response = self.llm_client.invoke(messages)
        return response.content


async def main():
    embeddings = AzureOpenAIEmbeddings(
        deployment="text-embedding-3-small-1",
        azure_endpoint=DIAL_URL,
        api_key=SecretStr(API_KEY),
    )
    llm_client =  AzureChatOpenAI(
        temperature=0,
        azure_deployment="gpt-4o",
        azure_endpoint=DIAL_URL,
        api_key=SecretStr(API_KEY),
        api_version="",
    )

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = rag.generate_answer(augmented_prompt)
            print(answer)


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce