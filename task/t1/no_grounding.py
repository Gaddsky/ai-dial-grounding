import asyncio
from itertools import batched
from typing import Any, Generator, Iterable
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient


BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }


client = AzureChatOpenAI(
    temperature=0.0,
    azure_deployment='gpt-4o',
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    api_version="",
)
token_tracker = TokenTracker()
user_client = UserClient()


def join_context(context: Iterable[dict[str, Any]]) -> str:
    def parse_dict(d: dict, tab_number: int = 0) -> Generator[str, None, None]:
        for k, v in d.items():
            if isinstance(v, dict):
                yield f"{k}:"
                yield from parse_dict(v, tab_number + 1)
            else:
                yield f"{"\t"*tab_number}{k}: {v}"
        if tab_number == 0:
            yield "-"*100

    return "\n".join(row for entry in context for row in parse_dict(entry))


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")
    messages = [
        SystemMessage(system_prompt),
        HumanMessage(user_message),
    ]
    response = await client.ainvoke(messages)
    token_tracker.add_tokens(response.response_metadata["token_usage"]["total_tokens"])
    print(token_tracker.get_summary(), "\n", response.content)
    return response.content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if user_question:
        print("\n--- Searching user database ---")

        all_users = user_client.get_all_users()
        tasks = []
        for user_batch in batched(all_users, 100):
            batch_string = join_context(user_batch)
            task = generate_response(
                BATCH_SYSTEM_PROMPT,
                USER_PROMPT.format(context=batch_string, query=user_question)
            )
            tasks.append(task)

        gathered_tasks = await asyncio.gather(*tasks)
        results = list(filter(lambda s: s != "NO_MATCHES_FOUND", gathered_tasks))
        print(results)

        if not results:
            print("No users found matching")
            print(token_tracker.get_summary())
            return
        combined_result = "\n\n".join(results)
        final_response = await generate_response(
            FINAL_SYSTEM_PROMPT,
            USER_PROMPT.format(context=combined_result, query=user_question)
        )
        print("#"*100)
        print(final_response)
        print("*"*100)
        print(token_tracker.get_summary())


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation