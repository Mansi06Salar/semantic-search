
import json
import time

from google import genai
from google.genai import errors

from rag import load_index, answer_question


# Connect to Gemini using GEMINI_API_KEY
client = genai.Client()


class GeminiQuotaExceededError(Exception):
    """Raised when Gemini's API quota or rate limit is exhausted."""


def is_quota_error(error):
    """
    Check whether a Gemini API error indicates
    an exhausted quota or rate limit.
    """

    error_code = getattr(error, "code", None)
    status_code = getattr(error, "status_code", None)

    error_text = str(error).lower()

    return (
        error_code == 429
        or status_code == 429
        or "resource_exhausted" in error_text
        or "quota exceeded" in error_text
        or "rate limit" in error_text
    )


def print_quota_message():
    print(
        "\nGemini API quota or rate limit has been reached."
    )
    print(
        "The agent stopped safely without retrying."
    )
    print(
        "Please wait until the quota resets or check "
        "your Gemini API usage and limits."
    )


# Tools the agent can execute
def get_product_price():
    return "The product costs ₹999."


def get_delivery_time():
    return "The product will arrive in 3 days."


def search_knowledge_base(question, index, chunks):
    """
    Search the existing RAG knowledge base
    and return its answer to the agent.
    """

    try:
        result = answer_question(
            client,
            question,
            index,
            chunks,
            top_k=3,
        )

    except errors.APIError as error:
        if is_quota_error(error):
            raise GeminiQuotaExceededError(
                "Gemini quota exhausted during RAG."
            ) from error

        raise

    answer = result["answer"]
    found = result["found"]

    retrieved_chunks = result["retrieved_chunks"]

    source_ids = [
        chunk["chunk_id"]
        for chunk in retrieved_chunks
        if chunk.get("chunk_id") is not None
    ]

    source_text = (
        ", ".join(str(source_id) for source_id in source_ids)
        if source_ids
        else "No source chunks"
    )

    return (
        f"Knowledge-base answer: {answer}\n"
        f"Information found: {found}\n"
        f"Source chunks: {source_text}"
    )


# Registry of tools available to the agent
tool_registry = {
    "get_product_price": get_product_price,
    "get_delivery_time": get_delivery_time,
    "search_knowledge_base": search_knowledge_base,
}


# Parse and validate Gemini's action response
def parse_action_response(response_text):

    allowed_actions = set(tool_registry) | {
        "ask_user",
        "finish",
    }

    # Check for an empty response
    if not response_text:
        print("Gemini returned an empty response.")
        return "ask_user"

    try:
        # Convert JSON text into a Python object
        result = json.loads(response_text)

    except (json.JSONDecodeError, TypeError):
        print("Gemini returned an invalid JSON response.")
        return "ask_user"

    # Check whether the response is a JSON object
    if not isinstance(result, dict):
        print("Gemini returned an invalid JSON structure.")
        return "ask_user"

    # Extract the action
    action = result.get("action")

    # Validate the action
    if isinstance(action, str) and action in allowed_actions:
        return action

    print("Gemini returned an unexpected action.")
    return "ask_user"


# Ask Gemini to select the next action
def choose_action(goal, results, clarifications):

    prompt = f"""
You are the decision-maker for a simple AI agent.

User's original request:
{goal}

User's clarifications:
{clarifications}

Results collected so far:
{results}

Choose the next action based on the original request,
the clarifications, and the information already collected.

Available actions:

- get_product_price: retrieves the product price
- get_delivery_time: retrieves the delivery time
- search_knowledge_base: searches the provided documents
  for information relevant to the user's question
- ask_user: if the request cannot be handled by available tools
- finish: if all parts of the user's request are fulfilled

Use search_knowledge_base for questions about policies,
product information, or other facts that may be in the
provided knowledge base.

Do not select a tool if its information is already available
in the collected results.

Understand the user's request before selecting a tool.

If the request is too vague or ambiguous to identify
what information the user wants, choose ask_user.

For example:
- "What is the policy?" → ask_user
- "What is the return policy?" → search_knowledge_base
- "What is the product price?" → get_product_price

Important:
- Do not confuse an ambiguous question with missing
  information in the knowledge base.
- If the question is clear but the information is missing,
  choose search_knowledge_base.
- If the question is unclear, ask the user to clarify.

If the results contain:
"Information found: False"

or say that the information is not available in the
provided documents, choose finish.

Do not ask the user to clarify when the question is
already clear but the knowledge base lacks the answer.

Return only valid JSON.

Examples:
{{"action": "get_product_price"}}
{{"action": "get_delivery_time"}}
{{"action": "search_knowledge_base"}}
{{"action": "finish"}}

The action must be one of:
get_product_price, get_delivery_time,
search_knowledge_base, ask_user, finish
"""

    max_api_attempts = 3

    for attempt in range(1, max_api_attempts + 1):

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                },
            )

            # Validate Gemini's response using a separate function
            return parse_action_response(response.text)

        except errors.APIError as error:

            # Do not retry quota errors.
            if is_quota_error(error):
                print_quota_message()
                return "api_error"

            print(
                f"Gemini API error "
                f"(attempt {attempt}/{max_api_attempts})."
            )

            if attempt < max_api_attempts:
                print("Waiting 2 seconds before retrying...")
                time.sleep(2)

            else:
                print("Gemini is temporarily unavailable.")
                return "api_error"


# Generate final answer using collected tool results
def generate_final_answer(goal, tool_results, clarifications):

    prompt = f"""
You are a helpful assistant.

The user's original request was:
{goal}

The user's clarifications were:
{clarifications}

The tools returned these results:
{tool_results}

Answer the user's original request using the available results
and relevant clarifications.

Do not invent additional facts.
If some requested information is missing, clearly say so.
Keep the answer concise.
"""

    max_api_attempts = 3

    for attempt in range(1, max_api_attempts + 1):

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )

            if response.text:
                return response.text.strip()

            print("Gemini returned an empty response.")

        except errors.APIError as error:

            # Stop immediately if the quota is exhausted.
            if is_quota_error(error):
                print_quota_message()
                break

            print(
                "Gemini API error while generating the final answer "
                f"(attempt {attempt}/{max_api_attempts})."
            )

        if attempt < max_api_attempts:
            print("Retrying in 2 seconds...")
            time.sleep(2)

    return (
        "I retrieved the information, but couldn't generate a final "
        f"answer. Tool results: {tool_results}"
    )


def main():
    # Load the RAG knowledge base once at startup
    try:
        index, chunks = load_index()

    except Exception as error:
        print("Could not load the knowledge base.")
        print("Details:", error)
        return

    print(f"Loaded {index.ntotal} knowledge-base chunks.")

    # Agent configuration
    max_goal_attempts = 3
    max_tool_calls = 5

    # Store results from tool executions
    results = []

    # Store user clarifications separately
    clarifications = []

    # Track tools that have already executed
    executed_tools = set()

    goal_attempts = 0
    tool_calls = 0

    goal = input("What would you like the agent to do? ")

    # Main agent loop
    while True:

        # Ask Gemini to select the next action
        action = choose_action(
            goal,
            results,
            clarifications,
        )

        if action == "api_error":
            print(
                "Agent stopped safely because Gemini "
                "could not respond."
            )
            break

        if action == "finish":

            if results:
                final_answer = generate_final_answer(
                    goal,
                    "\n".join(results),
                    clarifications,
                )

                print("\nFinal answer:", final_answer)

            else:
                print("Agent has no tool results to provide.")

            break

        # Check the tool-call limit
        if tool_calls >= max_tool_calls:

            print("\nMaximum tool calls reached.")

            if results:
                final_answer = generate_final_answer(
                    goal,
                    "\n".join(results),
                    clarifications,
                )

                print("\nAvailable information:", final_answer)

            print(
                "Agent stopped because it reached "
                "its tool-call limit."
            )
            break

        # Prevent execution of an already-used tool
        if action in executed_tools:

            print(f"Repeated tool selection detected: {action}")
            print(
                "Agent stopped to prevent duplicate "
                "tool execution."
            )

            if results:
                final_answer = generate_final_answer(
                    goal,
                    "\n".join(results),
                    clarifications,
                )

                print("\nAvailable information:", final_answer)

            break

        if action == "ask_user":

            if goal_attempts < max_goal_attempts:
                goal_attempts += 1

                print(
                    "I need some clarification "
                    "about your request."
                )

                clarification = input(
                    "Please clarify your request: "
                )
                clarifications.append(clarification)

                continue

            print("Maximum clarification attempts reached.")
            print("Agent could not recognize the request.")
            break

        # Execute the selected tool using the tool registry
        tool_function = tool_registry.get(action)

        if tool_function is None:
            print("Unsupported action. Agent stopped safely.")
            break

        print("Agent decision:", action)

        try:
            # The knowledge-base tool needs the question,
            # FAISS index, and metadata chunks.
            if action == "search_knowledge_base":

                question = goal

                if clarifications:
                    question += (
                        "\nClarifications: "
                        + " ".join(clarifications)
                    )

                tool_result = tool_function(
                    question,
                    index,
                    chunks,
                )

            else:
                # Existing tools do not need arguments
                tool_result = tool_function()

        except GeminiQuotaExceededError:
            print_quota_message()
            print(
                "The knowledge-base search could not "
                "complete because of the API quota."
            )
            break

        except errors.APIError as error:
            print(
                "Gemini API request failed during "
                "tool execution."
            )
            print("Details:", error)
            print("Agent stopped safely.")
            break

        # Store the tool result
        results.append(tool_result)

        # Remember which tool was executed
        executed_tools.add(action)

        # Increase the tool-call counter
        tool_calls += 1

        print("Tool result:", tool_result)


if __name__ == "__main__":
    main()
