import os

from google import genai
from google.genai import types


def get_return_period():
    """Returns the return period for products."""
    return "Products can be returned within 30 days."


def get_shipping_time():
    """Returns the usual shipping time for orders."""
    return "Orders are usually shipped within 3 business days."


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set."
        )

    client = genai.Client(
        api_key=api_key
    )

    tools = [
        get_return_period,
        get_shipping_time,
    ]

    question = input("Ask a question: ")

    config = types.GenerateContentConfig(
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )

    # Step 1: Ask Gemini what it wants to do
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=question,
        config=config,
    )

    function_call = None

    for part in response.candidates[0].content.parts:
        if part.function_call:
            function_call = part.function_call
            break

    if not function_call:
        print("\nGemini answered directly:")
        print(response.text)
        return

    # Step 2: Our application sees the requested tool
    print("\nTool requested:", function_call.name)
    print("Arguments:", function_call.args)

    # Step 3: Our application executes the tool
    if function_call.name == "get_return_period":
        tool_result = get_return_period()

    elif function_call.name == "get_shipping_time":
        tool_result = get_shipping_time()

    else:
        tool_result = "Unknown tool."

    print("Tool result:", tool_result)

    # Step 4: Send the tool result back to Gemini
    tool_response = types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(
                name=function_call.name,
                response={
                    "result": tool_result
                },
            )
        ],
    )

    final_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            question,
            response.candidates[0].content,
            tool_response,
        ],
        config=config,
    )

    # Step 5: Gemini produces the final answer
    print("\nFinal answer:")
    print(final_response.text)


if __name__ == "__main__":
    main()