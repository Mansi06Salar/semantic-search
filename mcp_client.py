
import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Find the project folder automatically.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Use the Python interpreter from the MCP environment to run the server.
MCP_PYTHON = os.path.join(
    PROJECT_DIR,
    ".venv-mcp",
    "Scripts",
    "python.exe"
)

MCP_SERVER = os.path.join(PROJECT_DIR, "mcp_server.py")


async def main():
    # Tell the client how to launch the MCP server.
    server_params = StdioServerParameters(
        command=MCP_PYTHON,
        args=[MCP_SERVER],
    )

    # Start the server and establish communication.
    async with stdio_client(server_params) as (read, write):

        # Create an MCP session.
        async with ClientSession(read, write) as session:

            # Initialize the MCP connection.
            await session.initialize()

            print("Connected to MCP server successfully!")

            # Discover available tools.
            response = await session.list_tools()

            print("\nAvailable MCP tools:")

            for tool in response.tools:
                print(f"- {tool.name}: {tool.description}")

            # Call the product price tool.
            print("\nCalling get_product_price...")

            price_result = await session.call_tool(
                "get_product_price",
                arguments={}
            )

            print("Price result:")
            for item in price_result.content:
                if item.type == "text":
                    print(item.text)

            # Call the delivery time tool.
            print("\nCalling get_delivery_time...")

            delivery_result = await session.call_tool(
                "get_delivery_time",
                arguments={}
            )

            print("Delivery result:")
            for item in delivery_result.content:
                if item.type == "text":
                    print(item.text)


if __name__ == "__main__":
    asyncio.run(main())
