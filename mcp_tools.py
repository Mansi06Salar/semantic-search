
import os

from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Find the project directory automatically.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


# Use the Python interpreter from the MCP environment.
MCP_PYTHON = os.path.join(
    PROJECT_DIR,
    ".venv-mcp",
    "Scripts",
    "python.exe",
)


# Locate the MCP server file.
MCP_SERVER = os.path.join(
    PROJECT_DIR,
    "mcp_server.py",
)


@asynccontextmanager
async def connect_to_mcp_server():
    """
    Start the MCP server and provide an active
    client session to the agent.
    """

    server_params = StdioServerParameters(
        command=MCP_PYTHON,
        args=[MCP_SERVER],
    )

    # Start the server and establish communication.
    async with stdio_client(server_params) as (read, write):

        # Create the client session.
        async with ClientSession(read, write) as session:

            # Initialize the MCP connection.
            await session.initialize()

            print("Connected to MCP server successfully!")

            # Keep the connection active while the
            # caller uses this session.
            yield session


async def call_mcp_tool(session, tool_name):
    """
    Execute an MCP tool and return its text result.
    """

    result = await session.call_tool(
        tool_name,
        arguments={},
    )

    # Check whether the MCP server reported an error.
    if result.is_error:
        raise RuntimeError(
            f"MCP tool '{tool_name}' failed."
        )

    # Extract text from the returned content.
    text_results = [
        item.text
        for item in result.content
        if item.type == "text"
    ]

    if not text_results:
        raise RuntimeError(
            f"MCP tool '{tool_name}' returned no text."
        )

    return "\n".join(text_results)
