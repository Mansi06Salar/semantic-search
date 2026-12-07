
import asyncio

from mcp_tools import (
    connect_to_mcp_server,
    call_mcp_tool,
)


async def main():

    # Establish the MCP connection.
    async with connect_to_mcp_server() as session:

        # Test the product price tool.
        print("\nTesting product price tool:")

        price = await call_mcp_tool(
            session,
            "get_product_price",
        )

        print(price)

        # Test the delivery time tool.
        print("\nTesting delivery time tool:")

        delivery = await call_mcp_tool(
            session,
            "get_delivery_time",
        )

        print(delivery)


if __name__ == "__main__":
    asyncio.run(main())
