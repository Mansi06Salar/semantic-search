
from mcp.server import MCPServer


# Create the MCP server
mcp = MCPServer("Ecommerce Tools Server")


@mcp.tool()
def get_product_price() -> str:
    """Get the current mock price of the product."""
    return "The product price is ₹999."


@mcp.tool()
def get_delivery_time() -> str:
    """Get the estimated mock delivery time for the product."""
    return "The estimated delivery time is 3 days."


if __name__ == "__main__":
    mcp.run()
