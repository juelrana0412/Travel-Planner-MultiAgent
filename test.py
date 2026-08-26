import asyncio
from mcp_client import forecast_mcp_search

if __name__ == "__main__":
    result = asyncio.run(
        forecast_mcp_search("Dhaka")
    )
    print(result)