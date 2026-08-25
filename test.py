import asyncio
from mcp_client import get_all_tools,aviation_mcp_call

if __name__=="__main__":
    query="how many people live in bangladesh"
    asyncio.run(get_all_tools())
