from mcp.server.fastmcp import FastMCP
import sys
import os

# Ensure we can import system_tools from the same directory or package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import system_analyst.system_tools as tools
except ImportError:
    # Fallback if running directly inside the folder
    import system_tools as tools

# Initialize FastMCP server
mcp = FastMCP("system-analyst")

@mcp.tool()
def get_os_info() -> dict:
    """Returns information about the operating system."""
    return tools.get_os_info()

@mcp.tool()
def get_disk_usage() -> list[dict]:
    """Returns disk usage information for all mounted partitions."""
    return tools.get_disk_usage()

@mcp.tool()
def get_memory_usage() -> dict:
    """Returns memory usage statistics."""
    return tools.get_memory_usage()

@mcp.tool()
def get_cpu_usage() -> dict:
    """Returns CPU usage statistics."""
    return tools.get_cpu_usage()

@mcp.tool()
def list_processes(sort_by: str = "cpu", top_n: int = 10) -> list[dict]:
    """Lists top resource-consuming processes."""
    return tools.list_processes(sort_by, top_n)

@mcp.tool()
def check_network() -> dict:
    """Checks network connectivity and basic info."""
    return tools.check_network()

if __name__ == "__main__":
    mcp.run()
