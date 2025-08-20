# tools.py
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
from datetime import datetime 

search = DuckDuckGoSearchRun()

@tool
def search_tool(query: str) -> str:
    """Search for information on the web using DuckDuckGo. Use this when you need specific answers."""
    return search.run(query)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)