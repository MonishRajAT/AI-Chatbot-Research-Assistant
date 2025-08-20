from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool # import the fixed tool 

# Load environment variables
load_dotenv()

# Define structured response schema
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Setup parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Create prompt
promt = ChatPromptTemplate.from_messages(
    [
        ("system",
        """
        You are a research assistant. Your task is to help users gather information on various topics.
        Answer the user's question by providing a summary of the topic, relevant sources, and tools used in your research.
        Wrap the output in this format and provide no other text\n{format_instructions}
        """),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Add tools
tools = [search_tool, wiki_tool]

# Create agent
agent = create_tool_calling_agent(
    llm=llm,
    prompt=promt,
    tools=tools,
)

# Create executor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Run
query = input("What can I help you with? ")
raw_response = agent_executor.invoke({"query": query})
print("Raw Response:", raw_response)

# Try parsing structured output
try:
    structured_response = parser.parse(raw_response["output"])
    print("\nStructured Response:", structured_response)
except Exception as e:
    print("\n❌ Error parsing response:", e)
    print("Raw output was:", raw_response["output"])
