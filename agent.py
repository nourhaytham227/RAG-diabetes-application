from typing_extensions import TypedDict
from typing import Annotated, Literal
from langchain_core.tools import tool
from langchain_core.messages.utils import AnyMessage, ToolMessage, AIMessage, SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command, interrupt
from langgraph.graph.message import add_messages
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
import os
import joblib
from ml_model import preprocess_data
from vector_db import query_collection_cosine, add_sources_to_collection



def get_user_input(string):
    user_input = str(input(string))
    return user_input

def write_result(filename, content):
    with open(filename, 'a') as f:
        f.write(str(content))
        f.write("\n\n")
        
        
def print_messages(messages):
    for message in messages:
        if message.content==[]:
            continue
        if isinstance(message, HumanMessage):
            pass  # Do not print human messages 
        elif isinstance(message, SystemMessage):
            pass  # Do not print system messages
        elif isinstance(message, AIMessage):
            print(f"AI: {message.content[0]['text']}\n")
        elif isinstance(message, ToolMessage):
            print(f"Tool ({message.tool_call_id}): {message.content}\n")
        else:
            print(f"Unknown message type: {message}")

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    
    
llm = ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite', temperature=0.7, max_output_tokens=1024, api_key=os.getenv("GOOGLE_API_KEY"))
disclaimer = " This is a demo application and not intended for actual medical advice."


@tool
def model_predict(data: dict) -> str:
    """Use this tool to predict the risk of diabetes for a given set of features. If needed, ask the user for more information to fill in the missing features.
    The input data should be a dictionary containing the following keys:
    gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level
    """
    data = preprocess_data(data)
    model = joblib.load(os.getenv("MODEL_PATH"))
    prediction = model.predict(data)
    return str(prediction[0])

tools=[model_predict]
llm_with_tools = llm.bind_tools(tools)

def llm_node(state: AgentState):
    result = llm_with_tools.invoke(state["messages"])
    return ({"messages": [result]})


def approval_node(state: AgentState)-> Command[Literal["tools", "__end__", "llm"]]:
    tool_calls = state["messages"][-1].tool_calls

    approved = interrupt({
        "question": "The model has suggested using a tool to answer the user's query. Do you approve of this action? (yes/no): ",
        "tool_calls": tool_calls,
    })

    if approved:
        return Command(goto="tools")

    else:
        rejected_messages = [ToolMessage(content= f"The {tool_call['name']} tool execution was rejected by the user", tool_call_id=tool_call["id"]) for tool_call in tool_calls]
        rejected_messages.append(AIMessage(content="The user did not approve the use of the tool."))
        return Command(update={ "messages": rejected_messages }, goto=END)

#Build the state graph

tool_node = ToolNode(tools)
memory = InMemorySaver()

graph = StateGraph(AgentState)
graph.add_node("llm", llm_node)
graph.add_node("tools", tool_node)
graph.add_node("approval", approval_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "approval", 
        "__end__": END,
    }
)
graph.add_edge("tools", "llm")
graph = graph.compile(checkpointer=memory)



#loop until user exits

exit = False
conversation_thread = 0

while not exit:
    add_sources = get_user_input("Do you want to add sources to the vector database? (yes/no): ").strip().lower() == "yes"
    if add_sources:
        add_sources_to_collection()
    user_input = get_user_input("Enter your query, or 'exit' to quit: ")
    
    if user_input.lower() == "exit":
        exit = True
        break
    
    context = query_collection_cosine(user_input)

    system_message = """You are a helpful assistant that can answer questions about diabetes prediction. You have access to a machine learning model that can predict the risk of diabetes based on user-provided features. You also have access to a vector database that contains relevant information about diabetes. Use the vector database to provide context for your answers anduse the machine learning model to make predictions when appropriate. If you need more information from the user, ask for it in a clear and concise manner. If the user asks a question that is not related to diabetes or diabetes prediction, politely inform them that you can only answer questions related to diabetes prediction. Tell them that you can provide information about diabetes, its risk factors, and how to use the machine learning model for prediction ONLY. Use the following context to answer the user's question:"""+ context                    


    state = {"messages": [HumanMessage(content=user_input), SystemMessage(content=system_message)]}
    config = {"configurable": {"thread_id": f"diabetes_agent{conversation_thread}"}}

    result = graph.invoke(state, config)
    
    #check if the model has suggested using a tool to answer the query 
    if result["__interrupt__"]: 
        user_approval = get_user_input(result["__interrupt__"][0].value['question']).strip().lower() == "yes"
        result = graph.invoke(Command(resume=user_approval), config=config)
    
        
    print_messages(result["messages"])
    write_result("log.txt", result["messages"])
    
    #new conversation for every loop
    conversation_thread += 1
    

