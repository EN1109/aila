# graph.py
from langgraph.graph import StateGraph, END
from state import AgentState
from agents.controller import controller_node
from agents.questioner import questioner_node
from agents.examiner import examiner_node
from agents.thinker import thinker_node
from agents.evaluator import evaluator_node

def create_graph():
    workflow = StateGraph(AgentState)
    
    # 1. 添加节点
    workflow.add_node("controller", controller_node)
    workflow.add_node("questioner", questioner_node)
    workflow.add_node("examiner", examiner_node)
    workflow.add_node("thinker", thinker_node)
    workflow.add_node("evaluator", evaluator_node)
    
    # 2. 设置入口
    workflow.set_entry_point("controller")
    
    # 3. 定义路由逻辑
    # --- 修复核心 ---
    def controller_router(state: AgentState):
        # 直接返回 state 中的 next_agent 字符串 (例如 "questioner", "end", "evaluator")
        # 不要在这里 return END，否则会导致 KeyError: '__end__'
        return state.get("next_agent")
        
    workflow.add_conditional_edges(
        "controller",
        controller_router,
        {
            "questioner": "questioner",
            "evaluator": "evaluator",
            "thinker": "thinker",
            "end": END 
        }
    )
    
    # 4. 连接其他固定流程
    workflow.add_edge("questioner", "examiner")
    workflow.add_edge("examiner", END)
    workflow.add_edge("thinker", END)
    workflow.add_edge("evaluator", "controller")
    
    return workflow.compile()