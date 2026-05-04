from typing import List, Dict, Any
from collections import deque

class Memory:
    """
    Memory System - Remembers conversation history and tool results
    
    Why needed: The agent needs to remember:
    - What the user asked
    - What tools were called
    - What results were obtained
    - Past observations for temporal reasoning
    """
    
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.conversation_history = deque(maxlen=max_history)  # Last 10 interactions
        self.tool_outputs_cache = {}  # Store tool results to avoid re-running
        self.temporal_buffer = deque(maxlen=5)  # For tracking objects over time
        
    def add_observation(self, observation: Dict[str, Any]):
        """Add new observation (query, tool result, etc.)"""
        self.conversation_history.append(observation)
    
    def add_tool_result(self, tool_name: str, result: Any):
        """Cache tool result for potential reuse"""
        self.tool_outputs_cache[tool_name] = result
    
    def get_context(self) -> str:
        """
        Format memory as text for the SLM to read
        
        Returns formatted string like:
        ## Recent Conversation:
        1. [query] Is it safe to change lanes?
        2. [tool_results] detect_objects found: motorcycle at 10m
        
        ## Cached Tool Results:
        - detect_objects: [{"type": "motorcycle", "distance": 10}]
        """
        context = ""
        
        # Recent conversation
        if self.conversation_history:
            context += "## Recent Conversation:\n"
            for i, obs in enumerate(list(self.conversation_history)[-5:]):
                obs_type = obs.get('type', 'unknown')
                content = str(obs.get('content', ''))[:200]  # Truncate long content
                context += f"{i+1}. [{obs_type}] {content}\n"
        
        # Cached tools
        if self.tool_outputs_cache:
            context += "\n## Cached Tool Results:\n"
            for tool, result in list(self.tool_outputs_cache.items())[-5:]:
                result_str = str(result)[:150]
                context += f"- {tool}: {result_str}\n"
        
        return context
    
    def query(self, context: str, time_window: str = None) -> List[Dict]:
        """Search memory for relevant past observations"""
        relevant = []
        for obs in self.conversation_history:
            if context.lower() in str(obs).lower():
                relevant.append(obs)
        return relevant
    
    def clear(self):
        """Reset memory (between different scenarios)"""
        self.conversation_history.clear()
        self.tool_outputs_cache.clear()
        self.temporal_buffer.clear()