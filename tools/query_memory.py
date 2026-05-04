class QueryMemoryTool:
    """
    Tool #8: Query agent's memory for past observations
    
    Returns: List of relevant past observations
    """
    
    def __init__(self, memory):
        self.memory = memory
    
    def __call__(self, context: str, time_window: str, **kwargs) -> dict:
        """Search memory for relevant information"""
        relevant_obs = []
        for obs in list(self.memory.conversation_history)[-5:]:
            if context.lower() in str(obs).lower():
                relevant_obs.append(obs)
        
        return {
            "context": context,
            "relevant_observations": relevant_obs,
            "time_window": time_window,
            "found": len(relevant_obs)
        }