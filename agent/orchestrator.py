import json
import time
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .memory import Memory
from .prompts import SYSTEM_PROMPT, get_reasoning_prompt

@dataclass
class ToolCall:
    """Represents a tool that should be called"""
    tool_name: str
    parameters: Dict[str, Any]
    purpose: str

@dataclass
class ToolResult:
    """Represents result from executing a tool"""
    tool_name: str
    result: Any
    execution_time: float
    success: bool
    error: Optional[str] = None

class CustomOrchestrator:
    """
    The MAIN ORCHESTRATOR - Runs the ReAct loop
    
    What it does (ReAct cycle):
    1. REASON: SLM thinks about what to do
    2. ACT: Execute tools based on SLM's decision
    3. OBSERVE: Feed results back to SLM
    4. Repeat until answer is found
    """
    
    def __init__(
        self,
        slm_model,      # The brain (Phi-3-mini)
        vlm_tool,       # The eyes (Qwen2-VL)
        tools: Dict[str, callable],  # All 9 tools
        max_iterations: int = 10,
        max_time: float = 30.0,
        verbose: bool = False
    ):
        self.slm = slm_model
        self.vlm_tool = vlm_tool
        self.tools = tools
        self.memory = Memory()
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.verbose = verbose
        
    def run(self, query: str, scene_token: str, cameras: List[str]) -> Dict:
        """
        MAIN ENTRY POINT - Run the agent on one question
        
        Input:
          - query: "Is it safe to change lanes to the right?"
          - scene_token: "e82d18346866413b9e2453ad58d138ad"
          - cameras: ["CAM_FRONT", "CAM_BACK_RIGHT"]
          
        Output:
          {
            "answer": "No, unsafe due to motorcycle in blind spot...",
            "reasoning_trace": ["Iteration 1: Thought...", ...],
            "tool_calls": [ToolCall(...), ...],
            "execution_time": 12.5,
            "iterations": 3,
            "success": True
          }
        """
        start_time = time.time()
        reasoning_trace = []
        tool_calls = []
        
        # Store query in memory
        self.memory.add_observation({
            'type': 'query',
            'content': query,
            'cameras': cameras
        })
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"QUERY: {query}")
            print(f"CAMERAS: {cameras}")
            print(f"{'='*60}\n")
        
        # REACT LOOP
        nudge = ""   # injected when SLM skips tools
        for iteration in range(self.max_iterations):
            # Timeout check
            if time.time() - start_time > self.max_time:
                if self.verbose:
                    print(f"⏱ TIMEOUT")
                return {
                    'answer': "TIMEOUT: Analysis incomplete",
                    'reasoning_trace': reasoning_trace,
                    'tool_calls': tool_calls,
                    'execution_time': time.time() - start_time,
                    'success': False,
                    'error': 'timeout'
                }

            if self.verbose:
                print(f"\n--- Iteration {iteration + 1} ---")

            # STEP 1: REASON (SLM thinks)
            memory_context = self.memory.get_context()
            base_prompt = f"{SYSTEM_PROMPT}\n\n{get_reasoning_prompt(query, cameras, scene_token, memory_context)}"
            prompt = base_prompt if not nudge else base_prompt + f"\n\n[Reminder: {nudge}]"
            nudge = ""

            if self.verbose:
                print("🧠 SLM thinking...")

            thought = self.slm.generate(prompt, max_tokens=512, temperature=0.7)
            reasoning_trace.append(f"[Iteration {iteration + 1}] THOUGHT:\n{thought}")

            if self.verbose:
                print(f"Thought: {thought[:200]}...")

            # Check if SLM has final answer — only accept AFTER at least one tool call
            if ('ANSWER:' in thought or 'FINAL ANSWER:' in thought) and tool_calls:
                answer = self._extract_answer(thought)

                if self.verbose:
                    print(f"\n✓ FINAL ANSWER: {answer[:100]}...")

                return {
                    'answer': answer,
                    'reasoning_trace': reasoning_trace,
                    'tool_calls': tool_calls,
                    'execution_time': time.time() - start_time,
                    'iterations': iteration + 1,
                    'success': True
                }

            # STEP 2: ACT (Execute tools)
            selected_tools = self._parse_tool_calls(thought)

            if not selected_tools:
                if self.verbose:
                    print("⚠ No tools selected")
                # Nudge the SLM on the next iteration to call tools
                cam_list = ', '.join(cameras)
                nudge = (
                    f"You have not called any camera tools yet. "
                    f"You MUST call at least one tool using ACTION: before answering. "
                    f"Available cameras: {cam_list}. "
                    f"Example: ACTION: detect_objects(camera=\"{cameras[0] if cameras else 'CAM_FRONT'}\", types=[\"vehicle\"])"
                )
                continue
            
            if self.verbose:
                print(f"🔧 Calling {len(selected_tools)} tools")
            
            tool_results = self._execute_tools(selected_tools, scene_token)
            tool_calls.extend(selected_tools)
            
            # STEP 3: OBSERVE (Feed results back)
            observation = self._format_results(tool_results)
            reasoning_trace.append(f"[Iteration {iteration + 1}] OBSERVATION:\n{observation}")
            
            # Update memory
            self.memory.add_observation({
                'type': 'tool_results',
                'tools': [r.tool_name for r in tool_results],
                'results': {r.tool_name: r.result for r in tool_results if r.success}
            })
            
            if self.verbose:
                print(f"📊 Got results: {observation[:150]}...")
        
        # Max iterations reached
        return {
            'answer': "ERROR: Could not reach conclusion within iteration limit",
            'reasoning_trace': reasoning_trace,
            'tool_calls': tool_calls,
            'execution_time': time.time() - start_time,
            'success': False,
            'error': 'max_iterations'
        }
    
    def _parse_tool_calls(self, thought: str) -> List[ToolCall]:
        """
        Parse SLM's thought to extract tool calls
        
        Example input:
        ACTION: detect_objects(camera="CAM_FRONT", types=["vehicle"])
        PURPOSE: Check for vehicles ahead
        
        Extracts: ToolCall(tool_name="detect_objects", parameters={"camera": "CAM_FRONT", "types": ["vehicle"]}, purpose="Check for vehicles ahead")
        """
        tool_calls = []
        lines = thought.split('\n')
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            if line.startswith('ACTION:'):
                action_text = line.replace('ACTION:', '').strip()
                
                # Get purpose
                purpose = ""
                if i + 1 < len(lines) and 'PURPOSE:' in lines[i + 1]:
                    purpose = lines[i + 1].replace('PURPOSE:', '').strip()
                    i += 1
                
                # Parse tool call
                tool_call = self._parse_single_tool(action_text, purpose)
                if tool_call:
                    tool_calls.append(tool_call)
            
            i += 1
        
        return tool_calls
    
    def _parse_single_tool(self, action_text: str, purpose: str) -> Optional[ToolCall]:
        """Parse: detect_objects(camera="CAM_FRONT", types=["vehicle"])"""
        match = re.match(r'(\w+)\((.*)\)', action_text)
        if not match:
            return None
        
        tool_name = match.group(1)
        params_str = match.group(2)
        
        # Parse parameters
        parameters = {}
        if params_str:
            # Simple parsing (split by comma, handle quotes)
            param_parts = self._split_params(params_str)
            for part in param_parts:
                if '=' in part:
                    key, value = part.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"\'')
                    
                    # Try to evaluate lists
                    if value.startswith('['):
                        try:
                            value = eval(value)
                        except:
                            pass
                    
                    parameters[key] = value
        
        return ToolCall(tool_name=tool_name, parameters=parameters, purpose=purpose)
    
    def _split_params(self, params_str: str) -> List[str]:
        """Split parameters respecting brackets"""
        params = []
        current = ""
        depth = 0
        
        for char in params_str:
            if char in '[{(':
                depth += 1
            elif char in ']})':
                depth -= 1
            elif char == ',' and depth == 0:
                params.append(current.strip())
                current = ""
                continue
            current += char
        
        if current.strip():
            params.append(current.strip())
        
        return params
    
    def _execute_tools(self, tool_calls: List[ToolCall], scene_token: str) -> List[ToolResult]:
        """Execute all selected tools"""
        results = []
        
        for tc in tool_calls:
            start = time.time()
            
            try:
                tool_fn = self.tools.get(tc.tool_name)
                if tool_fn is None:
                    results.append(ToolResult(
                        tool_name=tc.tool_name,
                        result=None,
                        execution_time=0,
                        success=False,
                        error=f"Tool '{tc.tool_name}' not found"
                    ))
                    continue
                
                # Add scene_token
                params = {**tc.parameters, 'scene_token': scene_token}
                
                # Execute
                result = tool_fn(**params)
                
                results.append(ToolResult(
                    tool_name=tc.tool_name,
                    result=result,
                    execution_time=time.time() - start,
                    success=True
                ))
                
                # Cache
                self.memory.add_tool_result(tc.tool_name, result)
                
            except Exception as e:
                results.append(ToolResult(
                    tool_name=tc.tool_name,
                    result=None,
                    execution_time=time.time() - start,
                    success=False,
                    error=str(e)
                ))
        
        return results
    
    def _format_results(self, results: List[ToolResult]) -> str:
        """Format tool results for SLM"""
        formatted = ""
        for r in results:
            if r.success:
                result_str = str(r.result)[:300]
                formatted += f"\n- {r.tool_name}: {result_str}"
            else:
                formatted += f"\n- {r.tool_name}: ERROR - {r.error}"
        return formatted.strip()
    
    def _extract_answer(self, thought: str) -> str:
        """Extract final answer from thought"""
        for line in thought.split('\n'):
            if 'ANSWER:' in line or 'FINAL ANSWER:' in line:
                return line.split(':', 1)[1].strip()
        return thought