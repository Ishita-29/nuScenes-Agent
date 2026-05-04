from .visual_qa import VisualQATool
from .detect_objects import DetectObjectsTool
from .detect_lanes import DetectLanesTool
from .estimate_depth import EstimateDepthTool
from .estimate_velocity import EstimateVelocityTool
from .fuse_cameras import FuseCamerasTool
from .cross_camera_verify import CrossCameraVerifyTool
from .query_memory import QueryMemoryTool
from .get_camera_view import GetCameraViewTool

def get_all_tools(vlm_model, nuscenes_loader, memory):
    """
    Create all 9 tools
    
    Returns dictionary: {"tool_name": tool_function}
    
    The SLM will call these tools by name
    """
    return {
        'visual_qa': VisualQATool(vlm_model, nuscenes_loader),
        'detect_objects': DetectObjectsTool(vlm_model, nuscenes_loader),
        'detect_lanes': DetectLanesTool(vlm_model, nuscenes_loader),
        'estimate_depth': EstimateDepthTool(vlm_model, nuscenes_loader),
        'estimate_velocity': EstimateVelocityTool(vlm_model, nuscenes_loader),
        'fuse_cameras': FuseCamerasTool(nuscenes_loader),
        'cross_camera_verify': CrossCameraVerifyTool(nuscenes_loader),
        'query_memory': QueryMemoryTool(memory),
        'get_camera_view': GetCameraViewTool(nuscenes_loader)
    }