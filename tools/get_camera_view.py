class GetCameraViewTool:
    """
    Tool #9: Get raw camera image(s)
    
    Returns: {"camera": "CAM_FRONT", "image_path": "/path/to/image.jpg", "available": True}
    """
    
    def __init__(self, nuscenes_loader):
        self.loader = nuscenes_loader
    
    def __call__(self, camera: str, temporal: bool, scene_token: str) -> dict:
        """Retrieve camera image"""
        image_path = self.loader.get_camera_image(scene_token, camera)
        
        return {
            "camera": camera,
            "image_path": image_path,
            "temporal": temporal,
            "available": image_path is not None
        }