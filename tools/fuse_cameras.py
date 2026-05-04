class FuseCamerasTool:
    """
    Tool #6: Fuse multiple camera views into unified understanding
    
    Returns: Summary of what all cameras see combined
    """
    
    def __init__(self, nuscenes_loader):
        self.loader = nuscenes_loader
    
    def __call__(self, cameras: list, scene_token: str) -> dict:
        """Combine information from multiple cameras"""
        camera_data = {}
        for cam in cameras:
            img_path = self.loader.get_camera_image(scene_token, cam)
            if img_path:
                camera_data[cam] = img_path
        
        return {
            "fused_cameras": list(camera_data.keys()),
            "coverage": f"{len(camera_data)}/{len(cameras)} cameras active",
            "available_views": camera_data,
            "note": "Geometric fusion simplified - returns available camera paths"
        }