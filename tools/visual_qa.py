class VisualQATool:
    """
    Tool #1: Ask visual questions about camera images
    
    Example usage by SLM:
    visual_qa(camera="CAM_FRONT", question="Are there pedestrians in the crosswalk?")
    """
    
    def __init__(self, vlm_model, nuscenes_loader):
        self.vlm = vlm_model  # The vision model
        self.loader = nuscenes_loader  # To get images
    
    def __call__(self, camera: str, question: str, scene_token: str) -> str:
        """
        Ask a question about what's in a camera view
        
        Returns: Natural language answer
        """
        # Get image
        image_path = self.loader.get_camera_image(scene_token, camera)
        if image_path is None:
            return f"ERROR: Could not load {camera}"
        
        # Ask VLM the question
        answer = self.vlm.generate(image_path, question)
        return answer