class DetectLanesTool:
    """
    Tool #3: Detect lane markings and ego vehicle position
    
    Returns: {"num_lanes": 3, "ego_lane": "center", "left_available": True, "right_available": True}
    """
    
    def __init__(self, vlm_model, nuscenes_loader):
        self.vlm = vlm_model
        self.loader = nuscenes_loader
    
    def __call__(self, camera: str, scene_token: str) -> dict:
        """Detect lanes in camera view"""
        image_path = self.loader.get_camera_image(scene_token, camera)
        if image_path is None:
            return {"error": "Image not found"}
        
        prompt = """Analyze the road lanes in this driving scene:

1. How many lanes total are visible?
2. Which lane is the ego vehicle (camera car) in? (left/center/right)
3. Is there a lane available on the left? (yes/no)
4. Is there a lane available on the right? (yes/no)
5. Lane marking types? (solid white/dashed white/yellow/etc.)

Format as JSON:
{"num_lanes": 3, "ego_lane": "center", "left_available": true, "right_available": true, "markings": "dashed white"}

Only return JSON."""
        
        response = self.vlm.generate(image_path, prompt)
        
        try:
            import json
            if '```json' in response:
                json_str = response.split('```json')[1].split('```')[0].strip()
            elif '{' in response:
                json_str = response[response.index('{'):response.rindex('}')+1]
            else:
                json_str = response
            return json.loads(json_str)
        except:
            return {"raw_response": response}