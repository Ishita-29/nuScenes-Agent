class DetectObjectsTool:
    """
    Tool #2: Detect objects (vehicles, pedestrians, etc.) in camera views
    
    Example usage:
    detect_objects(camera="CAM_BACK_LEFT", types=["vehicle", "motorcycle"])
    
    Returns: List like [{"type": "motorcycle", "distance": 10, "position": "left"}]
    """
    
    def __init__(self, vlm_model, nuscenes_loader):
        self.vlm = vlm_model
        self.loader = nuscenes_loader
    
    def __call__(self, camera: str, types: list, scene_token: str) -> list:
        """Detect specified object types in camera view"""
        image_path = self.loader.get_camera_image(scene_token, camera)
        if image_path is None:
            return []
        
        # Build detection prompt
        types_str = ', '.join(types) if types else 'vehicles, pedestrians, cyclists'
        prompt = f"""Detect all {types_str} in this driving scene image.

For EACH detected object, provide:
- type: vehicle/truck/bus/motorcycle/pedestrian/cyclist
- distance_m: approximate distance in meters (estimate from typical sizes)
- position: left/center/right of image

Format as JSON list:
[{{"type": "car", "distance_m": 15, "position": "center"}}, {{"type": "motorcycle", "distance_m": 8, "position": "left"}}]

Only return the JSON, no other text."""
        
        response = self.vlm.generate(image_path, prompt)
        
        # Parse JSON from response
        try:
            import json
            # Extract JSON (handle markdown formatting)
            if '```json' in response:
                json_str = response.split('```json')[1].split('```')[0].strip()
            elif '[' in response and ']' in response:
                json_str = response[response.index('['):response.rindex(']')+1]
            else:
                json_str = response
            
            detections = json.loads(json_str)
            return detections
        except:
            # If parsing fails, return raw response
            return [{"type": "unknown", "raw_response": response}]