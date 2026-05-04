class EstimateDepthTool:
    """
    Tool #4: Estimate distance to objects/regions
    
    Returns: {"distance_m": 15, "confidence": "medium"}
    """
    
    def __init__(self, vlm_model, nuscenes_loader):
        self.vlm = vlm_model
        self.loader = nuscenes_loader
    
    def __call__(self, camera: str, region: str, scene_token: str) -> dict:
        """Estimate distance in meters"""
        image_path = self.loader.get_camera_image(scene_token, camera)
        if image_path is None:
            return {"error": "Image not found"}
        
        region_text = f" to the {region}" if region else ""
        prompt = f"""Estimate the approximate distance{region_text} in this driving scene.

Use typical vehicle dimensions for reference:
- Sedan: ~4.5m long, ~1.8m wide
- Lane width: ~3.5m
- Road markings: typically every 3m

Provide:
- distance_m: estimated distance in meters
- confidence: low/medium/high

Format as JSON: {{"distance_m": 15, "confidence": "medium"}}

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