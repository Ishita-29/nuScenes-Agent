class EstimateVelocityTool:
    """
    Tool #5: Estimate object velocity
    
    Note: Simplified version (proper version would use multiple frames)
    
    Returns: {"speed_kmh": 60, "speed_ms": 16.7, "direction": "approaching", "relative_speed": "faster"}
    """
    
    def __init__(self, vlm_model, nuscenes_loader):
        self.vlm = vlm_model
        self.loader = nuscenes_loader
    
    def __call__(self, camera: str, object_id: str, window: int, scene_token: str) -> dict:
        """Estimate velocity of object"""
        image_path = self.loader.get_camera_image(scene_token, camera)
        if image_path is None:
            return {"error": "Image not found"}
        
        prompt = f"""For the {object_id} in this image, estimate:

1. Approximate speed in km/h (typical: urban 30-50, highway 80-120)
2. Direction: approaching/receding/stationary/lateral
3. Relative speed compared to ego vehicle: faster/slower/same

Format as JSON:
{{"speed_kmh": 60, "direction": "approaching", "relative_speed": "faster"}}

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
            result = json.loads(json_str)
            # Add m/s conversion
            if 'speed_kmh' in result:
                result['speed_ms'] = round(result['speed_kmh'] / 3.6, 2)
            return result
        except:
            return {"raw_response": response}