from pathlib import Path
import json

def check_json_path(path: str | Path) -> Path:
    if not isinstance(path, (str, Path)):
        raise TypeError(f"Expected str or Path, not {type(path).__name__}")
    json_path = Path(path)

    if not json_path.exists():
        raise FileNotFoundError(f"json file not found: {json_path}")
    
    if not json_path.is_file():
        raise ValueError(f"Expected a file path, got: {json_path}")
    
    if json_path.suffix.lower() != ".json":
        raise ValueError(f"Expected a .json file, got: {json_path}")
    
    return json_path

def load_json_data(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise TypeError(f"data is not list: {path}")
    
    for d in data:
        if not isinstance(d, dict):
            raise TypeError(f"inside data is not dict: {path}")
        keys = set(d.keys())
        required_keys = {"src", "tgt"}
        if keys != required_keys:
            raise ValueError(f"Expected keys {{'src', 'tgt'}}, got {keys}")
        
    return data