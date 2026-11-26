from dataclasses import dataclass

@dataclass
class Tool:
    id: int
    """Unique ID of the tool"""
    name: str
    """Name of the tool"""
    rom_path: str
    """Path of the ROM file for the tool"""
    tooltip_transformation: list[float]
    """Transformation matrix of the tool tip in the tool frame"""
    transformation: list[float]
    """Transformation matrix of from the tool tip to the tool frame center"""
    tracking: bool
    """Whether the space position and rotation of the tool is mapped to the virtual one."""