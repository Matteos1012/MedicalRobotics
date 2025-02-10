from dataclasses import dataclass

@dataclass
class Tool:
    id: int
    """Unique ID of the tool"""
    name: str
    """Name of the tool"""
    rom_path: str
    """Path of the ROM file for the tool"""
    transformation: list[float]
    """Transformation matrix of the tool tip in the tool frame"""
    tracking: bool
    """Whether the space position and rotation of the tool is mapped to the virtual one."""