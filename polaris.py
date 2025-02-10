from enum import Enum
import time
import logging
from threading import Thread
from dataclasses import dataclass
from colorama import Fore, Style
import mujoco.msh2obj
from tool import Tool
import mujoco
import numpy as np

from sksurgerynditracker.nditracker import NDITracker

class PolarisConnector(object):
    def __init__(self, enabled_tools: list[Tool], ip_address = "P9-23404.local", port = 8765, use_quaternions = False):
        settings_vega = {
            "tracker type": "vega",
            "ip address" : ip_address,
            "port" : port,
            "romfiles" : [tool.rom_path for tool in enabled_tools],
            "use quaternions": use_quaternions
        }
        self._use_quaternions = use_quaternions
        self._enabled_tools = enabled_tools
        self._tracker = NDITracker(settings_vega)
        print(self._tracker)
    
    def __enter__(self):
        self._tracker.start_tracking()
        print(self._tracker.get_tool_descriptions())
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._tracker.stop_tracking()
        self._tracker.close()

    def get_tool_pose(self, tool_id, quaternion = True) -> list[list[float], list[float], list[float], list[float]] | tuple[list[float], list[float]] | None:
        if tool_id not in [tool.id for tool in self._enabled_tools]:
            return None
        if np.isnan(M).any():
            return None
        
        mat = None
        M = self._tracker.get_frame()
        if self._use_quaternions == True:
            rot_mat = np.zeros(9)
            mujoco.mju_quat2Mat(rot_mat, M[3][0][0, :4])
            pos = np.array(M[3][0][0, 4:]).reshape(3, 1)
            mat = np.hstack([rot_mat.reshape(3, 3), pos])
            mat = np.vstack([mat, np.array([0, 0, 0, 1])])
        else:
            mat = M[3][0]

        # apply transformation 
        for tool in filter(lambda t: t.id == tool_id, self._enabled_tools):
            print(mat)
            print(np.array(tool.transformation.append(1)).reshape(4, 1))
            tooltip_pos = np.dot(mat, np.array(tool.transformation.append(1)).reshape(4, 1))[:3, :]
            mat = np.hstack([rot_mat.reshape(3, 3), tooltip_pos])
            mat = np.vstack([mat, np.array([0, 0, 0, 1])])

            if quaternion == True:
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, mat)
                return tuple([tooltip_pos, quat])
                #return tuple([[0.1, 0.6, 2.5], M[3][0][0, :4]])
            else:
                return mat



