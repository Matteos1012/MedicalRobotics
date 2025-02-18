from interfaces import *
from pynput import keyboard
from colorama import just_fix_windows_console, Fore, Style
import numpy as np

just_fix_windows_console()

class TUI(GUI):
    RESET_KEYS = [keyboard.KeyCode.from_char('R'), keyboard.KeyCode.from_char('r')]
    MOVE_KEYS = {
        keyboard.Key.down: [-1, 0, 0],
        keyboard.Key.up: [1, 0, 0],
        keyboard.Key.left: [0, 0, -1],
        keyboard.Key.right: [0, 0, 1]
    }
    PLUS = [keyboard.KeyCode.from_char('Y'), keyboard.KeyCode.from_char('y')]
    POINT_KEYS = [keyboard.KeyCode.from_char('1'), keyboard.KeyCode.from_char('2'), keyboard.KeyCode.from_char('3'), keyboard.KeyCode.from_char('4')]
    RESET_REGISTRATION_KEY = keyboard.KeyCode.from_char('p')
    MOVE_SCALE = 0.5
    
    def _key_press(self, key):
        if key == keyboard.Key.esc:
            self._esc_pressed = True

        elif key in TUI.RESET_KEYS:
            print(f"{Fore.YELLOW}Resetting simulation.", Fore.RESET)
            self._engine.reset_simulation()

        elif key in TUI.MOVE_KEYS:
            self._offset_origin += TUI.MOVE_KEYS[key]
            self._update_position()
        
        elif key == keyboard.Key.space:
            self._offset_origin = np.zeros(3)
            self._update_position()
        # To remove 
        elif key in TUI.PLUS:
             self._plus += 0.1

        elif key in TUI.POINT_KEYS:
            idx = TUI.POINT_KEYS.index(key)
            print(f"{Fore.CYAN}Adding registration point {Style.BRIGHT}", idx + 1, Style.RESET_ALL)
            self._registration_key_pressed(idx)
        
        elif key == TUI.RESET_REGISTRATION_KEY:
            print(f"{Fore.CYAN}Resetting registration points.", Fore.RESET)
            self._engine.reset_registration()
    
    def _update_position(self):
        print(f"{Fore.CYAN}Moving to{Style.BRIGHT}", self._offset_origin, Style.RESET_ALL)
        self._visualizer.offset_origin(self._offset_origin * TUI.MOVE_SCALE)

    def _registration_key_pressed(self, idx):
        self._engine.assign_tooltip_pose(idx)

    def start_gui(self, engine: Engine, visualizer: Visualizer):
        self._engine = engine
        self._visualizer = visualizer

        self._esc_pressed = False
        self._kb_listener = keyboard.Listener(on_press=self._key_press)
        self._kb_listener.start()

        self._offset_origin = np.zeros(3)

        self._plus = 0

        print(Fore.WHITE)
        print(f"Press on {Style.BRIGHT}ESC{Style.NORMAL} to stop the simulation.")
        print(f"Press on {Style.BRIGHT}R{Style.NORMAL} to reset the simulation.")
        print(f"Press on {Style.BRIGHT}the arrows ←→↑↓{Style.NORMAL} to move in the scene.")
        print(f"Press on {Style.BRIGHT}SPACE{Style.NORMAL} to reset the position in the scene.")
        print(Style.RESET_ALL)

    def should_exit(self) -> bool:
        return self._esc_pressed
    
    def stop_gui(self):
        self._kb_listener.stop()