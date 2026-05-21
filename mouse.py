import threading
import serial
from serial.tools import list_ports
import time

makcu = None
makcu_lock = threading.Lock()
button_states = {i: False for i in range(5)}
is_connected = False
last_value = 0
baud_change_command = bytearray([0xDE, 0xAD, 0x05, 0x00, 0xA5, 0x00, 0x09, 0x3D, 0x00])


def find_com_port():
    for port in list_ports.comports():
        if "VID:PID=1A86:55D3" in port.hwid.upper():
            return port.device
    print("[ERROR] MAKCU not found in available COM ports.")
    return None


def connect_to_makcu():
    global makcu, is_connected
    port = find_com_port()
    if not port:
        return False
    try:
        makcu = serial.Serial(port, 115200, timeout=0.1)
        time.sleep(1)
        makcu.write(baud_change_command)
        makcu.close()
        print("[INFO] Makcu initialized with 4 Million baud rate.")
        makcu = serial.Serial(port, 4000000, timeout=0.1)
        makcu.baudrate = 4000000
        with makcu_lock:
            makcu.write(b"km.buttons(1)\r")
            makcu.flush()
            time.sleep(0.05)
            try:
                makcu.reset_input_buffer()
            except Exception:
                pass
        is_connected = True
        return True
    except serial.SerialException as e:
        print(f"[ERROR] Failed to connect to MAKCU: {e}")
        return False


def listen_makcu():
    global last_value, button_states, is_connected
    while is_connected:
        try:
            if makcu.in_waiting > 0:
                byte = makcu.read(1)
                if not byte:
                    continue
                value = byte[0]
                if value in (10, 13):
                    continue
                if value > 31:
                    continue
                for i in range(5):
                    button_states[i] = bool(value & (1 << i))
                last_value = value
            else:
                time.sleep(0.001)
        except serial.SerialException as e:
            print(f"[ERROR] SerialException in listener thread: {e}")
            break
        except OSError:
            break
    is_connected = False


def send_move_command(dx: int, dy: int):
    if not is_connected or makcu is None:
        return
    with makcu_lock:
        command = f"km.move({dx},{dy})\r"
        makcu.write(command.encode())
        makcu.flush()


def send_move_command_bezier(dx: int, dy: int, segments: int, ctrl_x: int, ctrl_y: int):
    if not is_connected or makcu is None:
        return
    with makcu_lock:
        if dx <= 1 and dy <= 1:
            command = f"km.move({dx},{dy})\r"
        else:
            command = f"km.move({dx},{dy},{segments},{ctrl_x},{ctrl_y})\r"
        makcu.write(command.encode())
        makcu.flush()


def send_click_command():
    if not is_connected or makcu is None:
        return
    with makcu_lock:
        makcu.write(b"km.left(1)\rkm.left(0)\r")
        makcu.flush()


def test_move():
    if not is_connected or makcu is None:
        return
    with makcu_lock:
        makcu.write(b"km.move(20,20)\r")
        makcu.flush()


def is_button_pressed(button_index: int) -> bool:
    return button_states.get(button_index, False)


class Mouse:
    def __init__(self):
        if not connect_to_makcu():
            print("[ERROR] Could not connect to MAKCU.")
        else:
            listener_thread = threading.Thread(target=listen_makcu, daemon=True)
            listener_thread.start()

    def move(self, x: float, y: float):
        send_move_command(int(x), int(y))

    def move_bezier(self, x: float, y: float, segments: int = 10, ctrl_x: float = 0, ctrl_y: float = 0):
        send_move_command_bezier(int(x), int(y), int(segments), int(ctrl_x), int(ctrl_y))

    def click(self):
        send_click_command()

    @staticmethod
    def cleanup():
        global is_connected, makcu, button_states, last_value
        is_connected = False
        if makcu:
            try:
                makcu.close()
            except Exception:
                pass
            makcu = None
        button_states = {i: False for i in range(5)}
        last_value = 0
