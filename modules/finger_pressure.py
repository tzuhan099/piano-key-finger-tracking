import socket
import json
import time

UDP_IP = "0.0.0.0"
UDP_PORT = 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

print("Waiting for glove UDP data...")
print(f"Listening on UDP port {UDP_PORT}")

last_print_time = 0
latest_data = None

while True:
    data, addr = sock.recvfrom(2048)

    try:
        message = data.decode("utf-8")
        glove_data = json.loads(message)
        latest_data = glove_data

        now = time.time()

        # 每 0.5 秒才印一次，不要每包都印
        if now - last_print_time >= 0.05:
            print("From:", addr)
            print("Hand:", latest_data.get("hand"))

            print("Thumb  FSR:", latest_data["thumb"]["fsr"],  "Flex:", latest_data["thumb"]["flex"])
            print("Index  FSR:", latest_data["index"]["fsr"],  "Flex:", latest_data["index"]["flex"])
            print("Middle FSR:", latest_data["middle"]["fsr"], "Flex:", latest_data["middle"]["flex"])
            print("Ring   FSR:", latest_data["ring"]["fsr"],   "Flex:", latest_data["ring"]["flex"])
            print("Pinky  FSR:", latest_data["pinky"]["fsr"],  "Flex:", latest_data["pinky"]["flex"])
            print("-" * 50)

            last_print_time = now

    except Exception as e:
        print("Receive error:", e)