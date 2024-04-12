import socket
import json
import threading
import time

# Constants
HOST = '192.168.2.117'  # Replace with the IP address of the computer running the Unreal Engine script # MMI: 137.226.137.96 # UKA: 10.149.141.174
TCP_PORT = 55355  # Port is fixed for the Unreal Engine side
MQTT_PORT = 1883  # Port is standard for MQTT

##############################
### TCP Sender for Images ####
##############################

class UEimagePathSender:
    def __init__(self, host=HOST, port=TCP_PORT):
        self.tcpClients = []
        self.image_path = None
        self.overlay_status = None
        self.server_thread = threading.Thread(target=self.run_server)
        self.server_thread.daemon = True
        self.server_thread.start()

    def run_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind((HOST, TCP_PORT))
        self.server_socket.listen()

        while True:
            client_socket, addr = self.server_socket.accept()
            self.tcpClients.append(client_socket)
            client_thread = threading.Thread(target=self.handle_client, args=(client_socket,))
            client_thread.start()

    def handle_client(self, client_socket):
        while True:
            try:
                message = client_socket.recv(1024).decode()
                if message:
                    print(f"Received message: {message}")
            except socket.error:
                self.tcpClients.remove(client_socket)
                break

    def send_message(self, message):
        for client_socket in self.tcpClients:
            try:
                client_socket.send(json.dumps(message).encode())
                print(message)
            except socket.error:
                self.tcpClients.remove(client_socket)

    def send_image_path_for_caching(self, path):
        self.image_path = path.replace('\\', '/')
        message = {"newImageToCachePath": self.image_path}
        self.send_message(message)

    def send_image_path(self, path):
        self.image_path = path.replace('\\', '/')
        message = {"newImagePath": self.image_path}
        self.send_message(message)

    def send_overlay_status(self, status):
        self.overlay_status = status
        message = {"enableExpyrimentImage": self.overlay_status}
        self.send_message(message)

    def wait_for_first_client(self):
        if self.tcpClients:
            return True
        else:
            time.sleep(1.0)
            self.wait_for_first_client()
            #self.after(1000, self.wait_for_first_client)

# Usage example:
# sender = UEimagePathSender()
# sender.send_image_path("H:/projects/rtRSA/RSA_NF_VE2/rtRSA_GUI/images_UE/instructions_UE.png")
# sender.send_overlay_status(1) # 0 for disable, 1 for enable


##############################
### MQTT Sender for UEvec4 ###
##############################

import threading
import paho.mqtt.client as mqtt
import numpy as np

class UEcorrelationVectorSender:
    def __init__(self, host=HOST, port=MQTT_PORT, topic="/tbv/e_vec4"):
        self.client = mqtt.Client()
        self.host = host
        self.port = port
        self.topic = topic
        self.mqtt_thread = threading.Thread(target=self.run_mqtt_client)
        self.mqtt_thread.daemon = True

    # Method to start the MQTT client in its own thread
    def start(self):
        self.mqtt_thread.start()

    # The MQTT client's run loop
    def run_mqtt_client(self):
        self.client.on_connect = self.on_connect
        self.client.connect(self.host, self.port, 60)
        self.client.loop_forever()

    # Callback for when the client receives a CONNACK response from the server
    def on_connect(self, client, userdata, flags, rc):
        print("Connected with result code " + str(rc))

    # Function to send a correlation vector
    def send_correlation_vector(self, vector):
        if vector is not None and len(vector) == 4:
            message = ';'.join(map(str, vector.flatten()))
            self.client.publish(self.topic, message)
        else:
            print("Error: Invalid vector. The vector must have 4 elements.")

# Usage example:
# sender = UEcorrelationVectorSender("192.168.2.117", 1883, "/tbv/e_vec4")
# sender.start()
# R = np.zeros([4, 1])
# sender.send_correlation_vector(R)
