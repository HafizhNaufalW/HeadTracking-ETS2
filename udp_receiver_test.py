import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 4242))
print("Nunggu paket UDP di 127.0.0.1:4242... (Ctrl+C buat stop)")

try:
  while True:
    data, addr = sock.recvfrom(1024)
    print(data.decode("utf-8"))
except KeyboardInterrupt:
  print("\nBerhenti.")
finally:
  sock.close()
