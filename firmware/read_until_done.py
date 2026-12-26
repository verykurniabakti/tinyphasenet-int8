"""Reads the serial output of the ESP32-S3 firmware into a file until the end marker or the time limit.
Usage: python read_until_done.py <port> <output file> <time limit in seconds>
The end marker 'Profiling done' ('Profiling selesai' in earlier builds) is printed by the firmware (src/main.cpp: '[INFO] Profiling done. ...'); its serial output labels are in Indonesian
(here: 'profiling finished'), because the shipped raw logs were recorded with it.
"""
import serial, sys, time
port, out, limit = sys.argv[1], sys.argv[2], float(sys.argv[3])
ser = serial.Serial(port, 115200, timeout=1)
t0 = time.time()
with open(out, 'w') as f:
    while time.time() - t0 < limit:
        line = ser.readline()
        if not line:
            continue
        txt = line.decode('utf-8', errors='replace')
        f.write(txt); f.flush()
        if 'Profiling done' in txt or 'Profiling selesai' in txt:
            break
ser.close()
