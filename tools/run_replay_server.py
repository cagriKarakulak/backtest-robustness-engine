# -*- coding: utf-8 -*-
import os
import sys
import time
import socket
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def find_available_port(start_port=8050, max_tries=10):
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('localhost', port)) != 0:
                return port
    return start_port

def open_browser(url):
    time.sleep(0.7)
    print(f"\n🌐 Automatically opening browser: {url}\n")
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"Could not open browser automatically: {e}. Please copy and open the URL manually.")

class ReplayHTTPRequestHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        clean_path = path.split('?')[0]
        if clean_path in ['/replay_viewer.html', '/']:
            return os.path.join(current_dir, 'replay_viewer.html')
        return super().translate_path(path)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def log_message(self, format, *args):
        if "404" in format or "500" in format or "Error" in str(args):
            super().log_message(format, *args)

def start_server():
    results_dir = os.path.join(parent_dir, 'results')
    if not os.path.exists(results_dir):
        os.makedirs(results_dir, exist_ok=True)
        
    os.chdir(results_dir)
    
    json_path = os.path.join(results_dir, 'PORTFOLIO_replay_data.json')
    if not os.path.exists(json_path):
        print("\n" + "!" * 70)
        print("WARNING: 'PORTFOLIO_replay_data.json' has not been generated yet!")
        print("Please run the backtest engine first to generate replay data:")
        print(" -> python tools/backtest.py")
        print("!" * 70 + "\n")

    port = find_available_port(8050)
    server_address = ('', port)
    
    try:
        httpd = HTTPServer(server_address, ReplayHTTPRequestHandler)
        url = f"http://localhost:{port}/replay_viewer.html"
        
        print("\n" + "=" * 70)
        print(" ⚡ REPLAY CHART SERVER STARTED")
        print("=" * 70)
        print(f" 📂 Served Directory : {results_dir}")
        print(f" 🔗 Server URL        : {url}")
        print(" 🛑 To stop           : Press Ctrl+C in terminal")
        print("=" * 70)
        
        threading.Thread(target=open_browser, args=(url,), daemon=True).start()
        
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
        httpd.server_close()
    except Exception as e:
        print(f"\n❌ Server error: {e}")

if __name__ == "__main__":
    start_server()
