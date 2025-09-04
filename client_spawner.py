import subprocess
import sys
import time

# --- CONFIGURATION ---
# Xác định bao nhiêu client sẽ là độc hại khi có tấn công
NUM_MALICIOUS_CLIENTS = 4 

def spawn_clients(num_clients, start_delay=1.5, attack=None, epochs=20):
    """
    Tạo ra các tiến trình client. Nếu `attack` được chỉ định, 
    `NUM_MALICIOUS_CLIENTS` client đầu tiên sẽ là kẻ tấn công.
    """
    processes = []
    print(f"Spawner: Launching {num_clients} clients...")
    for cid in range(num_clients):
        # Kiểm tra xem client này có phải là độc hại không
        is_malicious = (attack is not None) and (cid < NUM_MALICIOUS_CLIENTS)
        
        # Chuẩn bị các tham số để gọi script client.py
        # Định dạng: python client.py <client_id> <epochs> [attack_type]
        args = [sys.executable, "client.py", str(cid), str(epochs)]
        
        if is_malicious:
            print(f"  -> Spawning MALICIOUS client {cid} with attack '{attack}'")
            args.append(attack)
        else:
            print(f"  -> Spawning benign client {cid}")

        # Khởi chạy tiến trình client
        p = subprocess.Popen(args)
        processes.append(p)
        
        # Chờ một khoảng thời gian ngắn giữa các lần tạo client
        time.sleep(start_delay)
        
    # Chờ tất cả các tiến trình client kết thúc
    print("Spawner: All clients are running. Waiting for completion...")
    for p in processes:
        p.wait()
    print("Spawner: All clients have finished.")

if __name__ == "__main__":
    # Phân tích các tham số từ dòng lệnh
    # sys.argv[1]: num_clients
    # sys.argv[2]: start_delay
    # sys.argv[3]: epochs
    # sys.argv[4]: attack_type (tùy chọn)
    
    if len(sys.argv) < 4:
        print("Usage: python client_spawner.py <num_clients> <start_delay> <epochs> [attack_type]")
        sys.exit(1)
        
    num_clients = int(sys.argv[1])
    start_delay = float(sys.argv[2])
    epochs = int(sys.argv[3])
    attack = sys.argv[4] if len(sys.argv) > 4 else None
    
    malicious_count = NUM_MALICIOUS_CLIENTS if attack else 0
    print(f"--- Client Spawner Initialized ---")
    print(f"Total clients to spawn: {num_clients}")
    print(f"Malicious clients: {malicious_count}")
    print(f"Epochs per client: {epochs}")
    print(f"Attack type: {attack}")
    print("------------------------------------")
    
    spawn_clients(num_clients, start_delay, attack, epochs)