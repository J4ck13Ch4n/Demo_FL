import subprocess
import sys
import time
from typing import Tuple, List, Callable

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np

# --- Import các thành phần đã được đồng bộ hóa ---
from FedStrategy import FedAvgStrategy # Chỉ cần FedAvg cho thí nghiệm này
from model import DNN
from dataset import get_input_dim

# --- Cấu hình thí nghiệm ---
SERVER_ADDRESS = "127.0.0.1:9091"
NUM_ROUNDS = 20 # Tăng lên để thấy rõ xu hướng
NUM_CLIENTS = 10

def get_model_init_fn() -> Callable[[], List[np.ndarray]]:
    """
    Hàm này trả về một hàm khác, dùng để khởi tạo trọng số của mô hình DNN.
    Điều này đảm bảo mỗi kịch bản sẽ bắt đầu với một mô hình mới.
    """
    def model_init_fn():
        input_dim = get_input_dim()
        model = DNN(input_dim=input_dim)
        # Trả về trọng số dưới dạng list các numpy array
        return [val.cpu().numpy() for _, val in model.state_dict().items()]
    return model_init_fn

def run_server_blocking(strategy: fl.server.strategy.Strategy):
    """Khởi chạy server và chờ cho đến khi nó kết thúc."""
    return fl.server.start_server(
        server_address=SERVER_ADDRESS,
        strategy=strategy,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    )

def spawn_clients_subprocess(num_clients: int, attack: str = None, start_delay: float = 1.5, epochs: int = 1) -> subprocess.Popen:
    """Khởi chạy một tiến trình riêng để tạo ra các client."""
    # Tham số truyền vào client_spawner.py: num_clients, start_delay, epochs, [attack]
    args = [sys.executable, "client_spawner.py", str(num_clients), str(start_delay), str(epochs)]
    if attack:
        args.append(attack)
    return subprocess.Popen(args)

def run_experiment(strategy_name: str, strategy: fl.server.strategy.Strategy, attack: str = None, epochs: int = 1):
    """Chạy một thử nghiệm hoàn chỉnh: khởi chạy client, server và thu thập kết quả."""
    print(f"--- Bắt đầu thử nghiệm: {strategy_name} ---")
    spawner = spawn_clients_subprocess(NUM_CLIENTS, attack=attack, start_delay=1.5, epochs=epochs)
    history = run_server_blocking(strategy)
    spawner.wait()
    print(f"--- Kết thúc thử nghiệm: {strategy_name} ---")
    return history

def extract_metric(history, key: str) -> Tuple[List[int], List[float]]:
    """Trích xuất một metric cụ thể từ đối tượng history."""
    if not hasattr(history, 'metrics_distributed') or key not in history.metrics_distributed:
        return [], []
    pairs = history.metrics_distributed[key]
    rounds = [r for r, _ in pairs]
    values = [v for _, v in pairs]
    return rounds, values

def main():
    print("=== Chạy thí nghiệm so sánh với mô hình DNN và dữ liệu mới ===")

    # Hàm khởi tạo trọng số cho mô hình DNN
    dnn_init_fn = get_model_init_fn()

    # Định nghĩa các kịch bản cần chạy
    # Mỗi kịch bản: (Tên hiển thị, Chiến lược, Loại tấn công, Số epochs)
    scenarios = [
        ("DNN + FedAvg", FedAvgStrategy(model_init_fn=dnn_init_fn), None, 1),
        ("DNN + FedAvg + Label Flip", FedAvgStrategy(model_init_fn=dnn_init_fn), "label_flipping", 1),
    ]

    histories = []
    for idx, (name, strategy, attack, epochs) in enumerate(scenarios, 1):
        print(f"\n[{idx}/{len(scenarios)}] Đang chạy kịch bản: {name}")
        hist = run_experiment(name, strategy, attack, epochs)
        histories.append((name, attack, hist))
        time.sleep(3)

    # --- Vẽ biểu đồ so sánh ---
    metrics_to_plot = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    plotted_any = False
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        for name, attack, hist in histories:
            rounds, values = extract_metric(hist, metric)
            if rounds:
                plotted_any = True
                style = '--' if attack else '-'
                ax.plot(rounds, values, marker='o', linestyle=style, label=name)
        
        ax.set_title(f"So sánh: {metric.replace('_', ' ').title()}", fontsize=14)
        ax.set_xlabel("Vòng giao tiếp (Round)", fontsize=12)
        ax.set_ylabel(metric.title(), fontsize=12)
        ax.grid(True)
        ax.legend()

    if plotted_any:
        plt.suptitle("Tác động của Tấn công Lật Nhãn lên mô hình DNN (FedAvg)", fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        output_path = "comparison_metrics_poison_dnn.png"
        plt.savefig(output_path)
        print(f"\nĐã lưu biểu đồ so sánh vào: {output_path}")
        
        try:
            plt.show()
        except Exception as e:
            print(f"Không thể hiển thị biểu đồ: {e}")
    else:
        print("\nKhông tìm thấy dữ liệu metric để vẽ biểu đồ.")

if __name__ == "__main__":
    main()