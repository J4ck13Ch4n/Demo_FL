import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
from torch.utils.data import DataLoader, Subset
from collections import Counter
import numpy as np
import random
import sys

# --- Import các thành phần đã được đồng bộ hóa ---
from dataset import load_data, create_partitions, get_input_dim
from model import DNN

# --- Cấu hình cơ bản ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Số lượng client, cần khớp với file compare_strategies.py
NUM_CLIENTS = 10


def apply_label_flipping(dataset, source_label=0, target_label=1, flipping_rate=1.0):
    """
    Lật một tỷ lệ `flipping_rate` các mẫu có nhãn `source_label` thành `target_label`.
    Hàm này giữ nguyên logic tấn công.
    """
    flipped_dataset = []
    source_samples = [item for item in dataset if item[1] == source_label]
    other_samples = [item for item in dataset if item[1] != source_label]
    
    num_to_flip = int(len(source_samples) * flipping_rate)
    if num_to_flip == 0 and len(source_samples) > 0 and flipping_rate > 0:
        num_to_flip = 1 # Đảm bảo lật ít nhất 1 mẫu nếu có thể

    if not source_samples or num_to_flip == 0:
        return dataset # Trả về dataset gốc nếu không có gì để lật

    samples_to_flip_indices = np.random.choice(len(source_samples), num_to_flip, replace=False)
    
    for i, (x, y) in enumerate(source_samples):
        if i in samples_to_flip_indices:
            flipped_dataset.append((x, torch.tensor(target_label, dtype=torch.long)))
        else:
            flipped_dataset.append((x, y))
            
    flipped_dataset.extend(other_samples)
    random.shuffle(flipped_dataset)
    return flipped_dataset

# --- Flower Client được cấu trúc lại ---
class FlowerClient(fl.client.NumPyClient):
    # Sử dụng biến static để đảm bảo dữ liệu chỉ được tải một lần cho tất cả client
    train_dataset = None
    test_dataset = None
    client_indices = None

    def __init__(self, cid, attack=None, epochs=1):
        self.cid = cid
        self.attack = attack
        self.epochs = epochs
        self.device = DEVICE

        # Client đầu tiên (cid=0) sẽ chịu trách nhiệm tải và chia dữ liệu
        if FlowerClient.train_dataset is None:
            print("Client 0: Tải và chuẩn bị dữ liệu cho tất cả clients...")
            train_data, test_data = load_data()
            if train_data is None:
                raise ConnectionAbortedError("Không thể tải dữ liệu, client dừng hoạt động.")
            FlowerClient.train_dataset = train_data
            FlowerClient.test_dataset = test_data
            FlowerClient.client_indices = create_partitions(
                FlowerClient.train_dataset, num_clients=NUM_CLIENTS
            )

        # Lấy phần dữ liệu của riêng client này
        client_idxs = FlowerClient.client_indices[self.cid]
        self.trainset = Subset(FlowerClient.train_dataset, client_idxs)
        self.testloader = DataLoader(FlowerClient.test_dataset, batch_size=32)

        # Khởi tạo mô hình DNN
        input_dim = get_input_dim()
        self.model = DNN(input_dim=input_dim).to(self.device)

        # In thông tin về dữ liệu của client
        labels = [y.item() for _, y in self.trainset]
        counts = Counter(labels)
        print(f"[Client {cid}] Khởi tạo hoàn tất. Tổng số mẫu: {len(labels)}")
        for cls, cnt in sorted(counts.items()):
            print(f"  - Lớp {cls}: {cnt} mẫu ({cnt/len(labels):.2%})")

    def get_parameters(self, config):
        return [p.cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        # Áp dụng tấn công nếu được chỉ định
        train_data = self.trainset
        if self.attack == "label_flipping":
            print(f"  [Client {self.cid}] !!! Đang thực hiện tấn công lật nhãn !!!")
            train_data = apply_label_flipping(train_data, source_label=0, target_label=1, flipping_rate=0.8)

        trainloader = DataLoader(train_data, batch_size=32, shuffle=True)
        
        # Logic huấn luyện cục bộ
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        for _ in range(self.epochs):
            for features, labels in trainloader:
                features, labels = features.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(features), labels)
                loss.backward()
                optimizer.step()

        return self.get_parameters({}), len(trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()

        y_true, y_pred = [], []
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for features, labels in self.testloader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * features.size(0)
                preds = outputs.argmax(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        
        acc = accuracy_score(y_true, y_pred)
        precisions = precision_score(y_true, y_pred, average=None, zero_division=0)
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1s = f1_score(y_true, y_pred, average=None, zero_division=0)

        avg_loss = total_loss / len(self.testloader.dataset)

        return avg_loss, len(self.testloader.dataset), {
            "accuracy": acc,
            "macro_precision": float(np.mean(precisions)),
            "macro_recall": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s))
        }

# --- Điểm bắt đầu của client ---
if __name__ == "__main__":
    # Lấy tham số từ dòng lệnh: client.py <cid> <epochs> [attack_type]
    cid = int(sys.argv[1])
    epochs = int(sys.argv[2])
    attack = sys.argv[3] if len(sys.argv) > 3 else None
    
    # Khởi chạy Flower client
    fl.client.start_numpy_client(
        server_address="127.0.0.1:9091",
        client=FlowerClient(cid=cid, attack=attack, epochs=epochs)
    )



# Evaluation
def test_model():
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

def apply_label_flipping(dataset, source_label=0, target_label=1, flipping_rate=0.8):
    """
    Lật một tỷ lệ `flipping_rate` các mẫu có nhãn `source_label` thành `target_label`.
    """
    flipped_dataset = []
    
    # Tách các mẫu theo nhãn nguồn và các nhãn khác
    source_samples = [item for item in dataset if item[1] == source_label]
    other_samples = [item for item in dataset if item[1] != source_label]
    
    # Xác định số lượng mẫu cần lật
    num_to_flip = int(len(source_samples) * flipping_rate)
    
    # Chọn ngẫu nhiên các mẫu để lật
    samples_to_flip_indices = np.random.choice(len(source_samples), num_to_flip, replace=False)
    
    # Thực hiện lật nhãn
    for i, (x, y) in enumerate(source_samples):
        if i in samples_to_flip_indices:
            flipped_dataset.append((x, torch.tensor(target_label, dtype=torch.long)))
        else:
            flipped_dataset.append((x, y))
            
    # Kết hợp lại với các mẫu không bị ảnh hưởng
    flipped_dataset.extend(other_samples)
    
    # Xáo trộn lại để đảm bảo tính ngẫu nhiên
    random.shuffle(flipped_dataset)
    
    return flipped_dataset

# Training one epoch
def train_one_step(num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return loss.item()
# Flower Client
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, num_clients=10, attack=None, epochs=20):
        self.cid = cid
        self.trainset, self.testset = load_partition(cid, num_clients=num_clients, noniid=True, alpha=0.5)
        self.model = model.to(device)
        self.testloader = testloader
        self.attack = attack
        self.epoch = epochs
        # In số record & phân bố class
        labels = [y.item() for _, y in self.trainset]
        from collections import Counter
        counts = Counter(labels)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nClient {cid} | Total samples: {len(labels)}")
        for cls, cnt in counts.items():
            print(f"Class {cls}: {cnt} ({cnt/len(labels):.2%})")
            
    def get_parameters(self, config):
        return [v.cpu().numpy() for v in model.state_dict().values()]

    def set_parameters(self, parameters):
        keys = list(model.state_dict().keys())
        state_dict = {k: torch.tensor(p) for k, p in zip(keys, parameters)}
        model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        # Nếu client này bị "poisoned" thì sửa dữ liệu
        train_data = self.trainset
        if self.attack == "label_flipping":
            print(f"  Client {self.cid} performing label flipping attack.")
            # Lật 80% nhãn 0 thành 1
            train_data = apply_label_flipping(train_data, source_label=0, target_label=1, flipping_rate=0.8)

        trainloader = DataLoader(train_data, batch_size=32, shuffle=True)

        # Huấn luyện trên dữ liệu (có thể đã bị sửa đổi)
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        for _ in range(self.epoch):
            for x, y in trainloader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()

        return self.get_parameters(config), len(trainloader.dataset), {}


    def evaluate(self, parameters, config):
        # Cập nhật model
        self.set_parameters(parameters)
        self.model.eval()

        y_true, y_pred = [], []
        total_loss = 0.0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for xb, yb in self.testloader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                outputs = self.model(xb)
                loss = criterion(outputs, yb)
                total_loss += loss.item() * xb.size(0)
                preds = outputs.argmax(1)
                y_true.extend(yb.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        # Tính metrics
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        acc = accuracy_score(y_true, y_pred)
        precisions = precision_score(y_true, y_pred, average=None, zero_division=0)
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1s = f1_score(y_true, y_pred, average=None, zero_division=0)

        # Log per-class metric
        for i, (p, r, f) in enumerate(zip(precisions, recalls, f1s)):
            print(f"[Client {self.cid}] Class {i}: Precision={p:.4f} Recall={r:.4f} F1={f:.4f}")

        avg_loss = total_loss / len(self.testloader.dataset)

        # Trả về đúng format yêu cầu
        return avg_loss, len(self.testloader.dataset), {
            "accuracy": acc,
            "macro_precision": float(np.mean(precisions)),
            "macro_recall": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s))
        }

# Start Client
if __name__ == "__main__":
    import sys
    cid = int(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    attack = sys.argv[3] if len(sys.argv) > 3 else None
    fl.client.start_numpy_client(
        server_address="127.0.0.1:9091",
        client=FlowerClient(cid, num_clients=5, attack=attack, epochs=epochs)
    )