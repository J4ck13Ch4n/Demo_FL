import torch
from torch.utils.data import TensorDataset, Subset
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
# Đường dẫn tới file CSV đã được tiền xử lý và resample
DATASET_PATH = 'F:/NCKH/Federated_Learning/IoTDIAD_processed.csv'
# Số lượng features sử dụng cho việc huấn luyện, giống trong P4P_specific.ipynb
K_FEATURES = 30

def load_data():
    """
    Tải dữ liệu từ file CSV, chọn K_FEATURES, và chia thành tập train/test.
    Hàm này mô phỏng lại logic của `load_preprocessed_data` trong notebook.
    """
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{DATASET_PATH}'.")
        print("Vui lòng đảm bảo file tồn tại và đường dẫn chính xác.")
        return None, None

    print(f"Tải dữ liệu thành công từ '{DATASET_PATH}'.")
    
    # X là K_FEATURES cột đầu tiên, y là cột 'binary_label'
    X = df.iloc[:, :K_FEATURES].values.astype(np.float32)
    y = df['binary_label'].values.astype(np.int64)

    # Chia dữ liệu thành tập huấn luyện và kiểm tra (80/20)
    # stratify=y để đảm bảo tỷ lệ các lớp được giữ nguyên trong cả hai tập
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Chuyển đổi sang định dạng TensorDataset của PyTorch
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    print(f"Tập huấn luyện có {len(train_dataset)} mẫu.")
    print(f"Tập kiểm tra có {len(test_dataset)} mẫu.")
    
    return train_dataset, test_dataset

def create_partitions(dataset: TensorDataset, num_clients: int):
    """
    Chia tập dữ liệu huấn luyện thành các phần cho mỗi client.
    Hàm này mô phỏng lại logic của `create_split` trong notebook.
    """
    num_items_per_client = len(dataset) // num_clients
    client_indices = {}
    all_idxs = list(range(len(dataset)))
    
    print(f"Chia dữ liệu cho {num_clients} clients, mỗi client khoảng {num_items_per_client} mẫu.")

    for i in range(num_clients):
        # Lấy ngẫu nhiên các chỉ số cho client hiện tại
        indices = set(np.random.choice(all_idxs, num_items_per_client, replace=False))
        client_indices[i] = list(indices)
        
        # Loại bỏ các chỉ số đã được sử dụng
        all_idxs = list(set(all_idxs) - indices)
        
    # Gán các mẫu còn lại cho client cuối cùng
    if all_idxs:
        client_indices[num_clients - 1].extend(all_idxs)
        
    return client_indices

# Hàm tiện ích để lấy số lượng lớp (trong trường hợp này là 2)
def get_num_classes():
    return 2

# Hàm tiện ích để lấy số chiều đầu vào
def get_input_dim():
    return K_FEATURES