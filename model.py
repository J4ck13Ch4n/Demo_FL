import torch.nn as nn

class FNN(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, num_classes):
        super(FNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size2, num_classes)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)
# Deep Neural Network (DNN) nhiều lớp fully connected
class DNN(nn.Module):
    def __init__(self, input_dim): # Thêm input_dim
        super(DNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256) # Sửa input layer
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 2)  # 2 classes: benign, attack

    def forward(self, x):
        # Bỏ x.view vì dữ liệu đã là vector 1D
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x