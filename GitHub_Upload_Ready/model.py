import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleStreamGMPDetector(nn.Module):
    """
    16-channel physics-informed 1D-CNN + Global Max Pooling (GMP) detector (104,643 parameters).
    """
    def __init__(self, in_channels=16, seq_len=60, num_classes=3, dropout_rate=0.15):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.act2 = nn.ReLU()

        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.act3 = nn.ReLU()

        self.gmp = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.act3(self.bn3(self.conv3(x)))
        feat = self.gmp(x).squeeze(-1)
        return self.fc(feat)


class SingleStreamGRUDetector(nn.Module):
    """
    Capacity-matched 2-layer Unidirectional GRU baseline (102,659 parameters)
    operating on the identical 16 x 60 kinematic tensor.
    """
    def __init__(self, in_channels=16, seq_len=60, hidden_size=100, num_classes=3, dropout_rate=0.15):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (Batch, C, L) -> (Batch, L, C)
        out, _ = self.gru(x.transpose(1, 2))
        # Max-pool across temporal hidden states for fair transient peak sensitivity
        feat, _ = torch.max(out, dim=1)
        return self.fc(feat)


class SingleStreamTCNDetector(nn.Module):
    """
    Parameter-identical Causal Dilated TCN baseline (104,643 parameters; dilations d=1, 2, 4)
    operating on the identical 16 x 60 kinematic tensor.
    """
    def __init__(self, in_channels=16, seq_len=60, num_classes=3, dropout_rate=0.15):
        super().__init__()
        self.pad1 = (5 - 1) * 1
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, dilation=1)
        self.bn1 = nn.BatchNorm1d(64)

        self.pad2 = (5 - 1) * 2
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, dilation=2)
        self.bn2 = nn.BatchNorm1d(128)

        self.pad3 = (3 - 1) * 4
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, dilation=4)
        self.bn3 = nn.BatchNorm1d(128)

        self.gmp = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(F.pad(x, (self.pad1, 0)))))
        x = F.relu(self.bn2(self.conv2(F.pad(x, (self.pad2, 0)))))
        x = F.relu(self.bn3(self.conv3(F.pad(x, (self.pad3, 0)))))
        feat = self.gmp(x).squeeze(-1)
        return self.fc(feat)
