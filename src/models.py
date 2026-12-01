import torch.nn as nn


class BidirectionalLSTM(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.rnn = nn.LSTM(n_in, n_hidden, bidirectional=True)
        self.embedding = nn.Linear(n_hidden * 2, n_out)

    def forward(self, x):
        out, _ = self.rnn(x)
        t, b, h = out.size()
        out = self.embedding(out.reshape(t * b, h))
        return out.reshape(t, b, -1)


# Conv, BatchNorm, ReLU; no conv bias because BatchNorm already learns one
def conv_block(c_in, c_out):
    return [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    ]


class CRNN(nn.Module):
    """Input [B, 1, 32, W] -> output [W // 4, B, num_classes] (class 0 = CTC blank)."""

    def __init__(self, num_classes, img_h=32, hidden_size=256):
        super().__init__()
        if img_h != 32:
            raise ValueError("This CRNN is built for input height 32")
        layers = []
        layers += conv_block(1, 64) + [nn.MaxPool2d(2, 2)]                              # H 16, W/2
        layers += conv_block(64, 128) + [nn.MaxPool2d(2, 2)]                            # H 8,  W/4
        layers += conv_block(128, 256) + conv_block(256, 256) + [nn.MaxPool2d((2, 1), (2, 1))]  # H 4
        layers += conv_block(256, 512) + conv_block(512, 512) + [nn.MaxPool2d((2, 1), (2, 1))]  # H 2
        layers += [
            nn.Conv2d(512, 512, kernel_size=(2, 1), bias=False),                        # H 1
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        ]
        self.cnn = nn.Sequential(*layers)
        self.dropout = nn.Dropout(0.2)
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes),
        )

    def forward(self, x):
        f = self.cnn(x)
        _, _, h, _ = f.size()
        if h != 1:
            raise ValueError(f"CNN output height must be 1, got {h}")
        # Drop the height axis (now 1) and move width to the front: width becomes the CTC time axis
        f = f.squeeze(2).permute(2, 0, 1)  # [W/4, B, 512]
        f = self.dropout(f)
        return self.rnn(f)
