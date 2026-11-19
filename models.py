import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128), nn.ReLU(),
            nn.Linear(128, 96), nn.ReLU(),
            nn.Linear(96, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


class LTHConv(nn.Module):
    """VGG-like CIFAR-10 CNNs used by Frankle & Carbin (2019)."""
    def __init__(self, conv_channels):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in conv_channels:
            layers += [nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU()]
            in_channels = out_channels

        modules = []
        for i in range(0, len(layers), 4):
            modules.extend(layers[i:i + 4])
            modules.append(nn.MaxPool2d(2, 2))
        self.features = nn.Sequential(*modules)

        spatial = 32 // (2 ** (len(conv_channels) // 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_channels[-1] * spatial * spatial, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        # Gaussian Glorot/Xavier initialization, as in the paper.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x))


class Conv2(LTHConv):
    def __init__(self):
        super().__init__([64, 64])


class Conv4(LTHConv):
    def __init__(self):
        super().__init__([64, 64, 128, 128])


class Conv6(LTHConv):
    def __init__(self):
        super().__init__([64, 64, 128, 128, 256, 256])