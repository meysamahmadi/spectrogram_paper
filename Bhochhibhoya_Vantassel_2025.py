import torch
import torch.nn as nn
import fwiprepostai.data_driven_fwi_models as fwi_models
import numpy as np

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = fft_scale

    def forward(self, x):
        return self.fft_scale * x


class VantasselAndBhochhibhoya2025Torch(nn.Module):
    def __init__(self):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025"

        # self.input_shape = (24, 500, 2)
        self.input_shape = (2, 24, 500) # PyTorch: channels, receivers, time
        self.output_shape = (20, 50)

        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        c32 = int(32 * self.coeff)
        c64 = int(64 * self.coeff)
        c128 = int(128 * self.coeff)

        self.scale_fft = ScalingTorch(self.fft_scale)

        # Branch 1: time-domain input
        self.branch1 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        # Branch 2: FFT input
        self.branch2 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        merged_channels = c128 * 2

        self.after_merge = nn.Sequential(
            nn.Conv2d(merged_channels, 512 * self.coeff_2, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(512 * self.coeff_2, 1024 * self.coeff_2, kernel_size=(3, 3)),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),

            nn.Linear(1024 * self.coeff_2, 500 * self.coeff_2),
            nn.ReLU(),

            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

    def forward(self, x):
        """
        Expected input:
            x shape = (batch, 2, 24, 500)

        Output:
            shape = (batch, 20, 50)
        """

        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch, {self.input_shape}), got {x.shape}"
        )

        # Remove receivers 11 and 12, same as TF:
        # tf.concat([x[:, :11, ...], x[:, 13:, ...]], axis=1)
        # x_keep = torch.cat([x[:, :11], x[:, 13:]], dim=1)
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)
        
        # Branch 1: time-domain channel
        # x_keep[:, 0:1, receivers, time]
        input_1 = x_keep[:, 0:1, :, ::2]

        # Branch 2: FFT channel
        # x_keep[:, 1:2, receivers, freq/time index]
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]:self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        # Convert from TensorFlow NHWC-ish to PyTorch NCHW correcteed
        # Current: (batch, receivers, time, channel)
        # Needed:  (batch, channel, receivers, time)
        # input_1 = input_1.permute(0, 3, 1, 2)
        # input_2 = input_2.permute(0, 3, 1, 2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)

        merged = torch.cat([x1, x2], dim=1)

        out = self.after_merge(merged)
        out = out.view(-1, self.output_shape[0], self.output_shape[1])

        return out

def convert_tf_to_torch(tf_model, torch_model):
    tf_layers = [layer for layer in tf_model.layers if layer.get_weights()]

    torch_layers = [
        torch_model.branch1[0],
        torch_model.branch2[0],

        torch_model.branch1[3],
        torch_model.branch2[3],

        torch_model.branch1[6],
        torch_model.branch2[6],

        torch_model.after_merge[0],
        torch_model.after_merge[3],
        torch_model.after_merge[7],
        torch_model.after_merge[9],
    ]

    # print("TF weighted layers:")
    # for layer in tf_layers:
    #     print(layer.name, [w.shape for w in layer.get_weights()])

    assert len(tf_layers) == len(torch_layers), (
        f"Mismatch: TF has {len(tf_layers)} weighted layers, "
        f"PyTorch has {len(torch_layers)} weighted layers"
    )

    with torch.no_grad():
        for tf_layer, torch_layer in zip(tf_layers, torch_layers):
            weights = tf_layer.get_weights()
            kernel, bias = weights

            # print(f"TF {tf_layer.name} {kernel.shape} -> Torch {torch_layer}")

            if len(kernel.shape) == 4:
                # TF Conv2D: H, W, in_channels, out_channels
                # Torch Conv2D: out_channels, in_channels, H, W
                kernel_torch = np.transpose(kernel, (3, 2, 0, 1))

            elif len(kernel.shape) == 2:
                # TF Dense: in_features, out_features
                # Torch Linear: out_features, in_features
                kernel_torch = kernel.T

            else:
                raise ValueError(f"Unknown kernel shape: {kernel.shape}")

            assert tuple(torch_layer.weight.shape) == tuple(kernel_torch.shape), (
                f"Weight shape mismatch:\n"
                f"TF layer: {tf_layer.name}, converted shape: {kernel_torch.shape}\n"
                f"Torch layer shape: {tuple(torch_layer.weight.shape)}"
            )

            assert tuple(torch_layer.bias.shape) == tuple(bias.shape), (
                f"Bias shape mismatch for {tf_layer.name}: "
                f"{bias.shape} vs {tuple(torch_layer.bias.shape)}"
            )

            torch_layer.weight.copy_(torch.tensor(kernel_torch, dtype=torch.float32))
            torch_layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))

    return torch_model

def VantasselAndBhochhibhoya2025Tf2Torch(to_waveform_model_wt):
    # to_waveform_model_wt = r'./data/model_weights/VantasselAndBhochhibhoya2025.weights.h5'
    model = fwi_models.VantasselAndBhochhibhoya2025(to_waveform_model_wt)
    torch_model = convert_tf_to_torch(model.tf_model, VantasselAndBhochhibhoya2025Torch())
    return model, torch_model