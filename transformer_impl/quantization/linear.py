import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedLinear(nn.Module):
    """Weight-only quantized Linear layer supporting INT8 and packed INT4 (group-wise)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 128,
        bias: bool = False,
        has_channel_scales: bool = False,
    ):
        super().__init__()
        assert bits in (4, 8), f"Only 4-bit and 8-bit quantization supported, got {bits}"
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = min(group_size, in_features) if in_features > 0 else group_size
        self.pad_in = (self.group_size - (in_features % self.group_size)) % self.group_size
        self.padded_in = in_features + self.pad_in
        self.num_groups = self.padded_in // self.group_size

        if bits == 8:
            self.register_buffer("qweight", torch.zeros(out_features, self.padded_in, dtype=torch.int8))
        else:
            # Two 4-bit unsigned values packed per uint8 byte
            assert self.padded_in % 2 == 0
            self.register_buffer("qweight", torch.zeros(out_features, self.padded_in // 2, dtype=torch.uint8))

        self.register_buffer("scales", torch.ones(out_features, self.num_groups, dtype=torch.float16))
        self.register_buffer("zeros", torch.zeros(out_features, self.num_groups, dtype=torch.float16))
        if has_channel_scales:
            self.register_buffer("channel_scales", torch.ones(in_features, dtype=torch.float32))
        else:
            self.channel_scales = None

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @staticmethod
    def from_float(
        linear: nn.Linear,
        bits: int = 4,
        group_size: int = 128,
        channel_scales: torch.Tensor | None = None,
        quantized_weight: torch.Tensor | None = None,
    ) -> "QuantizedLinear":
        has_cs = channel_scales is not None
        ql = QuantizedLinear(
            linear.in_features,
            linear.out_features,
            bits=bits,
            group_size=group_size,
            bias=linear.bias is not None,
            has_channel_scales=has_cs,
        ).to(linear.weight.device)
        if linear.bias is not None:
            ql.bias.data.copy_(linear.bias.data)
        w = (quantized_weight if quantized_weight is not None else linear.weight.data).float()
        if channel_scales is not None:
            cs = channel_scales.to(w.device).float().clamp_min(1e-6)
            ql.channel_scales.copy_(cs)
            w = w * cs.unsqueeze(0)
        ql.pack_weights(w)
        return ql

    def pack_weights(self, weight: torch.Tensor):
        w = weight.float()
        if self.pad_in > 0:
            w = F.pad(w, (0, self.pad_in))
        w_g = w.view(self.out_features, self.num_groups, self.group_size)

        if self.bits == 8:
            # Symmetric INT8 [-127, 127]
            max_val = w_g.abs().amax(dim=-1).clamp_min(1e-8)
            scales = max_val / 127.0
            q = torch.clamp(torch.round(w_g / scales.unsqueeze(-1)), -127, 127).to(torch.int8)
            self.qweight.copy_(q.view(self.out_features, self.padded_in))
            self.scales.copy_(scales.to(torch.float16))
            self.zeros.zero_()
        else:
            # Asymmetric INT4 [0, 15] packed into uint8
            w_min = w_g.amin(dim=-1)
            w_max = w_g.amax(dim=-1)
            scales = ((w_max - w_min) / 15.0).clamp_min(1e-8)
            zeros = w_min
            q = torch.clamp(torch.round((w_g - zeros.unsqueeze(-1)) / scales.unsqueeze(-1)), 0, 15).to(torch.uint8)
            q_flat = q.view(self.out_features, self.padded_in)
            packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
            self.qweight.copy_(packed)
            self.scales.copy_(scales.to(torch.float16))
            self.zeros.copy_(zeros.to(torch.float16))

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.bits == 8:
            w_q = self.qweight.float().view(self.out_features, self.num_groups, self.group_size)
            w = w_q * self.scales.float().unsqueeze(-1)
        else:
            low = (self.qweight & 0x0F).float()
            high = ((self.qweight >> 4) & 0x0F).float()
            unpacked = torch.stack([low, high], dim=-1).view(self.out_features, self.num_groups, self.group_size)
            w = unpacked * self.scales.float().unsqueeze(-1) + self.zeros.float().unsqueeze(-1)
        w = w.view(self.out_features, self.padded_in)[:, : self.in_features]
        return w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channel_scales is not None:
            x = x / self.channel_scales.to(x.dtype)
        w = self.dequantize(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    def memory_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        total += self.zeros.numel() * self.zeros.element_size()
        if self.channel_scales is not None:
            total += self.channel_scales.numel() * self.channel_scales.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total
