"""U-Net (ResNet34), SegFormer (MiT-B1), FFT 2-stream 모델 (4절).

모듈과 속성 이름은 공개한 체크포인트와 같다. 이름을 바꾸면 체크포인트를 불러올 수 없다.
모든 모델은 uint8 RGB 배치 (B, 3, H, W)를 받고 (H, W는 32의 배수),
(마스크 로짓 (B, 1, H, W), 이미지 로짓 (B,))을 돌려준다.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def _retry(fn, what, tries=4):
    for t in range(tries):
        try:
            return fn()
        except Exception as e:  # 사전학습 가중치를 받을 때의 네트워크 오류
            if t == tries - 1:
                raise RuntimeError(f"{what} failed after {tries} attempts; check the internet connection") from e
            print(f"{what}: retry {t + 1} ({type(e).__name__})", flush=True)
            time.sleep(5 * (t + 1))


class Normalize(nn.Module):
    """uint8 -> [0, 1] (주파수 스트림용)과 ImageNet 정규화 값 (RGB 인코더용)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        raw = x.float() / 255.0
        return raw, (raw - self.mean) / self.std


def cbr(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ResNetEncoder(nn.Module):
    """torchvision ResNet. 1/2, 1/4, 1/8, 1/16, 1/32 해상도의 특징을 돌려준다."""
    chs = (64, 64, 128, 256, 512)

    def __init__(self, depth, pretrained):
        super().__init__()
        import torchvision.models as tvm
        name = f"resnet{depth}"
        net = _retry(lambda: tvm.get_model(name, weights="IMAGENET1K_V1" if pretrained else None), f"downloading {name}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x):
        out = [self.stem(x)]
        x = self.pool(out[0])
        for layer in self.layers:
            x = layer(x)
            out.append(x)
        return out


class UNetDecoder(nn.Module):
    def __init__(self, enc, dec=(256, 128, 64, 48, 24)):
        super().__init__()
        skips = list(enc[:-1])[::-1] + [0]  # 1/16, 1/8, 1/4, 1/2, 마지막은 skip 없이 원래 해상도
        self.blocks = nn.ModuleList()
        c = enc[-1]
        for s, d in zip(skips, dec):
            self.blocks.append(nn.Sequential(cbr(c + s, d), cbr(d, d)))
            c = d
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, feats):
        skips = feats[:-1][::-1]
        x = feats[-1]
        for i, block in enumerate(self.blocks):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            if i < len(skips):
                x = torch.cat([x, skips[i]], 1)
            x = block(x)
        return self.out(x)


class ClsHead(nn.Module):
    """가장 깊은 특징을 평균·최댓값 풀링해 이미지 단위 조작 점수를 낸다."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * c, 1))

    def forward(self, x):
        return self.fc(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)).squeeze(1)


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.norm = Normalize()
        self.encoder = ResNetEncoder(34, pretrained)
        self.decoder = UNetDecoder(self.encoder.chs)
        self.cls = ClsHead(self.encoder.chs[-1])

    def forward(self, x):
        feats = self.encoder(self.norm(x)[1])
        return self.decoder(feats), self.cls(feats[-1])


class SegFormer(nn.Module):
    """MiT-B1 인코더 (Hugging Face nvidia/mit-b1)와 all-MLP 디코더."""

    def __init__(self, pretrained=True, d=256):
        super().__init__()
        from transformers import SegformerConfig, SegformerModel
        self.norm = Normalize()
        if pretrained:
            self.encoder = _retry(lambda: SegformerModel.from_pretrained("nvidia/mit-b1"), "downloading MiT-B1")
        else:
            self.encoder = SegformerModel(SegformerConfig(hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2]))
        chs = (64, 128, 320, 512)
        self.proj = nn.ModuleList([nn.Conv2d(c, d, 1) for c in chs])
        self.fuse = nn.Sequential(cbr(4 * d, d, 1), nn.Dropout2d(0.1))
        self.out = nn.Conv2d(d, 1, 1)
        self.cls = ClsHead(chs[-1])

    def forward(self, x):
        size = x.shape[-2:]
        feats = self.encoder(pixel_values=self.norm(x)[1], output_hidden_states=True, return_dict=True).hidden_states
        t = feats[0].shape[-2:]
        y = [F.interpolate(p(f), size=t, mode="bilinear", align_corners=False) for p, f in zip(self.proj, feats)]
        seg = self.out(self.fuse(torch.cat(y, 1)))
        return F.interpolate(seg, size=size, mode="bilinear", align_corners=False), self.cls(feats[-1])


class FrequencyInput(nn.Module):
    """주파수 스트림의 입력 (float32로 계산):
    (1) 이미지 전체의 고주파 잔차 (푸리에 영역의 가우시안 고역 통과, 3채널)
    (2) 간격 4로 움직이는 8x8 창의 로그 진폭 스펙트럼 (1/4 해상도 40채널). JPEG 블록 크기의 주기 성분을 보기 위한 입력.
    """
    win, stride = 8, 4

    def __init__(self, cutoff=0.1):
        super().__init__()
        self.cutoff = cutoff
        w = torch.hann_window(self.win, periodic=False)
        self.register_buffer("hann", (w[:, None] * w[None, :])[None, None], persistent=False)

    def forward(self, raw):
        with torch.autocast(device_type=raw.device.type, enabled=False):
            raw = raw.float()
            b, _, h, w = raw.shape
            fy = torch.fft.fftfreq(h, device=raw.device)[:, None]
            fx = torch.fft.rfftfreq(w, device=raw.device)[None, :]
            highpass = 1 - torch.exp(-(fy ** 2 + fx ** 2) / (2 * self.cutoff ** 2))
            res = torch.fft.irfft2(torch.fft.rfft2(raw) * highpass, s=(h, w))
            k, s = self.win, self.stride
            gray = raw.mean(1, keepdim=True)
            pad = (k - s) // 2
            patch = F.unfold(F.pad(gray, (pad,) * 4, mode="reflect"), k, stride=s)  # B, 64, L
            patch = patch.transpose(1, 2).reshape(b, -1, k, k)
            patch = (patch - patch.mean((2, 3), keepdim=True)) * self.hann
            amp = torch.log1p(100 * torch.fft.rfft2(patch).abs())  # B, L, 8, 5
            amp = amp.flatten(2).transpose(1, 2).reshape(b, -1, h // s, w // s)
        return res * 10, amp


class FFT2Stream(nn.Module):
    """위 U-Net에 주파수 스트림(FrequencyInput 위의 ResNet18 층)을 더한 모델. 다섯 해상도마다 두 스트림의
    특징을 이어 붙여 1x1 합성곱으로 합친다."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.norm = Normalize()
        self.freq = FrequencyInput()
        self.encoder = ResNetEncoder(34, pretrained)
        self.res_bn = nn.BatchNorm2d(3)
        self.res1 = cbr(3, 32, 3, 2)
        self.res2 = cbr(32, 64, 3, 2)
        self.amp = nn.Sequential(nn.BatchNorm2d(40), cbr(40, 64, 1))
        self.mix = cbr(128, 64, 1)
        enc = ResNetEncoder(18, pretrained)
        self.freq_layers = enc.layers
        chs = self.encoder.chs
        fch = (32, 64, 128, 256, 512)
        self.fuse = nn.ModuleList([cbr(c + f, c, 1) for c, f in zip(chs, fch)])
        self.decoder = UNetDecoder(chs)
        self.cls = ClsHead(chs[-1])

    def forward(self, x):
        raw, rgb = self.norm(x)
        feats = self.encoder(rgb)
        res, amp = self.freq(raw)
        if self.training and res.device.type == "mps":
            # Apple GPU의 torch 2.15는 입력이 requires_grad가 아니면 BatchNorm 역전파에서 멈춘다. 기울기가 필요
            # 없는 주파수 입력에 requires_grad를 켜서 이를 피한다. 순전파와 파라미터 기울기는 바뀌지 않는다.
            res, amp = res.detach().requires_grad_(), amp.detach().requires_grad_()
        r1 = self.res1(self.res_bn(res))
        f = self.mix(torch.cat([self.res2(r1), self.amp(amp)], 1))
        ff = [r1]
        for layer in self.freq_layers:
            f = layer(f)
            ff.append(f)
        feats = [m(torch.cat([a, b], 1)) for m, a, b in zip(self.fuse, feats, ff)]
        return self.decoder(feats), self.cls(feats[-1])


def build_model(name, pretrained=True):
    return {"unet": UNet, "segformer": SegFormer, "fft2stream": FFT2Stream}[name](pretrained)
