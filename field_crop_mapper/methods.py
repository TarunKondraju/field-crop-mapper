"""The mapping methods that can be picked in the app. Each is trained on your own marks (see train_methods.py)
and saved in workspace/models. predict(img, method) takes a BGR image at 10 cm and returns (class map, class names).
"together" gives each pixel the class that most trained methods chose; a tie stays "Non-crop"."""
import os
import numpy as np, cv2
from . import config

LABELS = dict(yolo='YOLO26', segformer='SegFormer', unet='U-Net', deeplab='DeepLabv3', dinov2='DINOv2', rf='Random forest')
S, STRIDE = 512, 384
PROGRESS = dict(text='', done=0.0)      # what the running job is doing, read by the page
_PART = ['', 0, 1]                        # method name, its number, how many methods
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def path(name):
    if name == 'yolo':
        return config.WEIGHTS
    return os.path.join(config.WORK, 'models', name + ('.joblib' if name == 'rf' else '.pt'))


def available():
    return [n for n in LABELS if os.path.exists(path(n))]


def report(share):
    name, k, n = _PART
    PROGRESS.update(text='Running %s%s' % (name, ' (%d of %d)' % (k + 1, n) if n > 1 else ''), done=(k + share) / n)


def tiles(h, w):
    ys = list(range(0, max(h - S, 0) + 1, STRIDE)); xs = list(range(0, max(w - S, 0) + 1, STRIDE))
    if h > S and ys[-1] != h - S: ys.append(h - S)
    if w > S and xs[-1] != w - S: xs.append(w - S)
    return [(y, x) for y in ys for x in xs]


def _tiled(img, classes_of):
    h, w = img.shape[:2]; out = np.zeros((h, w), np.uint8); edge = (S - STRIDE) // 2
    todo = tiles(h, w)
    for i, (y, x) in enumerate(todo):
        report(i / len(todo))
        a = img[y:y + S, x:x + S]; th, tw = a.shape[:2]
        if a.sum(2).max() <= 15:
            continue
        p = classes_of(cv2.copyMakeBorder(a, 0, S - th, 0, S - tw, cv2.BORDER_CONSTANT))
        t, l = (edge if y else 0), (edge if x else 0)
        out[y + t:y + th, x + l:x + tw] = p[t:th, l:tw]
    return out


# ---- random forest on colour and texture ------------------------------------
def features(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    b, g, r = [img[..., i].astype(np.float32) for i in range(3)]
    exg = (2 * g - r - b) / (r + g + b + 1)
    L = lab[..., 0]
    grad = cv2.magnitude(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1))
    out = [img.astype(np.float32), lab, hsv, exg[..., None]]
    for k in (5, 15, 45):                                        # 0.5 m, 1.5 m and 4.5 m neighbourhoods
        for x in (L, exg, lab[..., 1], lab[..., 2]):
            mean = cv2.blur(x, (k, k))
            out.append(mean[..., None])
            out.append(np.sqrt(np.maximum(cv2.blur(x * x, (k, k)) - mean * mean, 0))[..., None])
        out.append(cv2.blur(grad, (k, k))[..., None])
    return np.concatenate(out, axis=2).astype(np.float32)


def _forest(img, step=4, chunk=1024, pad=32):
    import joblib
    saved = joblib.load(path('rf'))
    rf = saved['model']
    h, w = img.shape[:2]; out = np.zeros((h, w), np.uint8)
    for y in range(0, h, chunk):
        for x in range(0, w, chunk):
            report((y + chunk * x / w) / h)
            part = img[y:y + chunk, x:x + chunk]
            if part.sum(2).max() <= 15:
                continue
            y0, x0 = max(y - pad, 0), max(x - pad, 0)
            f = features(img[y0:y + chunk + pad, x0:x + chunk + pad])[y - y0:, x - x0:][:part.shape[0], :part.shape[1]]
            g = f[::step, ::step]
            p = rf.predict(g.reshape(-1, g.shape[2])).astype(np.uint8).reshape(g.shape[:2])
            out[y:y + f.shape[0], x:x + f.shape[1]] = cv2.resize(p, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
    return out, saved['names']


# ---- networks ----------------------------------------------------------------
def network(name, n, pretrained=False):
    """An untrained network with n classes; pretrained=True loads the public starting weights (for training)."""
    import torch
    import torch.nn.functional as F
    nn = torch.nn

    def up(y, like):
        return F.interpolate(y, size=like.shape[-2:], mode='bilinear', align_corners=False)

    if name == 'unet':
        import torchvision
        e = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        class UNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)
                self.pool = e.maxpool
                self.enc = nn.ModuleList([e.layer1, e.layer2, e.layer3, e.layer4])
                self.up = nn.ModuleList([block(768, 256), block(384, 128), block(192, 64), block(128, 64)])
                self.head = nn.Conv2d(64, n, 1)

            def forward(self, x):
                skips = [self.stem(x)]
                y = self.pool(skips[0])
                for layer in self.enc:
                    y = layer(y); skips.append(y)
                y = skips.pop()
                for join in self.up:
                    s = skips.pop()
                    y = join(torch.cat([up(y, s), s], 1))
                return up(self.head(y), x)
        return UNet()

    if name == 'deeplab':
        import torchvision

        class DeepLab(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torchvision.models.segmentation.deeplabv3_resnet50(
                    weights=None, weights_backbone='IMAGENET1K_V2' if pretrained else None, num_classes=n)

            def forward(self, x):
                return self.net(x)['out']
        return DeepLab()

    if name == 'segformer':
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        source = os.environ.get('FCM_MIT_B2', 'nvidia/mit-b2')
        if pretrained:
            body = SegformerForSemanticSegmentation.from_pretrained(source, num_labels=n)
        else:
            body = SegformerForSemanticSegmentation(SegformerConfig(           # the MiT-B2 shape
                depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768, num_labels=n))

        class SegFormer(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = body

            def forward(self, x):
                return up(self.net(pixel_values=x).logits, x)
        return SegFormer()

    if name == 'dinov2':
        local = os.environ.get('FCM_DINOV2_REPO')
        backbone = torch.hub.load(local or 'facebookresearch/dinov2', 'dinov2_vits14',
                                  source='local' if local else 'github', pretrained=False, verbose=False)
        if pretrained:
            weights = os.environ.get('FCM_DINOV2_WEIGHTS')
            state = torch.load(weights, map_location='cpu', weights_only=True) if weights else torch.hub.load_state_dict_from_url(
                'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth', map_location='cpu')
            backbone.load_state_dict(state)
        backbone.requires_grad_(False)

        class Dino(nn.Module):
            """DINOv2 ViT-S/14 kept frozen; only a small decoder on its last four layers is trained."""
            def __init__(self):
                super().__init__()
                self.backbone = backbone
                self.head = nn.Sequential(nn.Conv2d(4 * 384, 256, 1), nn.BatchNorm2d(256), nn.ReLU(),
                                          nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, n, 1))

            def forward(self, x):
                size = [round(v * 1.35 / 14) * 14 for v in x.shape[-2:]]          # the network reads 14-pixel patches
                big = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
                with torch.no_grad():
                    feats = self.backbone.get_intermediate_layers(big, n=4, reshape=True, norm=True)
                return up(self.head(torch.cat(feats, 1)), x)
        return Dino()
    raise ValueError('Unknown method: ' + name)


def to_tensor(a):
    import torch
    return torch.from_numpy(((a[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def _device():
    import torch
    # leave the GPU alone when it is short of memory, e.g. while a model is training
    return 'cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2.5e9 else 'cpu'


def predict_one(img, name):
    if not os.path.exists(path(name)):
        raise RuntimeError('%s has not been trained yet (see the README).' % LABELS[name])
    if name == 'rf':
        return _forest(img)
    import torch
    dev = _device()
    if name == 'yolo':
        from ultralytics import YOLO
        model = YOLO(path(name))
        names = [model.names[i] for i in sorted(model.names)]

        def classes_of(a):
            r = model.predict(a, imgsz=S, device=0 if dev == 'cuda' else 'cpu', verbose=False)[0]
            return r.semantic_mask.data.cpu().numpy().astype(np.uint8)
    else:
        saved = torch.load(path(name), map_location='cpu', weights_only=True)
        names = saved['names']
        net = network(name, len(names))
        net.load_state_dict(saved['state']); net.to(dev).eval()

        def classes_of(a):
            with torch.no_grad():
                return net(to_tensor(a)[None].to(dev))[0].argmax(0).cpu().numpy().astype(np.uint8)
    out = _tiled(img, classes_of)
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out, names


def predict(img, method='yolo'):
    """(class map, class names, pixels on which at least 5 in 6 of the methods agree, or None for one method)."""
    pictured = img.sum(2) > 15
    if method != 'together':
        _PART[:] = LABELS[method], 0, 1; report(0)
        out, names = predict_one(img, method)
        out[~pictured] = 0
        return out, names, None
    have = available()
    if len(have) < 3:
        raise RuntimeError('"Together" needs at least three trained methods; %d found.' % len(have))
    maps, names = [], None
    for k, m in enumerate(have):
        _PART[:] = LABELS[m], k, len(have); report(0)
        out, its = predict_one(img, m)
        if names is None:
            names = its
        elif its != names:
            raise RuntimeError('%s was trained with other crops than the rest. Train it again.' % LABELS[m])
        maps.append(out)
    votes = np.stack([sum((p == c).astype(np.uint8) for p in maps) for c in range(len(names))])
    top = votes.max(0)
    out = votes.argmax(0).astype(np.uint8)
    out[((votes == top).sum(0) > 1) | ~pictured] = 0
    return out, names, (top >= np.ceil(len(have) * 5 / 6)) & pictured
