#порівняння швидкодії моделі застосунку з поширеними архітектурами на процесорі.
#для кожної архітектури: кількість параметрів, розмір файлу ваг, обсяг обчислень на один знімок
#і час прогнозу одного знімка 224 x 224. на швидкість впливає лише будова мережі, а не значення
#ваг, тому чужі архітектури створюються без завантаження ваг з інтернету.
#окремо вимірюється побудова теплових карт Grad-CAM: попередній спосіб (повний зворотний прохід
#і малювання через matplotlib) проти теперішнього (один прохід на всі карти).
#запуск: .venv\Scripts\python src\speed_models.py
import os
import sys
import json
import time
import platform
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision import models
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'app')]
from config import IMG_SIZE
from model import build_model

OUT = os.path.join(ROOT, 'results', 'speed_models.json')
#скільки разів запускати кожну модель до заміру, щоб прогрілись бібліотеки
WARMUP = 5


#архітектури для порівняння: назва, функція створення, пояснення для таблиці.
#усі, крім першої, мають 14 виходів, як модель застосунку
def architectures():
    def head(m, attr, idx=None):
        #замінює останній шар на 14 виходів, як це зроблено в model.py
        if idx is None:
            setattr(m, attr, nn.Linear(getattr(m, attr).in_features, 14))
        else:
            layer = getattr(m, attr)
            layer[idx] = nn.Linear(layer[idx].in_features, 14)
        return m
    return [
        ('ResNet-50, ImageNet (1000 класів)', lambda: models.resnet50(weights=None),
         'вихідна модель, з якої почалося навчання'),
        ('ResNet-50, CA-CB-Focal (застосунок)', lambda: build_model(pretrained=False, arch='resnet50'),
         'модель застосунку'),
        ('EfficientNet-B0', lambda: build_model(pretrained=False, arch='efficientnet_b0'),
         'друга архітектура дослідження'),
        ('DenseNet-121', lambda: head(models.densenet121(weights=None), 'classifier'),
         'архітектура CheXNet'),
        ('MobileNetV3-Large', lambda: head(models.mobilenet_v3_large(weights=None), 'classifier', 3),
         'полегшена архітектура для слабких пристроїв'),
        ('ViT-B/16', lambda: head(models.vit_b_16(weights=None), 'heads', 0),
         'трансформер для зображень'),
    ]


#час виконання fn у секундах: n замірів після прогріву
def timed(fn, n):
    for _ in range(WARMUP):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def stats(ts):
    a = np.asarray(ts)
    return {'n': len(a), 'mean': float(a.mean()), 'p50': float(np.percentile(a, 50)),
            'p95': float(np.percentile(a, 95))}


#обсяг обчислень одного прогнозу в мільярдах операцій з рухомою комою (GFLOPs)
def gflops(m, x):
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        m(x)
    return counter.get_total_flops() / 1e9


#попередній спосіб побудови карти, як у застосунку до зміни: зворотний прохід через усю мережу
#і малювання через matplotlib; потрібен лише як точка порівняння
def old_gradcam(app, model, pil, cls):
    import matplotlib.pyplot as plt
    x = app._tf(pil.convert('RGB')).unsqueeze(0)
    store = {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__('a', o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: store.__setitem__('g', go[0]))
    out = model(x)
    model.zero_grad()
    out[0, cls].backward()
    A, G = store['a'][0], store['g'][0]
    cam = torch.relu((G.mean(dim=(1, 2))[:, None, None] * A).sum(0))
    cam = cam / (cam.max() + 1e-8)
    h1.remove(); h2.remove()
    cam = np.array(Image.fromarray((cam.detach().numpy() * 255).astype('uint8'))
                   .resize((IMG_SIZE, IMG_SIZE))) / 255.
    base = np.array(pil.convert('RGB').resize((IMG_SIZE, IMG_SIZE)))
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.imshow(base); ax.imshow(cam, cmap='jet', alpha=0.45); ax.axis('off')
    fig.canvas.draw()
    img = Image.fromarray(np.array(fig.canvas.buffer_rgba()))
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=50, help='кількість вимірів для кожної моделі')
    args = ap.parse_args()
    torch.manual_seed(0)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    res = {'system': {'cpu': platform.processor(), 'torch': torch.__version__,
                      'torch_threads': torch.get_num_threads(), 'python': platform.python_version(),
                      'gpu': torch.cuda.is_available()},
           'n': args.n, 'img_size': IMG_SIZE, 'models': [], 'gradcam': {}}

    for name, make, note in architectures():
        m = make().eval()
        params = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            ts = timed(lambda: m(x), args.n)
        row = {'name': name, 'note': note, 'params_m': params / 1e6,
               #ваги зберігаються як 32-бітні числа, тобто 4 байти на параметр
               'size_mb': params * 4 / 2 ** 20, 'gflops': gflops(m, x), 'time': stats(ts)}
        res['models'].append(row)
        print(f"{name:38s} {row['params_m']:6.1f} млн  {row['size_mb']:6.0f} МБ  "
              f"{row['gflops']:5.1f} GFLOPs  P50 {row['time']['p50'] * 1000:6.0f} мс  "
              f"P95 {row['time']['p95'] * 1000:6.0f} мс", flush=True)

    #теплові карти на справжній моделі застосунку; знімок штучний, як і в benchmark.py
    import app
    rng = np.random.default_rng(0)
    pil = Image.fromarray(rng.integers(0, 255, (1024, 1024), dtype=np.uint8)).convert('RGB')
    n_cam = max(10, args.n // 5)
    old = stats(timed(lambda: old_gradcam(app, app.M_CA, pil, 0), n_cam))
    res['gradcam']['old_one_map'] = old
    print(f"\nкарта попереднім способом, 1 шт.: P50 {old['p50']:.2f} с", flush=True)
    for k in (1, 3, 6, 11):
        s = stats(timed(lambda: app._gradcams(app.M_CA, pil, list(range(k))), n_cam))
        res['gradcam'][f'new_{k}_maps'] = s
        print(f"карти теперішнім способом, {k:2d} шт.: P50 {s['p50']:.2f} с", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print(f'Збережено: {os.path.abspath(OUT)}')


if __name__ == '__main__':
    main()
