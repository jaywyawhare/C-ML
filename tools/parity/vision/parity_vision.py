"""Numerical parity of the C-ML vision zoo against torchvision (random init, eval mode).

Usage: parity_vision.py <driver> <workdir> [model ...]
"""

import copy
import os
import re
import subprocess
import sys

import torch
import torchvision
from safetensors.torch import load_file, save_file
from torchvision.models.convnext import CNBlockConfig, ConvNeXt
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.models.detection.image_list import ImageList

DRIVER, WORK = sys.argv[1], sys.argv[2]
TOL = 1e-4
FAILED = []


def c_keys(name):
    path = os.path.join(WORK, f"keys_{name}.txt")
    subprocess.run([DRIVER, name, "keys", path], check=True, stdout=subprocess.DEVNULL)
    out = []
    for line in open(path):
        parts = line.split()
        out.append((parts[1], tuple(int(v) for v in parts[2:])))
    return out


def randomize(model, seed):
    """Give every constant-initialised tensor (biases, norms, BN stats, tokens) random values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in model.state_dict(keep_vars=True).items():
            if not t.is_floating_point():
                continue
            if t.numel() > 1 and float(t.std()) > 0:
                continue
            if name.endswith("running_var"):
                t.copy_(torch.rand(t.shape, generator=g) + 0.5)
            else:
                base = float(t.flatten()[0]) if t.numel() else 0.0
                base = base if abs(base) > 0.1 else 0.0
                t.copy_(base + 0.1 * torch.randn(t.shape, generator=g))


def calibrate_bn(module, shape, seed):
    """Set BatchNorm running stats from a random batch so activations stay O(1) like a trained net."""
    bns = [m for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    module.train()
    with torch.no_grad():
        module(torch.randn(shape, generator=torch.Generator().manual_seed(seed + 1000)))
    module.eval()


def fpn_interleave(keys):
    """torchvision lists all FPN inner blocks then all layer blocks; C-ML pairs them per level."""
    inner = [k for k in keys if ".fpn.inner_blocks." in k]
    layer = [k for k in keys if ".fpn.layer_blocks." in k]
    if not inner:
        return keys
    first = keys.index(inner[0])
    rest = [k for k in keys if k not in inner and k not in layer]
    levels = sorted({int(re.search(r"blocks\.(\d+)\.", k).group(1)) for k in inner})
    merged = []
    for lv in levels:
        merged += [k for k in inner if f"inner_blocks.{lv}." in k]
        merged += [k for k in layer if f"layer_blocks.{lv}." in k]
    return rest[:first] + merged + rest[first:]


def ordered(sd, keys):
    return [sd[k] for k in keys]


def default_tensors(model):
    sd = model.state_dict()
    keys = fpn_interleave([k for k in sd if not k.endswith("num_batches_tracked")])
    return ordered(sd, keys)


def vit_tensors(model):
    sd = model.state_dict()
    out = [sd["class_token"], sd["encoder.pos_embedding"], sd["conv_proj.weight"], sd["conv_proj.bias"]]
    i = 0
    while f"encoder.layers.encoder_layer_{i}.ln_1.weight" in sd:
        p = f"encoder.layers.encoder_layer_{i}."
        w = sd[p + "self_attention.in_proj_weight"].chunk(3)
        b = sd[p + "self_attention.in_proj_bias"].chunk(3)
        out += [sd[p + "ln_1.weight"], sd[p + "ln_1.bias"]]
        for j in range(3):
            out += [w[j], b[j]]
        out += [sd[p + "self_attention.out_proj.weight"], sd[p + "self_attention.out_proj.bias"]]
        out += [sd[p + "ln_2.weight"], sd[p + "ln_2.bias"]]
        out += [sd[p + "mlp.0.weight"], sd[p + "mlp.0.bias"], sd[p + "mlp.3.weight"], sd[p + "mlp.3.bias"]]
        i += 1
    out += [sd["encoder.ln.weight"], sd["encoder.ln.bias"], sd["heads.head.weight"], sd["heads.head.bias"]]
    return out


def export(name, tensors):
    keys = c_keys(name)
    if len(keys) != len(tensors):
        raise SystemExit(f"{name}: C-ML has {len(keys)} tensors, torch {len(tensors)}")
    blob = {}
    for i, ((path, shape), t) in enumerate(zip(keys, tensors)):
        if tuple(t.shape) != shape:
            raise SystemExit(f"{name}: tensor {i} {path} C-ML {shape} vs torch {tuple(t.shape)}")
        blob[f"t{i:05d}"] = t.detach().float().contiguous()
    path = os.path.join(WORK, f"w_{name}.safetensors")
    save_file(blob, path)
    return path


def run_c(name, weights, inputs, op=False):
    inp = os.path.join(WORK, f"in_{name}.safetensors")
    out = os.path.join(WORK, f"out_{name}.safetensors")
    save_file({k: v.detach().float().contiguous() for k, v in inputs.items()}, inp)
    cmd = [DRIVER, "op", name, inp, out] if op else [DRIVER, name, "run", weights, inp, out]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{name}: driver failed\n{r.stderr[-2000:]}")
    return load_file(out)


def compare(label, ref, got, tol=TOL, ref64=None):
    """C-ML vs the torch fp32 result; with an fp64 reference, C-ML passes when its error against
    fp64 is within tol * scale or within 2x torch fp32's own error (fp32 conditioning)."""
    ref = ref.detach().double()
    got = got.detach().double().reshape(ref.shape)
    diff = float((ref - got).abs().max()) if ref.numel() else 0.0
    scale = max(float(ref.abs().max()) if ref.numel() else 0.0, 1e-12)
    bound = tol * max(scale, 1.0)
    extra = ""
    if ref64 is not None:
        ref64 = ref64.detach().double()
        err_c = float((got - ref64).abs().max()) if ref.numel() else 0.0
        err_t = float((ref - ref64).abs().max()) if ref.numel() else 0.0
        ok = err_c <= max(bound, 2.0 * err_t)
        extra = f"  vs fp64: C-ML {err_c:.2e} torch32 {err_t:.2e}"
    else:
        ok = diff <= bound
    print(f"  {label:<34} max|diff| {diff:.3e}  max|ref| {scale:.3e}  rel {diff / scale:.2e}{extra}  "
          f"{'OK' if ok else 'FAIL'}")
    if not ok:
        FAILED.append(label)
    return ok


def fp64(model):
    return copy.deepcopy(model).double()


def classifier(name, model, shape, seed, tensors=default_tensors):
    torch.manual_seed(seed)
    randomize(model, seed)
    calibrate_bn(model, (4,) + tuple(shape[1:]), seed)
    x = torch.randn(shape)
    with torch.no_grad():
        ref = model(x)
        ref64 = fp64(model)(x.double())
    out = run_c(name, export(name, tensors(model)), {"x": x})
    print(name)
    compare("logits", ref, out["out"], ref64=ref64)


def retinanet_ref(m, x):
    with torch.no_grad():
        feats = list(m.backbone(x).values())
        return feats, m.head(feats)


def retinanet():
    from torchvision.models.detection import retinanet_resnet50_fpn

    torch.manual_seed(5)
    m = retinanet_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91).eval()
    randomize(m, 5)
    calibrate_bn(m.backbone.body, (2, 3, 128, 128), 5)
    x = torch.randn(1, 3, 128, 128)
    feats, head = retinanet_ref(m, x)
    _, head64 = retinanet_ref(fp64(m), x.double())
    out = run_c("retinanet", export("retinanet", default_tensors(m)), {"x": x})["out"]
    print("retinanet")
    start = 0
    for lv, f in enumerate(feats):
        sl = slice(start, start + f.shape[-2] * f.shape[-1] * 9)
        compare(f"P{lv + 3} cls_logits", head["cls_logits"][:, sl], out[:, sl, :91],
                ref64=head64["cls_logits"][:, sl])
        compare(f"P{lv + 3} bbox_regression", head["bbox_regression"][:, sl], out[:, sl, 91:],
                ref64=head64["bbox_regression"][:, sl])
        start = sl.stop


def maskrcnn_ref(m, x, boxes):
    """torchvision Mask R-CNN internals on an already-preprocessed image (no resize/normalize)."""
    H, W = x.shape[-2:]
    names = ["0", "1", "2", "3"]
    r = {}
    with torch.no_grad():
        feats = m.backbone(x)
        il = ImageList(x, [(H, W)])
        r["obj"], r["del"] = m.rpn.head(list(feats.values()))
        r["feats"] = list(feats.values())
        proposals, _ = m.rpn(il, feats)
        r["dets"] = m.roi_heads(feats, proposals, il.image_sizes)[0][0]
        fl = [feats[k] for k in names]
        scales, mapper = torchvision.ops.poolers._setup_scales(fl, [(H, W)], 224, 4)
        lv = mapper([boxes])
        for size in (7, 14):
            r[(size, 0)] = torchvision.ops.MultiScaleRoIAlign(names, size, 2)(feats, [boxes], [(H, W)])
            res = torch.zeros(boxes.shape[0], fl[0].shape[1], size, size, dtype=x.dtype)
            for li, (f, sc) in enumerate(zip(fl, scales)):
                idx = torch.where(lv == li)[0]
                rois = torch.cat([torch.zeros(len(idx), 1, dtype=x.dtype), boxes[idx]], 1)
                res[idx] = torchvision.ops.roi_align(f, rois, size, sc, 2, aligned=True)
            r[(size, 1)] = res
    return r


def maskrcnn():
    from torchvision.models.detection import maskrcnn_resnet50_fpn

    torch.manual_seed(6)
    m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=5).eval()
    randomize(m, 6)
    calibrate_bn(m.backbone.body, (2, 3, 128, 128), 6)
    x = torch.randn(1, 3, 128, 128)
    g = torch.Generator().manual_seed(7)
    xy = torch.rand(24, 2, generator=g) * 90
    wh = torch.rand(24, 2, generator=g) * 100 + 2
    boxes = torch.cat([xy, (xy + wh).clamp(max=127)], 1)
    ref = maskrcnn_ref(m, x, boxes)
    ref64 = maskrcnn_ref(fp64(m), x.double(), boxes.double())
    out = run_c("maskrcnn", export("maskrcnn", default_tensors(m)), {"x": x, "boxes": boxes})
    print("maskrcnn")
    for lv in range(5):
        compare(f"FPN level {lv}", ref["feats"][lv], out[f"feat{lv}"], ref64=ref64["feats"][lv])
        compare(f"RPN objectness L{lv}", ref["obj"][lv], out[f"obj{lv}"], ref64=ref64["obj"][lv])
        compare(f"RPN deltas L{lv}", ref["del"][lv], out[f"del{lv}"], ref64=ref64["del"][lv])
    for size in (7, 14):
        for aligned in (0, 1):
            compare(f"MultiScaleRoIAlign {size} aligned={aligned}", ref[(size, aligned)],
                    out[f"msroi{size}_a{aligned}"], ref64=ref64[(size, aligned)])
    d, d64 = ref["dets"], ref64["dets"]
    n_ref, n64 = d["boxes"].shape[0], d64["boxes"].shape[0]
    n_got = out["det_boxes"].shape[0] if "det_boxes" in out else 0
    print(f"  detections: torchvision fp32 {n_ref}, fp64 {n64}, C-ML {n_got}")
    if n_got != n64 or n_ref != n64:
        FAILED.append("maskrcnn detection count")
        return
    if n64:
        compare("detection boxes", d["boxes"], out["det_boxes"], ref64=d64["boxes"])
        compare("detection scores", d["scores"], out["det_scores"], ref64=d64["scores"])
        compare("detection labels", d["labels"], out["det_labels"], 0, ref64=d64["labels"])
        compare("detection masks", d["masks"], out["det_masks"], ref64=d64["masks"])


def roi_ops():
    g = torch.Generator().manual_seed(11)
    print("roi_align / nms")
    x = torch.randn(2, 3, 17, 23, generator=g)
    n = 40
    xy = torch.rand(n, 2, generator=g) * 30 - 4
    wh = torch.rand(n, 2, generator=g) * 25
    rois = torch.cat([torch.randint(0, 2, (n, 1), generator=g).float(), xy, xy + wh], 1)
    for (oh, ow, scale, ratio, aligned) in [(7, 7, 0.5, 2, 0), (7, 7, 0.5, 2, 1), (5, 3, 0.75, 0, 0),
                                           (5, 3, 0.75, 0, 1), (2, 2, 1.0, 3, 0)]:
        ref = torchvision.ops.roi_align(x, rois, (oh, ow), scale, ratio, bool(aligned))
        meta = torch.tensor([oh, ow, scale, ratio, aligned], dtype=torch.float32)
        got = run_c("roi_align", None, {"x": x, "rois": rois, "meta": meta}, op=True)["out"]
        compare(f"roi_align {oh}x{ow} s={scale} r={ratio} al={aligned}", ref, got, 1e-5)
    for trial, thr in enumerate([0.3, 0.5, 0.7]):
        n = 300
        xy = torch.rand(n, 2, generator=g) * 100
        boxes = torch.cat([xy, xy + torch.rand(n, 2, generator=g) * 40 + 1], 1)
        scores = torch.rand(n, generator=g)
        cats = torch.randint(0, 4, (n,), generator=g)
        ref = torchvision.ops.nms(boxes, scores, thr)
        refb = torchvision.ops.batched_nms(boxes, scores, cats, thr)
        got = run_c("nms", None, {"boxes": boxes, "scores": scores, "cats": cats.float(),
                                  "meta": torch.tensor([thr])}, op=True)
        same = torch.equal(ref.float(), got["keep"]) and torch.equal(refb.float(), got["keep_batched"])
        print(f"  nms iou={thr}: torchvision {len(ref)}/{len(refb)} kept, C-ML "
              f"{got['keep'].numel()}/{got['keep_batched'].numel()} {'OK' if same else 'FAIL'}")
        if not same:
            FAILED.append(f"nms {thr}")


def yolo_reference(levels, conf, iou, max_det, reg_max=16):
    """Ultralytics Detect inference + non_max_suppression, re-implemented from the v8 sources."""
    strides = [8, 16, 32]
    b = levels[0].shape[0]
    no = levels[0].shape[1]
    nc = no - 4 * reg_max
    points, stride_t = [], []
    for f, s in zip(levels, strides):
        h, w = f.shape[2:]
        sx = torch.arange(w, dtype=torch.float32) + 0.5
        sy = torch.arange(h, dtype=torch.float32) + 0.5
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_t.append(torch.full((h * w, 1), s, dtype=torch.float32))
    anchors = torch.cat(points).transpose(0, 1)
    strides_all = torch.cat(stride_t).transpose(0, 1)
    x_cat = torch.cat([xi.view(b, no, -1) for xi in levels], 2)
    box, cls = x_cat.split((reg_max * 4, nc), 1)
    proj = torch.arange(reg_max, dtype=torch.float32)
    a = box.shape[2]
    dist = (box.view(b, 4, reg_max, a).transpose(2, 1).softmax(1) * proj.view(1, reg_max, 1, 1)).sum(1)
    lt, rb = dist.chunk(2, 1)
    x1y1 = anchors.unsqueeze(0) - lt
    x2y2 = anchors.unsqueeze(0) + rb
    dbox = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1) * strides_all
    y = torch.cat((dbox, cls.sigmoid()), 1)
    dets = []
    pred = y.transpose(-1, -2).clone()
    xy, wh = pred[..., :2].clone(), pred[..., 2:4].clone()
    pred[..., 0:2] = xy - wh / 2
    pred[..., 2:4] = xy + wh / 2
    for xi in range(b):
        x = pred[xi]
        scores_all = x[:, 4:]
        conf_v, j = scores_all.max(1, keepdim=True)
        x = torch.cat((x[:, :4], conf_v, j.float()), 1)[conf_v.view(-1) > conf]
        if x.shape[0] > 30000:
            x = x[x[:, 4].argsort(descending=True)[:30000]]
        c = x[:, 5:6] * 7680
        keep = torchvision.ops.nms(x[:, :4] + c, x[:, 4], iou)[:max_det]
        dets.append(x[keep])
    return y, dets


def yolo_decode():
    g = torch.Generator().manual_seed(21)
    print("yolov8 decode")
    for (B, nc, H, conf, iou, max_det) in [(2, 3, 64, 0.25, 0.45, 300), (1, 80, 96, 0.6, 0.5, 7),
                                            (2, 1, 32, 0.0, 0.7, 50)]:
        levels = [torch.randn(B, 64 + nc, H // s, H // s, generator=g) * 2 for s in (8, 16, 32)]
        y, dets = yolo_reference(levels, conf, iou, max_det)
        meta = torch.tensor([conf, iou, max_det], dtype=torch.float32)
        got = run_c("yolo_decode", None, {"l0": levels[0], "l1": levels[1], "l2": levels[2], "meta": meta},
                    op=True)
        tag = f"B={B} nc={nc} {H}x{H} conf={conf}"
        compare(f"decoded {tag}", y, got["decoded"], 1e-5)
        counts = [int(got[f"count{i}"][0]) for i in range(B)]
        ref_counts = [d.shape[0] for d in dets]
        if counts != ref_counts:
            print(f"  detections {tag}: counts C-ML {counts} vs ref {ref_counts} FAIL")
            FAILED.append(f"yolo counts {tag}")
            continue
        ref = torch.cat(dets)
        if ref.shape[0]:
            compare(f"det boxes {tag}", ref[:, :4], got["boxes"], 1e-5)
            compare(f"det scores {tag}", ref[:, 4], got["scores"], 1e-5)
            compare(f"det labels {tag}", ref[:, 5], got["labels"], 0)
        print(f"  detections {tag}: {ref_counts}")


class TorchUNet(torch.nn.Module):
    """Reference for src/zoo/unet.c / unet3d.c: double conv+BN+ReLU blocks, 2x maxpool, 2x upsample
    (bilinear 2D / nearest 3D) + skip concat, 1x1 head."""

    def __init__(self, cin, ncls, depth, base, dim):
        super().__init__()
        nn = torch.nn
        conv, bn = (nn.Conv2d, nn.BatchNorm2d) if dim == 2 else (nn.Conv3d, nn.BatchNorm3d)

        def unit(i, o):
            return [conv(i, o, 3, 1, 1, bias=False), bn(o), nn.ReLU()]

        def block(i, o):
            if dim == 2:
                return nn.Sequential(*unit(i, o), *unit(o, o))
            return nn.Sequential(nn.Sequential(*unit(i, o)), nn.Sequential(*unit(o, o)))

        self.dim, self.depth = dim, depth
        self.down = nn.ModuleList()
        f, c = base, cin
        for _ in range(depth):
            self.down.append(block(c, f))
            c, f = f, f * 2
        self.bottleneck = block(c, f)
        ups = {}
        for i in reversed(range(depth)):
            ups[i] = block(f + f // 2, f // 2)
            f //= 2
        self.up_desc = nn.ModuleList([ups[i] for i in reversed(range(depth))])
        self.final = conv(base, ncls, 1)

    def forward(self, x):
        pool = torch.nn.functional.max_pool2d if self.dim == 2 else torch.nn.functional.max_pool3d
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = pool(x, 2)
        x = self.bottleneck(x)
        for j, i in enumerate(reversed(range(self.depth))):
            if self.dim == 2:
                up = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            else:
                up = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
            x = self.up_desc[j](torch.cat([up, skips[i]], 1))
        return self.final(x)


def unet(name, dim, shape, seed):
    torch.manual_seed(seed)
    m = TorchUNet(1, 2, 2, 4 if dim == 2 else 2, dim).eval()
    randomize(m, seed)
    calibrate_bn(m, (2,) + tuple(shape[1:]), seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(shape, generator=g)
    m64 = fp64(m)
    refs = []
    for net, dt in ((m, torch.float32), (m64, torch.float64)):
        xi = x.detach().to(dt).clone().requires_grad_(True)
        y = net(xi)
        gy = torch.linspace(-1, 1, y.numel(), dtype=dt).view(y.shape)
        (y * gy).sum().backward()
        w0 = next(net.parameters())
        refs.append((y.detach(), xi.grad, w0.grad, gy))
    out = run_c(name, export(name, default_tensors(m)), {"x": x, "g": refs[0][3]})
    print(name)
    compare("output", refs[0][0], out["out"], ref64=refs[1][0])
    compare("d loss / d input", refs[0][1], out["grad_x"], ref64=refs[1][1])
    compare("d loss / d first conv weight", refs[0][2], out["grad_w0"], ref64=refs[1][2])


def interpolate():
    """f_interpolate / nn.Upsample forward and input gradient vs torch.nn.functional.interpolate."""
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(31)
    print("interpolate (forward + grad)")
    modes = {"nearest": 0, "bilinear": 1, "bicubic": 2}
    cases = [("nearest", (2, 3, 5, 7), (10, 14), 0, False), ("nearest", (1, 2, 5, 7), (8, 9), 0, False),
             ("nearest", (1, 2, 4, 6), None, 1.5, False), ("bilinear", (2, 3, 5, 7), (10, 14), 0, False),
             ("bilinear", (1, 2, 5, 7), (8, 3), 0, False), ("bilinear", (1, 2, 5, 7), (9, 12), 0, True),
             ("bilinear", (1, 2, 4, 6), None, 2.0, False), ("bilinear", (1, 2, 6, 6), None, 1.7, True),
             ("bicubic", (1, 2, 5, 7), (9, 12), 0, False), ("bicubic", (1, 2, 5, 7), (4, 13), 0, True),
             ("nearest", (2, 2, 3, 4, 5), (6, 8, 10), 0, False), ("nearest", (1, 2, 3, 4, 5), (5, 7, 4), 0, False),
             ("nearest", (1, 2, 3, 4, 5), None, 2.0, False)]
    for mode, shape, size, sf, align in cases:
        x = torch.randn(shape, generator=g, requires_grad=True)
        kw = {} if mode == "nearest" else {"align_corners": align}
        y = F.interpolate(x, size=size, mode=mode, **kw) if sf == 0 else \
            F.interpolate(x, scale_factor=sf, mode=mode, **kw)
        gy = torch.randn(y.shape, generator=g)
        (y * gy).sum().backward()
        osz = list(size) if size else [0] * (len(shape) - 2)
        meta = torch.tensor([modes[mode], float(align), sf] + osz + [0] * (3 - len(osz)), dtype=torch.float32)
        got = run_c("interpolate", None, {"x": x.detach(), "g": gy, "meta": meta}, op=True)
        tag = f"{mode} {tuple(shape[2:])}->{tuple(y.shape[2:])}" + (f" sf={sf}" if sf else "") + \
              (" ac" if align else "")
        compare(f"fwd {tag}", y, got["y"], 1e-6)
        compare(f"grad {tag}", x.grad, got["grad"], 1e-6)


MODELS = {
    "resnet18": lambda: classifier("resnet18", torchvision.models.resnet18(weights=None, num_classes=10),
                                   (2, 3, 64, 64), 1),
    "resnet50": lambda: classifier("resnet50", torchvision.models.resnet50(weights=None, num_classes=10),
                                   (2, 3, 64, 64), 2),
    "vit": lambda: classifier("vit", VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=4,
                                                       hidden_dim=64, mlp_dim=128, num_classes=10),
                              (2, 3, 32, 32), 3, vit_tensors),
    "convnext": lambda: classifier("convnext", ConvNeXt([CNBlockConfig(16, 32, 1), CNBlockConfig(32, 64, 1),
                                                         CNBlockConfig(64, 128, 2), CNBlockConfig(128, None, 1)],
                                                        num_classes=10), (2, 3, 64, 64), 4),
    "effb0": lambda: classifier("effb0", torchvision.models.efficientnet_b0(weights=None, num_classes=10),
                                (2, 3, 64, 64), 8),
    "effb2": lambda: classifier("effb2", torchvision.models.efficientnet_b2(weights=None, num_classes=10),
                                (1, 3, 64, 64), 9),
    "effb5": lambda: classifier("effb5", torchvision.models.efficientnet_b5(weights=None, num_classes=10),
                                (1, 3, 64, 64), 10),
    "inception": lambda: classifier("inception", torchvision.models.inception_v3(
        weights=None, aux_logits=False, init_weights=True, num_classes=10), (1, 3, 79, 79), 12),
    "retinanet": retinanet,
    "maskrcnn": maskrcnn,
    "roi_ops": roi_ops,
    "yolo_decode": yolo_decode,
    "interpolate": interpolate,
    "unet": lambda: unet("unet", 2, (1, 1, 16, 16), 41),
    "unet3d": lambda: unet("unet3d", 3, (1, 1, 8, 8, 8), 42),
}

if __name__ == "__main__":
    torch.set_num_threads(4)
    names = sys.argv[3:] or list(MODELS)
    for n in names:
        MODELS[n]()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL OK")
    sys.exit(1 if FAILED else 0)
