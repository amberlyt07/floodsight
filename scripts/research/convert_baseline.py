"""Convert the inspected published model to a weights-only checkpoint.

Uses torch's restricted weights-only loader with a finite layer whitelist;
does not run downloaded repository code or train/change any tensors.
"""
import argparse
import hashlib
import importlib
import json
import pickletools
import zipfile
from pathlib import Path

import torch
import segmentation_models_pytorch as smp

EXPECTED_SHA256 = "ab073b386a30375e0947246dbfcbab5b23197056d8918841f6b7e2764add7440"
MODULE_NAMES = {
    "efficientnet_pytorch.model": {"MBConvBlock"},
    "efficientnet_pytorch.utils": {"BlockArgs", "Conv2dStaticSamePadding", "GlobalParams", "Identity", "MemoryEfficientSwish"},
    "segmentation_models_pytorch.base.heads": {"SegmentationHead"},
    "segmentation_models_pytorch.base.modules": {"Activation", "Conv2dReLU"},
    "segmentation_models_pytorch.encoders.efficientnet": {"EfficientNetEncoder"},
    "segmentation_models_pytorch.linknet.decoder": {"DecoderBlock", "LinknetDecoder", "TransposeX2"},
    "segmentation_models_pytorch.linknet.model": {"Linknet"},
    "torch.nn.modules.activation": {"ReLU", "Sigmoid"},
    "torch.nn.modules.batchnorm": {"BatchNorm2d"},
    "torch.nn.modules.container": {"ModuleList", "Sequential"},
    "torch.nn.modules.conv": {"Conv2d", "ConvTranspose2d"},
    "torch.nn.modules.dropout": {"Dropout"},
    "torch.nn.modules.linear": {"Identity"},
    "torch.nn.modules.padding": {"ZeroPad2d"},
    "torch.nn.modules.pooling": {"AdaptiveAvgPool2d"},
}
BUILTIN_GLOBALS = {"collections OrderedDict", "torch FloatStorage", "torch LongStorage",
                   "torch._utils _rebuild_parameter", "torch._utils _rebuild_tensor_v2"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    original = directory / "link_efficientb4_model.original.pth"
    if hashlib.sha256(original.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Unknown original checkpoint")
    if smp.__version__ != "0.2.1":
        raise ValueError("Use segmentation-models-pytorch==0.2.1")
    with zipfile.ZipFile(original) as archive:
        blob = archive.read(next(n for n in archive.namelist() if n.endswith("data.pkl")))
    globals_found = {arg for op, arg, _ in pickletools.genops(blob) if op.name == "GLOBAL"}
    allowed = []
    for spec in sorted(globals_found):
        if spec in BUILTIN_GLOBALS:
            continue
        if spec == "__builtin__ set":
            allowed.append(set)
            continue
        module, name = spec.split(" ")
        if name not in MODULE_NAMES.get(module, set()):
            raise ValueError(f"Unapproved checkpoint class/function: {spec}")
        allowed.append(getattr(importlib.import_module(module), name))
    torch.set_num_threads(2)
    with torch.serialization.safe_globals(allowed):
        model = torch.load(original, map_location="cpu", weights_only=True).eval()
    fresh = smp.Linknet(encoder_name="efficientnet-b4", encoder_depth=5, encoder_weights=None,
                        in_channels=3, classes=1, activation="sigmoid").eval()
    fresh.load_state_dict(model.state_dict(), strict=True)
    tests = []
    for input_ in (torch.zeros(1, 3, 416, 416), torch.linspace(-2, 2, 3 * 416 * 416).reshape(1, 3, 416, 416)):
        with torch.inference_mode():
            left, right = model(input_), fresh(input_)
        maximum = float((left - right).abs().max())
        if not torch.equal(left, right):
            raise ValueError("Converted model predictions changed")
        tests.append({"maximum_absolute_output_difference": maximum, "bit_identical": True})
    converted = directory / "link_efficientb4_state_dict.pt"
    if converted.exists():
        existing = torch.load(converted, map_location="cpu", weights_only=True)["state_dict"]
        if set(existing) != set(model.state_dict()) or any(not torch.equal(existing[k], v) for k, v in model.state_dict().items()):
            raise ValueError("Existing state-dict differs from original tensors")
    else:
        torch.save({"state_dict": model.state_dict(), "architecture": "Linknet",
                    "encoder_name": "efficientnet-b4", "input_size": 416,
                    "activation": "sigmoid", "smp_version": "0.2.1"}, converted)
    manifest_path = directory / "download-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(state_dict_sha256=hashlib.sha256(converted.read_bytes()).hexdigest(),
                    conversion="Restricted weights-only load; copied original state tensors; no training",
                    conversion_checks=tests,
                    dependencies={"segmentation-models-pytorch": "0.2.1", "efficientnet-pytorch": "0.6.3",
                                  "timm": "0.4.12", "pretrainedmodels": "0.7.4", "munch": "4.0.0"})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"state_dict_sha256": manifest["state_dict_sha256"], "conversion_checks": tests}, indent=2))


if __name__ == "__main__":
    main()
