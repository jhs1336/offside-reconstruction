"""Whether what was installed works on this computer, in a process of its own:

    python check.py KIND

It loads the packages whose files Windows could refuse or miss, and has the
graphics card work something out: a card can be there and still be too old for
PyTorch, or its driver can. What it finds is the last line, as JSON.
"""

from __future__ import annotations

import importlib
import json
import sys

#: The app's own needs, and what they are in words.
PACKAGES = {"numpy": "numbers", "cv2": "pictures", "av": "videos", "scipy.optimize": "numbers",
            "onnxruntime": "the pose model", "torch": "the models", "torchvision": "the models", "transformers": "the models",
            "rfdetr": "the models", "fastapi": "the app's pages"}
#: Windows without its media parts (the "N" editions) lacks what OpenCV needs.
WITHOUT_MEDIA = ("This Windows comes without its media parts. Add \"Media Feature Pack\" in the Windows settings, under "
                 "Optional features, and restart the computer.")


def card_works(kind: str) -> tuple[bool, str]:
    """Whether PyTorch can use the card, and its name or why not."""
    import torch

    device = {"cu128": "cuda", "xpu": "xpu"}[kind]
    backend = getattr(torch, device)
    if not backend.is_available():
        return False, "PyTorch does not find it."
    try:
        a = torch.ones(64, 64, device=device)
        convolved = torch.nn.functional.conv2d(torch.ones(1, 1, 16, 16, device=device), torch.ones(1, 1, 3, 3, device=device))
        if (a @ a).sum().item() != 64**3 or convolved.mean().item() != 9:
            return False, "It gives wrong results."
        return True, backend.get_device_name(0)
    except RuntimeError as exc:
        return False, str(exc).splitlines()[0]


def main(kind: str) -> dict:
    for name, what in PACKAGES.items():
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - whatever it is, it is what has to be told
            why = f"{name}, for {what}, could not be loaded: {exc}"
            return {"works": False, "why": WITHOUT_MEDIA if name == "cv2" else why, "detail": why}
    if kind == "cpu":
        return {"works": True, "card": None}
    works, said = card_works(kind)
    return {"works": True, "card": said if works else None, "why": None if works else said}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1])))
