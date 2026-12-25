from importlib import import_module

MODELS = {"wingrock": "models.wingrock.dataset", "cubic": "models.cubic.dataset"}


def get_model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown dynamics model {name!r}; register in models/registry.py")
    return import_module(MODELS[name])
