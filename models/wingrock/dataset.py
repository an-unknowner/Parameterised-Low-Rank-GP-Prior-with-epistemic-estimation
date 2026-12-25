from importlib import import_module


def generate(cfg, method):
    method = method if method in ("separated", "full_bayesian") else "separated"
    generator = import_module(f"methods.{method}.data").Data_Gen(cfg)
    generator.run()
    return generator
