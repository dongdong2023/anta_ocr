import numpy as np


def warmup(model_class, model_path, *args):
    model = model_class(model_path, *args)
    if getattr(model, "warmup_complete", False):
        return model

    if hasattr(model, "session"):
        input_shape = model.session.get_inputs()[0].shape
        dummy = np.random.randn(*[d if isinstance(d, int) else 1 for d in input_shape]).astype(np.float32)
        _ = model.session.run(None, {model.input_name: dummy})
        model.warmup_complete = True

    return model
