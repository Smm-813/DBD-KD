import os
import tempfile
import torch


def get_model_summary(model):

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def format_size(num_params):
        if num_params >= 1e9:
            return f"{num_params / 1e9:.2f}B"
        elif num_params >= 1e6:
            return f"{num_params / 1e6:.2f}M"
        elif num_params >= 1e3:
            return f"{num_params / 1e3:.2f}K"
        else:
            return f"{num_params}"

    summary_str = (
        f"Parameters: {format_size(total_params)} ({total_params:,})\n"
        f"Parameters: {format_size(trainable_params)} ({trainable_params:,})"
    )

    return summary_str


def atomic_torch_save(obj, path):

    dir_path = os.path.dirname(path)
    os.makedirs(dir_path, exist_ok=True)

    with tempfile.NamedTemporaryFile(delete=False, dir=dir_path, suffix=".tmp") as f:
        tmp_path = f.name

    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"Save failed: {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass
        raise


def print_section(title, length=60, logger=None):

    section_header = "\n" + "=" * length + "\n" + title + "\n" + "=" * length
    print(section_header)
    if logger:
        logger.info(section_header)


def load_teacher_checkpoint(checkpoint_path, teacher_model, device):

    print(f"Loading teacher checkpoint: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = None
    if isinstance(checkpoint, dict):
        key_priority = ["model", "teacher_model", "teacher", "model_state_dict", 
                       "state_dict", "net", "network", "model_weights", "student_model"]
        for key in key_priority:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                if key == "student_model":
                    print(f"⚠️  Warning: loading teacher weights from 'student_model'; please verify this is correct!")
                else:
                    print(f"Using checkpoint key '{key}' ")
                break

        if state_dict is None and all(not k.startswith(('optim', 'scheduler', 'amp')) 
                                     for k in checkpoint.keys()):
            if any(k.startswith(('conv', 'layer', 'blocks', 'fc', 'features', 'classifier')) 
                   for k in checkpoint.keys()):
                state_dict = checkpoint
                print("Loading the entire checkpoint as model weights")
    else:
        state_dict = checkpoint

    if state_dict is None:
        available_keys = list(checkpoint.keys()) if isinstance(checkpoint, dict) else []
        raise ValueError(f"Could not find model weights in checkpoint. Available keys: {available_keys}")

    incompatible = teacher_model.load_state_dict(state_dict, strict=False)

    if hasattr(incompatible, "missing_keys") and incompatible.missing_keys:
        print(f"Missing keys: {incompatible.missing_keys}")
    if hasattr(incompatible, "unexpected_keys") and incompatible.unexpected_keys:
        print(f"Unexpected keys: {incompatible.unexpected_keys}")

    return teacher_model


def get_num_classes_from_checkpoint(checkpoint_path):

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if isinstance(checkpoint, dict):
        if 'class_to_idx' in checkpoint:
            return len(checkpoint['class_to_idx'])

        if 'args' in checkpoint:
            if isinstance(checkpoint['args'], dict) and 'num_classes' in checkpoint['args']:
                return checkpoint['args']['num_classes']
            elif hasattr(checkpoint['args'], 'num_classes'):
                return checkpoint['args'].num_classes

        state_dict = None
        key_priority = ["model", "teacher_model", "teacher", "model_state_dict", 
                       "state_dict", "net", "network", "model_weights", "student_model"]
        for key in key_priority:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break

        if state_dict is None:
            state_dict = checkpoint

        for key in state_dict.keys():
            if key.endswith('.weight') and ('fc' in key or 'classifier' in key):
                weight_shape = state_dict[key].shape
                if len(weight_shape) == 2:
                    return weight_shape[0]

    return None


def get_default_output_dir(net_name):

    return f"outputs/{net_name}"


def get_gpu_memory_info():

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        cached = torch.cuda.memory_reserved() / 1024**3      # GB
        return f"GPU memory: {allocated:.1f}GBused / {cached:.1f}GBcached"
    return ""
