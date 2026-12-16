import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

def _attention_from_block(module, inputs, output):
    """Reconstruct per-head attention probabilities from timm ViT qkv projection."""
    x = inputs[0]
    batch, tokens, channels = x.shape
    heads = module.num_heads
    head_dim = channels // heads
    qkv = module.qkv(x).reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    q_norm = getattr(module, "q_norm", None)
    k_norm = getattr(module, "k_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)
    scale = getattr(module, "scale", head_dim ** -0.5)
    return ((q * scale) @ k.transpose(-2, -1)).softmax(dim=-1)

def _rollout(model, image, config):
    """Return softmax probabilities and CLS-to-patch attention rollout."""
    attentions, handles, fused_states = [], [], []
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise RuntimeError("Model tidak memiliki model.blocks; backbone bukan timm Vision Transformer yang diharapkan.")

    try:
        for block in blocks:
            attn_module = block.attn
            fused = getattr(attn_module, "fused_attn", None)
            fused_states.append((attn_module, fused))
            if fused is not None:
                attn_module.fused_attn = False

            def hook(module, inputs, output):
                attentions.append(_attention_from_block(module, inputs, output).detach())

            handles.append(attn_module.register_forward_hook(hook))

        from .model_utils import preprocess_image
        x = preprocess_image(image, config)
        with torch.inference_mode():
            logits = model(x)

        if not attentions:
            raise RuntimeError("Tidak ada attention yang tertangkap dari blok ViT.")

        # Keep [batch, tokens, tokens] dimensions throughout rollout.
        batch_size, _, token_count, _ = attentions[0].shape
        identity = torch.eye(token_count, device=attentions[0].device, dtype=attentions[0].dtype)
        identity = identity.unsqueeze(0).expand(batch_size, -1, -1)
        joint = identity.clone()

        for layer_attention in attentions:
            a = layer_attention.mean(dim=1)
            a = a + identity
            a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            joint = torch.bmm(a, joint)

        patch_count = token_count - 1
        grid = int(np.sqrt(patch_count))
        if grid * grid != patch_count:
            raise RuntimeError(f"Jumlah patch ({patch_count}) bukan grid persegi.")
        rollout = joint[0, 0, 1:].reshape(grid, grid).float().cpu().numpy()
        rollout = (rollout - rollout.min()) / (rollout.max() - rollout.min() + 1e-8)
        probs = torch.softmax(logits, dim=1)[0].float().cpu().numpy()
        return probs, rollout
    finally:
        for handle in handles:
            handle.remove()
        for module, fused in fused_states:
            if fused is not None:
                module.fused_attn = fused

def predict_with_rollout(model, image, config):
    """Hook attention dipasang pada model bersama, jadi harus bergantian."""
    from .model_utils import MODEL_LOCK
    with MODEL_LOCK:
        return _rollout(model, image, config)

def make_overlay(image, rollout, config=None, alpha=0.42):
    """Overlay attention on the same resized/center-cropped view used by inference."""
    import matplotlib.cm as cm
    image = ImageOps.exif_transpose(image).convert("RGB")
    if config:
        image_size = int(config.get("image_size", 224))
        display = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ])(image)
    else:
        display = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
        ])(image)
    heat = Image.fromarray(np.uint8(np.clip(rollout, 0, 1) * 255)).resize(
        display.size, Image.Resampling.BICUBIC
    )
    heat_arr = np.asarray(heat).astype(np.float32) / 255.0
    color = (cm.get_cmap("jet")(heat_arr)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(display).astype(np.float32)
    blend = np.clip((1-alpha)*base + alpha*color, 0, 255).astype(np.uint8)
    return display, Image.fromarray(blend)
