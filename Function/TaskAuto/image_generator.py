import torch
from diffusers import StableDiffusionPipeline

_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load_model():
    """Lazy-load the diffusion model (it's large; don't pay the cost at import)."""
    global _model
    if _model is None:
        model_id = "CompVis/stable-diffusion-v1-4"
        dtype = torch.float16 if _device == "cuda" else torch.float32
        variant = "fp16" if _device == "cuda" else None
        kwargs = {"torch_dtype": dtype}
        if variant:
            kwargs["variant"] = variant
        _model = StableDiffusionPipeline.from_pretrained(model_id, **kwargs)
        _model.to(_device)
    return _model


def generate_image(prompt):
    model = _load_model()
    if _device == "cuda":
        with torch.autocast(device_type="cuda"):
            image = model(prompt, guidance_scale=8.5).images[0]
    else:
        image = model(prompt, guidance_scale=8.5).images[0]
    image.save("generated_image.png")
    return image


if __name__ == "__main__":
    while True:
        prompt = input("Enter a prompt (or type 'exit' to quit): ")
        if prompt.lower() == "exit":
            print("Exiting the program.")
            break
        try:
            print(f"Generating image for prompt: {prompt}")
            generate_image(prompt).show()
        except Exception as e:
            print(f"An error occurred: {e}")
