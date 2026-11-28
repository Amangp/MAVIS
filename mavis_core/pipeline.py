from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import T5ForConditionalGeneration, T5Tokenizer

from .modeling_ofa import OFAModel
from .tokenization_ofa import OFATokenizer


CAPTION_CHECKPOINT = "tifa-benchmark/promptcap-coco-vqa"
ANSWER_CHECKPOINT = "allenai/unifiedqa-t5-base"


class MavisPipeline(nn.Module):
    def __init__(self, caption_checkpoint=CAPTION_CHECKPOINT, answer_checkpoint=ANSWER_CHECKPOINT):
        super().__init__()
        self.caption_tokenizer = OFATokenizer.from_pretrained(caption_checkpoint)
        self.caption_model = OFAModel.from_pretrained(caption_checkpoint, use_cache=True)
        self.answer_tokenizer = T5Tokenizer.from_pretrained(
            answer_checkpoint,
            legacy=True
        )
        self.answer_model = T5ForConditionalGeneration.from_pretrained(answer_checkpoint)
        self.preprocess = transforms.Compose([
            transforms.Resize((480, 480), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.device_name = "cpu"

    def set_device(self, device):
        self.to(device)
        self.device_name = torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "CPU"
        return self

    @torch.inference_mode()
    def generate(self, image_path, question, num_beams=5, max_caption_tokens=100, max_answer_tokens=50):
        image_path = Path(image_path)
        question = (question or "").strip()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not question:
            raise ValueError("Enter a question about the image.")

        with Image.open(image_path) as source:
            image = self.preprocess(source.convert("RGB")).unsqueeze(0).to(self.caption_model.device)

        prompt = f"please describe this image according to the given question: {question}"
        prompt_ids = self.caption_tokenizer(prompt, return_tensors="pt").input_ids.to(self.caption_model.device)
        caption_ids = self.caption_model.generate(
            prompt_ids,
            patch_images=image,
            num_beams=int(num_beams),
            no_repeat_ngram_size=3,
            max_new_tokens=int(max_caption_tokens),
        )
        caption = self.caption_tokenizer.batch_decode(caption_ids, skip_special_tokens=True)[0].strip()

        answer_text = f"{question}\n{caption}"
        answer_inputs = self.answer_tokenizer(answer_text, return_tensors="pt", truncation=True, max_length=512)
        answer_inputs = {key: value.to(self.answer_model.device) for key, value in answer_inputs.items()}
        answer_ids = self.answer_model.generate(**answer_inputs, max_new_tokens=int(max_answer_tokens))
        answer = self.answer_tokenizer.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()
        return {"caption": caption, "answer": answer}

    def model_statistics(self):
        caption_params = sum(parameter.numel() for parameter in self.caption_model.parameters())
        answer_params = sum(parameter.numel() for parameter in self.answer_model.parameters())
        caption_bytes = sum(parameter.numel() * parameter.element_size() for parameter in self.caption_model.parameters())
        answer_bytes = sum(parameter.numel() * parameter.element_size() for parameter in self.answer_model.parameters())
        return {
            "caption_parameters": caption_params,
            "answer_parameters": answer_params,
            "total_parameters": caption_params + answer_params,
            "caption_parameter_storage_bytes": caption_bytes,
            "answer_parameter_storage_bytes": answer_bytes,
            "total_parameter_storage_bytes": caption_bytes + answer_bytes,
            "caption_trainable_parameters": sum(p.numel() for p in self.caption_model.parameters() if p.requires_grad),
            "answer_trainable_parameters": sum(p.numel() for p in self.answer_model.parameters() if p.requires_grad),
        }
