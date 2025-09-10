# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torchvision import models


# ==== 학습 때와 동일한 모델 정의 ====
NUM_CLASSES = 8

class MobileNetInsectClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=False):
        super().__init__()
        # pretrained=False: 변환 시 굳이 Imagenet 가중치 필요 없음
        try:
            self.mobilenet = models.mobilenet_v2(weights=None)
        except AttributeError:
            self.mobilenet = models.mobilenet_v2(pretrained=False)

        in_features = self.mobilenet.classifier[1].in_features
        self.mobilenet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.mobilenet(x)

def load_best_model_from_checkpoint(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)  # dict( model_state_dict=..., ...)
    model = MobileNetInsectClassifier(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model

if __name__ == "__main__":
    # 경로를 상황에 맞게 바꾸세요.
    ckpt_path = r"C:\Users\smhrd1\Desktop\final_project\ml\best_mobilenet_insect.pt"
    onnx_path = r"C:\Users\smhrd1\Desktop\final_project\ml\mobilenet_insect.onnx"

    device = "cpu"
    model = load_best_model_from_checkpoint(ckpt_path, device=device)

    # 학습과 동일한 입력 크기 (NCHW = 1x3x224x224)
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    torch.onnx.export(
        model, dummy_input, onnx_path,
        export_params=True,
        opset_version=12,           # 11~13 권장 (라즈베리파이/onnxruntime-ARM 호환 양호)
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        use_onnxscript=False
    )
    print(f"✅ ONNX 저장 완료: {onnx_path}")
