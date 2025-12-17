import torch
import torch.nn as nn
from torchvision import models


class ClassificationWithSegmentation(nn.Module):
    """
    Модель классификации с использованием сегментации как вспомогательной задачи
    Основная идея: сегментационные маски применяются как маскирование для улучшения классификации
    """
    def __init__(self, num_classes=2):
        super().__init__()
        # Базовая модель (MobileNetV3)
        self.backbone = models.mobilenet_v3_small(pretrained=True)
        
        # Заменяем последний слой для 2 классов (кошки и собаки)
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)
        
        # Слой для обработки сегментационных масок
        self.segmentation_adapter = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU()
        )
        
    def forward(self, x, segmentation_mask=None):
        """Forward pass с использованием сегментационной маски"""
        if segmentation_mask is not None:
            # Адаптируем маску к размеру изображения
            mask = torch.nn.functional.interpolate(
                segmentation_mask, size=(x.shape[2], x.shape[3]), mode='bilinear'
            )
            
            # Применяем адаптер к маске
            mask_features = self.segmentation_adapter(mask)
            
            # Умножаем изображение на маску (это выделяет только сегментированную область)
            x = x * mask_features
        
        # Пропускаем через базовую модель
        return self.backbone(x)


class BaselineClassificationModel(nn.Module):
    """
    Базовая модель классификации без использования сегментации
    Используется для сравнения с моделью, использующей сегментацию
    """
    def __init__(self, num_classes=2):
        super().__init__()
        # Та же архитектура, но без использования сегментации
        self.backbone = models.mobilenet_v3_small(pretrained=True)
        
        # Заменяем последний слой для 2 классов (кошки и собаки)
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)
        
    def forward(self, x, segmentation_mask=None):
        """Forward pass без использования сегментационной маски"""
        # segmentation_mask игнорируется в этой модели
        return self.backbone(x)


def count_parameters(model):
    """Возвращает количество обучаемых параметров модели"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Тестирование моделей
    print("Testing models...")
    
    # Создаем тестовые входные данные
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224)
    masks = torch.randn(batch_size, 1, 224, 224)
    
    # Тестируем модель с сегментацией
    model_with_seg = ClassificationWithSegmentation(num_classes=2)
    output_with_seg = model_with_seg(images, masks)
    print(f"Model with segmentation - Input: {images.shape}, Output: {output_with_seg.shape}")
    print(f"Parameters in model with segmentation: {count_parameters(model_with_seg)}")
    
    # Тестируем базовую модель
    baseline_model = BaselineClassificationModel(num_classes=2)
    output_baseline = baseline_model(images, masks)  # маска будет проигнорирована
    print(f"Baseline model - Input: {images.shape}, Output: {output_baseline.shape}")
    print(f"Parameters in baseline model: {count_parameters(baseline_model)}")