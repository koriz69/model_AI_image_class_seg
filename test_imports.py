"""
Тестирование импортов для проверки корректности структуры проекта
"""
def test_imports():
    try:
        import torch
        import torch.nn as nn
        import torchvision
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import cv2
        import albumentations as A
        from ultralytics import YOLO
        print("✓ Основные библиотеки импортированы успешно")
    except ImportError as e:
        print(f"✗ Ошибка импорта библиотеки: {e}")
        return False

    try:
        from data_preparation import load_data, SimpleSegmentationModel, CatDogDataset
        print("✓ Модуль data_preparation импортирован успешно")
    except ImportError as e:
        print(f"✗ Ошибка импорта data_preparation: {e}")
        return False

    try:
        from models import ClassificationWithSegmentation, BaselineClassificationModel
        print("✓ Модуль models импортирован успешно")
    except ImportError as e:
        print(f"✗ Ошибка импорта models: {e}")
        return False

    try:
        from train import train_model, evaluate_model, compare_models
        print("✓ Модуль train импортирован успешно")
    except ImportError as e:
        print(f"✗ Ошибка импорта train: {e}")
        return False

    try:
        from visualization import visualize_results, plot_comparison_results
        print("✓ Модуль visualization импортирован успешно")
    except ImportError as e:
        print(f"✗ Ошибка импорта visualization: {e}")
        return False

    # Проверка создания экземпляров моделей
    try:
        model_with_seg = ClassificationWithSegmentation(num_classes=2)
        baseline_model = BaselineClassificationModel(num_classes=2)
        print("✓ Создание экземпляров моделей прошло успешно")
    except Exception as e:
        print(f"✗ Ошибка при создании моделей: {e}")
        return False

    # Проверка создания тестовых данных
    try:
        dummy_image = torch.randn(1, 3, 224, 224)
        dummy_mask = torch.randn(1, 1, 224, 224)
        dummy_label = torch.tensor([0])
        
        # Тестирование прямого прохода
        output1 = model_with_seg(dummy_image, dummy_mask)
        output2 = baseline_model(dummy_image, dummy_mask)
        
        print(f"✓ Прямой проход модели работает. Выходы: {output1.shape}, {output2.shape}")
    except Exception as e:
        print(f"✗ Ошибка при прямом проходе модели: {e}")
        return False

    print("\n✓ Все тесты пройдены успешно!")
    print("Проект структурирован корректно и готов к использованию.")
    return True

if __name__ == "__main__":
    test_imports()