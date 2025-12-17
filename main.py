"""
Разработка модели ИИ: "Улучшение точности классификации изображений за счет использования сегментации как вспомогательной задачи"

Этот скрипт реализует:
1. Загрузку данных с учетом структуры (train/cat.X.jpg, train/dog.X.jpg, test/X.jpg)
2. Создание модели классификации с использованием сегментации
3. Создание базовой модели классификации без сегментации
4. Обучение и сравнение обеих моделей
5. Визуализацию результатов
"""

import os
import torch
import numpy as np
from data_preparation import load_data
from models import ClassificationWithSegmentation, BaselineClassificationModel
from train import train_model, compare_models, plot_training_history
from visualization import visualize_batch_predictions, plot_comparison_results


def set_seed(seed=42):
    """Устанавливает фиксированный seed для воспроизводимости"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    print("="*60)
    print("РАЗРАБОТКА МОДЕЛИ ИИ: УЛУЧШЕНИЕ ТОЧНОСТИ КЛАССИФИКАЦИИ")
    print("ЗА СЧЕТ ИСПОЛЬЗОВАНИЯ СЕГМЕНТАЦИИ КАК ВСПОМОГАТЕЛЬНОЙ ЗАДАЧИ")
    print("="*60)
    
    # Устанавливаем seed для воспроизводимости
    set_seed(42)
    
    # Определяем устройство для вычислений
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используемое устройство: {device}")
    
    # Загружаем данные
    print("\n1. Загрузка данных...")
    train_loader, val_loader, test_loader = load_data(
        data_path='data/', 
        batch_size=16,  # Уменьшаем batch_size для ограниченных ресурсов
        max_samples=500  # Используем подмножество данных для быстрого обучения
    )
    
    print(f"Размер тренировочной выборки: {len(train_loader.dataset)}")
    print(f"Размер валидационной выборки: {len(val_loader.dataset)}")
    print(f"Размер тестовой выборки: {len(test_loader.dataset)}")
    
    # Создаем модель с сегментацией
    print("\n2. Создание модели с использованием сегментации...")
    model_with_segmentation = ClassificationWithSegmentation(num_classes=2)
    print(f"Параметров в модели с сегментацией: {sum(p.numel() for p in model_with_segmentation.parameters()):,}")
    
    # Создаем базовую модель без сегментации
    print("\n3. Создание базовой модели без сегментации...")
    baseline_model = BaselineClassificationModel(num_classes=2)
    print(f"Параметров в базовой модели: {sum(p.numel() for p in baseline_model.parameters()):,}")
    
    # Обучаем модель с сегментацией
    print("\n4. Обучение модели с сегментацией...")
    seg_train_losses, seg_train_accs, seg_val_losses, seg_val_accs = train_model(
        model_with_segmentation, 
        train_loader, 
        val_loader, 
        num_epochs=5,  # Уменьшаем количество эпох для демонстрации
        device=device
    )
    
    # Обучаем базовую модель
    print("\n5. Обучение базовой модели...")
    base_train_losses, base_train_accs, base_val_losses, base_val_accs = train_model(
        baseline_model, 
        train_loader, 
        val_loader, 
        num_epochs=5,  # Уменьшаем количество эпох для демонстрации
        device=device
    )
    
    # Визуализируем историю обучения
    print("\n6. Визуализация истории обучения...")
    plot_training_history(seg_train_losses, seg_train_accs, seg_val_losses, seg_val_accs)
    os.rename('training_history.png', 'training_history_with_segmentation.png')
    
    plot_training_history(base_train_losses, base_train_accs, base_val_losses, base_val_accs)
    os.rename('training_history.png', 'training_history_baseline.png')
    
    # Сравниваем модели на тестовом наборе
    print("\n7. Сравнение моделей на тестовом наборе...")
    comparison_results = compare_models(
        model_with_segmentation, 
        baseline_model, 
        test_loader, 
        device=device
    )
    
    # Визуализируем результаты сравнения
    print("\n8. Визуализация результатов сравнения...")
    plot_comparison_results(
        comparison_results['with_segmentation'], 
        comparison_results['baseline']
    )
    
    # Визуализируем предсказания для нескольких примеров
    print("\n9. Визуализация предсказаний на примерах...")
    print("Визуализация для модели с сегментацией:")
    visualize_batch_predictions(model_with_segmentation, test_loader, num_samples=2, device=device)
    
    # Сохраняем лучшие модели
    print("\n10. Сохранение моделей...")
    torch.save(model_with_segmentation.state_dict(), 'model_with_segmentation.pth')
    torch.save(baseline_model.state_dict(), 'baseline_model.pth')
    print("Модели сохранены!")
    
    # Выводим краткое резюме
    print("\n" + "="*60)
    print("РЕЗЮМЕ ЭКСПЕРИМЕНТА")
    print("="*60)
    print(f"Точность модели с сегментацией: {comparison_results['with_segmentation']['accuracy']:.4f}")
    print(f"Точность базовой модели: {comparison_results['baseline']['accuracy']:.4f}")
    
    accuracy_improvement = comparison_results['with_segmentation']['accuracy'] - comparison_results['baseline']['accuracy']
    print(f"Улучшение точности за счет сегментации: {accuracy_improvement:.4f}")
    
    if accuracy_improvement > 0:
        print("✓ Гипотеза подтверждена: использование сегментации улучшает точность классификации")
    else:
        print("✗ Гипотеза не подтверждена: сегментация не улучшила точность (возможно, из-за малого объема данных)")
    
    print("\nСозданные файлы:")
    print("- model_with_segmentation.pth: модель с сегментацией")
    print("- baseline_model.pth: базовая модель")
    print("- training_history_with_segmentation.png: история обучения модели с сегментацией")
    print("- training_history_baseline.png: история обучения базовой модели")
    print("- model_comparison.png: сравнение моделей")
    print("- classification_results.png: примеры предсказаний")
    
    print("\nЭксперимент завершен!")


if __name__ == "__main__":
    main()