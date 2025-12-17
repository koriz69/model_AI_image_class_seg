import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms


def visualize_results(image, mask, prediction, true_label=None, class_names=['Cat', 'Dog']):
    """
    Визуализирует результаты сегментации и классификации
    """
    plt.figure(figsize=(15, 5))
    
    # Преобразуем тензор изображения к формату для отображения
    if isinstance(image, torch.Tensor):
        # Если изображение нормализовано, денормализуем его
        if image.min() < 0 or image.max() > 1:
            # Предполагаем стандартную нормализацию ImageNet
            inv_normalize = transforms.Normalize(
                mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                std=[1/0.229, 1/0.224, 1/0.225]
            )
            image = inv_normalize(image)
        image = image.clamp(0, 1)
        image = image.cpu().permute(1, 2, 0).numpy()
    
    # Исходное изображение
    plt.subplot(1, 4, 1)
    plt.imshow(image)
    plt.title('Original Image')
    plt.axis('off')
    
    # Сегментационная маска
    plt.subplot(1, 4, 2)
    if mask is not None:
        if isinstance(mask, torch.Tensor):
            mask_display = mask[0].cpu().numpy()
        else:
            mask_display = mask
        plt.imshow(mask_display, cmap='jet', alpha=0.7)
        plt.title('Segmentation Mask')
    else:
        plt.text(0.5, 0.5, 'No mask', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('No Segmentation')
    plt.axis('off')
    
    # Изображение с примененной маской
    plt.subplot(1, 4, 3)
    if mask is not None:
        if isinstance(mask, torch.Tensor):
            mask_np = mask[0].cpu().numpy()
        else:
            mask_np = mask
        # Применяем маску к изображению
        masked_image = image.copy()
        if len(masked_image.shape) == 3:
            # Для цветного изображения
            for c in range(3):
                masked_image[:, :, c] *= mask_np
        else:
            # Для черно-белого изображения
            masked_image *= mask_np
        plt.imshow(masked_image)
    else:
        plt.imshow(image)
    plt.title('Masked Image')
    plt.axis('off')
    
    # Результат классификации
    plt.subplot(1, 4, 4)
    plt.imshow(image)
    pred_label = class_names[prediction]
    
    if true_label is not None:
        true_label_name = class_names[true_label]
        plt.title(f'Prediction: {pred_label}\nTrue: {true_label_name}\n{"✓" if prediction == true_label else "✗"}', 
                 color='green' if prediction == true_label else 'red')
    else:
        plt.title(f'Prediction: {pred_label}')
    
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('classification_results.png', dpi=150, bbox_inches='tight')
    plt.close()


def visualize_batch_predictions(model, dataloader, num_samples=4, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Визуализирует предсказания модели на нескольких образцах из даталоадера
    """
    model.eval()
    samples_shown = 0
    
    with torch.no_grad():
        for images, masks, labels in dataloader:
            if samples_shown >= num_samples:
                break
                
            # Берем первые несколько образцов из батча
            batch_size = min(num_samples - samples_shown, len(images))
            
            for i in range(batch_size):
                if samples_shown >= num_samples:
                    break
                    
                img = images[i:i+1].to(device)
                mask = masks[i:i+1].to(device)
                
                # Получаем предсказание
                output = model(img, mask)
                _, predicted = output.max(1)
                
                # Визуализируем результат
                visualize_results(
                    images[i], 
                    masks[i], 
                    predicted.item(), 
                    labels[i].item() if labels[i].item() != -1 else None
                )
                
                print(f"Sample {samples_shown + 1}: Predicted={predicted.item()}, True={labels[i].item()}")
                samples_shown += 1


def plot_comparison_results(results_with_seg, results_baseline):
    """
    Визуализирует сравнение результатов двух моделей
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values_with_seg = [
        results_with_seg['accuracy'], 
        results_with_seg['precision'], 
        results_with_seg['recall'], 
        results_with_seg['f1']
    ]
    values_baseline = [
        results_baseline['accuracy'], 
        results_baseline['precision'], 
        results_baseline['recall'], 
        results_baseline['f1']
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, values_with_seg, width, label='With Segmentation', alpha=0.8)
    bars2 = ax.bar(x + width/2, values_baseline, width, label='Baseline Model', alpha=0.8)
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison: With Segmentation vs Baseline')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Добавляем значения над столбцами
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom')
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_attention_maps(model, image, mask, layer_idx=-2):
    """
    Визуализирует attention maps (упрощенная реализация)
    """
    # Это упрощенная реализация - в реальном сценарии можно было бы 
    # получить feature maps из определенного слоя
    model.eval()
    
    with torch.no_grad():
        # Пропускаем изображение через модель до определенного слоя
        x = image.unsqueeze(0)
        if mask is not None:
            m = mask.unsqueeze(0)
            # Адаптируем маску к размеру изображения
            m = torch.nn.functional.interpolate(
                m, size=(x.shape[2], x.shape[3]), mode='bilinear'
            )
            
            # Применяем адаптер к маске
            mask_features = model.segmentation_adapter(m)
            
            # Умножаем изображение на маску
            x = x * mask_features
        
        # Пропускаем через backbone
        features = model.backbone.features(x)
        
        # Усредняем по каналам, чтобы получить карту внимания
        attention_map = torch.mean(features, dim=1).squeeze().cpu().numpy()
        
        # Нормализуем для визуализации
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
        
        # Визуализируем
        plt.figure(figsize=(12, 4))
        
        # Исходное изображение
        plt.subplot(1, 3, 1)
        if isinstance(image, torch.Tensor):
            img_display = image.cpu().permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)
        else:
            img_display = image
        plt.imshow(img_display)
        plt.title('Original Image')
        plt.axis('off')
        
        # Карта внимания
        plt.subplot(1, 3, 2)
        plt.imshow(attention_map, cmap='hot', alpha=0.7)
        plt.title('Attention Map')
        plt.axis('off')
        
        # Наложение
        plt.subplot(1, 3, 3)
        plt.imshow(img_display)
        plt.imshow(attention_map, cmap='hot', alpha=0.5)
        plt.title('Image with Attention Overlay')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('attention_map.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        return attention_map