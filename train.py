import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def train_model(model, train_loader, val_loader, num_epochs=10, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Обучает модель с использованием тренировочных и валидационных данных
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # Перемещаем модель на устройство
    model.to(device)
    
    # Логи для отслеживания прогресса
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        # Тренировка
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        
        for images, masks, labels in train_bar:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, masks)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            train_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        # Валидация
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_bar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
        
        with torch.no_grad():
            for images, masks, labels in val_bar:
                images, masks, labels = images.to(device), masks.to(device), labels.to(device)
                
                outputs = model(images, masks)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                val_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*val_correct/val_total:.2f}%'
                })
        
        # Обновляем learning rate
        scheduler.step()
        
        # Вычисляем средние значения
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total
        
        # Сохраняем логи
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}: '
              f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
              f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
    
    return train_losses, train_accuracies, val_losses, val_accuracies


def evaluate_model(model, test_loader, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Оценивает модель на тестовых данных
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, masks, labels in tqdm(test_loader, desc="Evaluating"):
            images, masks = images.to(device), masks.to(device)
            
            outputs = model(images, masks)
            _, predictions = outputs.max(1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Вычисляем метрики
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')
    
    print(f"Test Results - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, "
          f"Recall: {recall:.4f}, F1-score: {f1:.4f}")
    
    return accuracy, precision, recall, f1, all_predictions, all_labels


def plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies):
    """
    Визуализирует историю обучения
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Потери
    axes[0].plot(train_losses, label='Training Loss', marker='o')
    axes[0].plot(val_losses, label='Validation Loss', marker='s')
    axes[0].set_title('Training and Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Точность
    axes[1].plot(train_accuracies, label='Training Accuracy', marker='o')
    axes[1].plot(val_accuracies, label='Validation Accuracy', marker='s')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()


def compare_models(model_with_segmentation, baseline_model, test_loader, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Сравнивает две модели на тестовых данных
    """
    print("\n" + "="*50)
    print("COMPARISON OF MODELS")
    print("="*50)
    
    print("\nEvaluating model WITH segmentation:")
    acc1, prec1, rec1, f11, preds1, labels1 = evaluate_model(model_with_segmentation, test_loader, device)
    
    print("\nEvaluating BASELINE model (without segmentation):")
    acc2, prec2, rec2, f12, preds2, labels2 = evaluate_model(baseline_model, test_loader, device)
    
    print("\nComparison Results:")
    print(f"{'Metric':<15} {'With Segmentation':<20} {'Baseline Model':<20} {'Improvement':<15}")
    print("-"*70)
    print(f"{'Accuracy':<15} {acc1:<20.4f} {acc2:<20.4f} {(acc1-acc2):<15.4f}")
    print(f"{'Precision':<15} {prec1:<20.4f} {prec2:<20.4f} {(prec1-prec2):<15.4f}")
    print(f"{'Recall':<15} {rec1:<20.4f} {rec2:<20.4f} {(rec1-rec2):<15.4f}")
    print(f"{'F1-Score':<15} {f11:<20.4f} {f12:<20.4f} {(f11-f12):<15.4f}")
    
    improvement = ((acc1 - acc2) / acc2) * 100 if acc2 != 0 else 0
    print(f"\nAccuracy improvement with segmentation: {improvement:.2f}%")
    
    return {
        'with_segmentation': {'accuracy': acc1, 'precision': prec1, 'recall': rec1, 'f1': f11},
        'baseline': {'accuracy': acc2, 'precision': prec2, 'recall': rec2, 'f1': f12}
    }


def save_model(model, path):
    """
    Сохраняет модель
    """
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model, path):
    """
    Загружает модель
    """
    model.load_state_dict(torch.load(path, map_location='cpu'))
    print(f"Model loaded from {path}")
    return model