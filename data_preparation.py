import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO


class SimpleSegmentationModel:
    """
    Класс для простой сегментации с использованием предобученной модели YOLOv11
    """
    def __init__(self, model_path='yolov11-seg.pt'):
        self.model = YOLO(model_path)
    
    def segment(self, image_path):
        """Выполняет сегментацию и возвращает маску"""
        results = self.model.predict(image_path, verbose=False)
        if len(results) > 0 and results[0].masks is not None:
            # Получаем первую маску (предполагаем, что на изображении один объект)
            mask = results[0].masks.data[0].cpu().numpy()
            return mask
        return None


class CatDogDataset(Dataset):
    """
    Датасет для классификации кошек и собак с возможностью генерации сегментационных масок
    """
    def __init__(self, root_dir, transform=None, use_segmentation=True, max_samples=1000):
        self.root_dir = root_dir
        self.transform = transform
        self.use_segmentation = use_segmentation
        self.segmenter = SimpleSegmentationModel() if use_segmentation else None
        
        # Собираем пути к изображениям
        self.image_paths = []
        self.labels = []
        
        # Обработка тренировочных данных
        train_dir = os.path.join(root_dir, 'train')
        if os.path.exists(train_dir):
            for filename in os.listdir(train_dir)[:max_samples//2]:  # ограничим для тестирования
                if filename.startswith('cat') and filename.endswith('.jpg'):
                    path = os.path.join(train_dir, filename)
                    self.image_paths.append(path)
                    self.labels.append(0)  # кошка
                elif filename.startswith('dog') and filename.endswith('.jpg'):
                    path = os.path.join(train_dir, filename)
                    self.image_paths.append(path)
                    self.labels.append(1)  # собака
        
        # Обработка тестовых данных (если нужно)
        test_dir = os.path.join(root_dir, 'test')
        if os.path.exists(test_dir):
            for filename in os.listdir(test_dir)[:max_samples//2]:  # ограничим для тестирования
                if filename.endswith('.jpg'):
                    path = os.path.join(test_dir, filename)
                    self.image_paths.append(path)
                    # Для тестовых данных метки неизвестны, используем -1
                    self.labels.append(-1)  # неизвестная метка для теста
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Загружаем изображение
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Если это тестовый файл, присваиваем метку по названию файла
        if label == -1:
            filename = os.path.basename(img_path)
            if 'cat' in filename.lower():
                label = 0
            elif 'dog' in filename.lower():
                label = 1
            else:
                label = 0  # по умолчанию кошка
        
        # Применяем аугментации если заданы
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # По умолчанию просто нормализуем
            image = transforms.ToTensor()(image)
        
        # Генерируем сегментационную маску
        mask = None
        if self.use_segmentation and self.segmenter:
            try:
                mask_np = self.segmenter.segment(img_path)
                if mask_np is not None:
                    # Изменяем размер маски до размера изображения
                    mask_np = cv2.resize(mask_np.astype(np.float32), 
                                        (image.shape[2] if len(image.shape) > 2 else 224, 
                                         image.shape[1] if len(image.shape) > 2 else 224))
                    mask = torch.tensor(mask_np, dtype=torch.float32).unsqueeze(0)
                else:
                    # Если маска не получена, создаем единичную маску (без фильтрации)
                    mask = torch.ones((1, image.shape[1], image.shape[2]), dtype=torch.float32)
            except Exception as e:
                print(f"Error generating mask for {img_path}: {e}")
                mask = torch.ones((1, image.shape[1], image.shape[2]), dtype=torch.float32)
        else:
            # Если сегментация не используется, создаем единичную маску
            if len(image.shape) == 3:
                mask = torch.ones((1, image.shape[1], image.shape[2]), dtype=torch.float32)
            else:
                mask = torch.ones((1, 224, 224), dtype=torch.float32)
        
        return image, mask, label


def get_transforms(is_train=True):
    """
    Возвращает трансформации для данных
    """
    if is_train:
        transform = A.Compose([
            A.Resize(224, 224),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    return transform


def load_data(data_path='data/', batch_size=32, max_samples=1000):
    """
    Загружает данные для обучения, валидации и тестирования
    """
    # Разделяем данные на тренировочную и валидационную выборки
    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)
    
    # Создаем датасеты
    full_dataset = CatDogDataset(data_path, transform=train_transform, max_samples=max_samples)
    
    # Разбиваем на тренировочную и валидационную
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Применяем разные трансформации к тренировочной части
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    
    # Создаем даталоадеры
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Тестовый датасет (без сегментации для ускорения)
    test_dataset = CatDogDataset(data_path, transform=val_transform, 
                                use_segmentation=False, max_samples=max_samples)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Тестирование загрузки данных
    print("Testing data loading...")
    train_loader, val_loader, test_loader = load_data('data/', batch_size=4, max_samples=100)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Проверим первый батч
    for images, masks, labels in train_loader:
        print(f"Image shape: {images.shape}")
        print(f"Mask shape: {masks.shape}")
        print(f"Labels: {labels}")
        break