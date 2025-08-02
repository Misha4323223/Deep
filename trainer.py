import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import random
from enhanced_dataset import get_enhanced_russian_dataset

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=50):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Предварительно кодируем все тексты
        self.encoded_texts = []
        for text in texts:
            encoded = tokenizer.encode(text)
            if len(encoded) > 2:  # Больше чем просто START и END токены
                self.encoded_texts.append(encoded)
    
    def __len__(self):
        return len(self.encoded_texts)
    
    def __getitem__(self, idx):
        encoded = self.encoded_texts[idx]
        
        # Обрезаем или дополняем до нужной длины
        if len(encoded) > self.max_length:
            encoded = encoded[:self.max_length]
        
        # Создаем input (все токены кроме последнего) и target (все токены кроме первого)
        input_ids = encoded[:-1]
        target_ids = encoded[1:]
        
        # Дополняем паддингом если нужно
        pad_token = self.tokenizer.vocab.get('<PAD>', 0)
        
        while len(input_ids) < self.max_length - 1:
            input_ids.append(pad_token)
            target_ids.append(pad_token)
        
        return torch.tensor(input_ids), torch.tensor(target_ids)

class GPTTrainer:
    def __init__(self, model, tokenizer, device='cpu'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Перемещаем модель на устройство
        self.model.to(device)
        
        # Настраиваем оптимизатор
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.vocab.get('<PAD>', 0))
    
    def train(self, epochs=5, batch_size=8, progress_callback=None):
        """Обучает модель"""
        print("Начинаем обучение...")
        
        # Получаем данные
        texts = get_enhanced_russian_dataset()
        dataset = TextDataset(texts, self.tokenizer, max_length=128)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        if len(dataset) == 0:
            print("Предупреждение: Пустой датасет!")
            return
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                
                # Обнуляем градиенты
                self.optimizer.zero_grad()
                
                # Прямой проход
                outputs = self.model(input_ids)
                
                # Вычисляем loss
                loss = self.criterion(outputs.view(-1, outputs.size(-1)), target_ids.view(-1))
                
                # Обратный проход
                loss.backward()
                
                # Обрезаем градиенты
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                # Шаг оптимизатора
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            
            print(f"Эпоха {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
            
            # Вызываем колбэк прогресса
            if progress_callback:
                progress_callback(epoch, epochs, avg_loss)
        
        print("Обучение завершено!")
    
    def evaluate_sample(self):
        """Генерирует пример текста для оценки качества модели"""
        prompts = [
            "привет",
            "как дела",
            "сегодня хорошая погода",
            "мне нравится",
            "я думаю"
        ]
        
        self.model.eval()
        
        print("\nПримеры генерации:")
        for prompt in prompts:
            try:
                generated = self.model.generate(self.tokenizer, prompt, max_length=20, temperature=0.8)
                print(f"Промпт: '{prompt}' -> Генерация: '{generated}'")
            except Exception as e:
                print(f"Ошибка генерации для '{prompt}': {e}")
