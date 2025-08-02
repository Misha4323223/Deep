import re
import json
from collections import Counter
from typing import List, Dict, Set
import math

class AdvancedRussianTokenizer:
    """
    Продвинутый токенизатор для русского языка, вдохновленный DeepPavlov
    Включает морфологическое разложение, подслова и лучшую обработку русского текста
    """
    
    def __init__(self):
        self.vocab = {}
        self.idx_to_token = {}
        self.vocab_size = 0
        
        # Специальные токены
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1, 
            '<START>': 2,
            '<END>': 3,
            '<MASK>': 4
        }
        
        # Русские морфемы и суффиксы для подслов
        self.russian_morphemes = {
            # Приставки
            'без', 'в', 'вз', 'во', 'вс', 'до', 'за', 'из', 'на', 'над', 
            'не', 'о', 'об', 'от', 'пере', 'по', 'под', 'пре', 'при', 'про',
            'раз', 'с', 'со', 'у', 'через',
            
            # Суффиксы
            'ость', 'ение', 'ание', 'тель', 'ист', 'ник', 'щик', 'чик',
            'ск', 'н', 'енн', 'ованн', 'еват', 'оват', 'ущ', 'ющ', 'ащ', 'ящ',
            
            # Окончания
            'ый', 'ая', 'ое', 'ые', 'ой', 'ей', 'их', 'ими', 'ах', 'ов',
            'ам', 'ами', 'ах', 'у', 'ю', 'е', 'и', 'ы', 'а', 'я', 'о'
        }
    
    def _normalize_text(self, text: str) -> str:
        """Нормализация русского текста"""
        # Приводим к нижнему регистру
        text = text.lower()
        
        # Заменяем ё на е (стандартизация)
        text = text.replace('ё', 'е')
        
        # Убираем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _split_by_morphemes(self, word: str) -> List[str]:
        """Разбивает слово на морфемы (простая версия)"""
        if len(word) <= 3:
            return [word]
        
        parts = []
        remaining = word
        
        # Ищем приставки
        for morpheme in sorted(self.russian_morphemes, key=len, reverse=True):
            if remaining.startswith(morpheme) and len(remaining) > len(morpheme):
                parts.append(morpheme)
                remaining = remaining[len(morpheme):]
                break
        
        # Ищем суффиксы
        for morpheme in sorted(self.russian_morphemes, key=len, reverse=True):
            if remaining.endswith(morpheme) and len(remaining) > len(morpheme):
                if remaining != morpheme:  # Не берем если это все слово
                    root = remaining[:-len(morpheme)]
                    if len(root) >= 2:  # Корень должен быть не менее 2 символов
                        parts.append(root)
                        parts.append(morpheme)
                        return parts if parts else [word]
        
        # Если морфемы не найдены, возвращаем исходное слово
        if remaining:
            parts.append(remaining)
        
        return parts if parts else [word]
    
    def _tokenize_advanced(self, text: str) -> List[str]:
        """Продвинутая токенизация с учетом русской морфологии"""
        text = self._normalize_text(text)
        
        # Разделяем по знакам препинания и пробелам
        tokens = []
        current_word = ""
        
        for char in text:
            if char.isalnum():
                current_word += char
            else:
                if current_word:
                    # Разбиваем слово на морфемы
                    if len(current_word) > 4 and re.match(r'[а-я]+', current_word):
                        morphemes = self._split_by_morphemes(current_word)
                        tokens.extend(morphemes)
                    else:
                        tokens.append(current_word)
                    current_word = ""
                
                if char.strip():  # Добавляем знаки препинания
                    tokens.append(char)
        
        if current_word:
            if len(current_word) > 4 and re.match(r'[а-я]+', current_word):
                morphemes = self._split_by_morphemes(current_word)
                tokens.extend(morphemes)
            else:
                tokens.append(current_word)
        
        return [token for token in tokens if token.strip()]
    
    def build_vocab(self, texts: List[str], max_vocab_size: int = 5000):
        """Строит продвинутый словарь с морфологическим анализом"""
        print("Строим продвинутый словарь с морфологическим анализом...")
        
        # Собираем все токены
        all_tokens = []
        for text in texts:
            tokens = self._tokenize_advanced(text)
            all_tokens.extend(tokens)
        
        # Считаем частоты
        token_counts = Counter(all_tokens)
        
        # Добавляем часто встречающиеся морфемы
        morpheme_bonus = {}
        for token in token_counts:
            if token in self.russian_morphemes:
                morpheme_bonus[token] = token_counts[token] * 2  # Бонус за морфему
        
        # Объединяем счетчики
        for token, bonus in morpheme_bonus.items():
            token_counts[token] = bonus
        
        # Берем самые частые токены
        most_common = token_counts.most_common(max_vocab_size - len(self.special_tokens))
        
        # Строим словарь
        self.vocab = self.special_tokens.copy()
        self.idx_to_token = {v: k for k, v in self.special_tokens.items()}
        
        # Добавляем обычные токены
        for i, (token, _) in enumerate(most_common):
            if token not in self.vocab:
                idx = len(self.special_tokens) + i
                self.vocab[token] = idx
                self.idx_to_token[idx] = token
        
        self.vocab_size = len(self.vocab)
        print(f"Продвинутый словарь построен. Размер: {self.vocab_size}")
        
        # Показываем статистику
        morpheme_count = sum(1 for token in self.vocab if token in self.russian_morphemes)
        print(f"Морфем в словаре: {morpheme_count}")
        
        return self.vocab
    
    def encode(self, text: str) -> List[int]:
        """Кодирует текст в последовательность индексов"""
        tokens = self._tokenize_advanced(text)
        
        # Добавляем токен начала
        encoded = [self.vocab.get('<START>', 2)]
        
        # Кодируем токены
        for token in tokens:
            idx = self.vocab.get(token, self.vocab.get('<UNK>', 1))
            encoded.append(idx)
        
        # Добавляем токен конца
        encoded.append(self.vocab.get('<END>', 3))
        
        return encoded
    
    def decode(self, indices: List[int]) -> str:
        """Декодирует последовательность индексов в текст"""
        tokens = []
        
        for idx in indices:
            token = self.idx_to_token.get(idx, '<UNK>')
            
            # Пропускаем специальные токены при декодировании
            if token not in ['<PAD>', '<START>', '<END>', '<UNK>', '<MASK>']:
                tokens.append(token)
        
        # Склеиваем токены с умной обработкой пробелов
        result = ""
        for i, token in enumerate(tokens):
            if i == 0:
                result = token
            elif token in '.,!?;:':
                result += token
            elif len(token) == 1 and not token.isalnum():
                result += token
            else:
                result += " " + token
        
        return result
    
    def save_vocab(self, filepath: str):
        """Сохраняет продвинутый словарь в файл"""
        vocab_data = {
            'vocab': self.vocab,
            'special_tokens': self.special_tokens,
            'morphemes_count': sum(1 for token in self.vocab if token in self.russian_morphemes)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)
    
    def load_vocab(self, filepath: str):
        """Загружает продвинутый словарь из файла"""
        with open(filepath, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        self.vocab = vocab_data['vocab']
        self.idx_to_token = {int(v): k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        
        morphemes_count = vocab_data.get('morphemes_count', 0)
        print(f"Продвинутый словарь загружен. Размер: {self.vocab_size}, морфем: {morphemes_count}")