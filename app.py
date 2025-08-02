import streamlit as st
import torch
import os
from model import MiniGPT
from advanced_tokenizer import AdvancedRussianTokenizer
from trainer import GPTTrainer
from enhanced_dataset import get_enhanced_russian_dataset

# Настройка страницы
st.set_page_config(
    page_title="Мини-GPT чат",
    page_icon="💬",
    layout="centered"
)

# Инициализация сессии
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'model_initialized' not in st.session_state:
    st.session_state.model_initialized = False

def load_or_create_model():
    """Загружает существующую модель или создает новую"""
    tokenizer = AdvancedRussianTokenizer()
    
    # Проверяем существование сохраненной модели
    if os.path.exists('mini_gpt_model.pth') and os.path.exists('advanced_tokenizer_vocab.json'):
        try:
            # Загружаем токенизатор
            tokenizer.load_vocab('advanced_tokenizer_vocab.json')
            
            # Создаем модель с правильным размером словаря
            model = MiniGPT(
                vocab_size=len(tokenizer.vocab),
                max_seq_len=128,
                embed_dim=384,
                num_heads=8,
                num_layers=6,
                dropout=0.1
            )
            
            # Загружаем веса модели
            model.load_state_dict(torch.load('mini_gpt_model.pth', map_location='cpu'))
            model.eval()
            
            st.session_state.trained = True
            st.success("Модель успешно загружена!")
            return model, tokenizer
            
        except Exception as e:
            st.warning(f"Ошибка при загрузке модели: {e}. Создаем новую модель.")
    
    # Создаем новую модель
    dataset = get_enhanced_russian_dataset()
    tokenizer.build_vocab(dataset, max_vocab_size=5000)
    
    model = MiniGPT(
        vocab_size=len(tokenizer.vocab),
        max_seq_len=128,
        embed_dim=384,
        num_heads=8,
        num_layers=6,
        dropout=0.1
    )
    
    return model, tokenizer

def generate_text(model, tokenizer, prompt, max_length=50, temperature=0.7):
    """Генерирует текст на основе промпта с улучшенным sampling"""
    return model.generate(
        tokenizer=tokenizer, 
        prompt=prompt, 
        max_length=max_length, 
        temperature=temperature,
        top_k=50,
        top_p=0.9
    )

def initialize_model_auto():
    """Автоматически инициализирует модель при первом запуске"""
    if not st.session_state.model_initialized:
        with st.spinner("Загружаем модель..."):
            model, tokenizer = load_or_create_model()
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.model_initialized = True
            
            # Автоматически обучаем модель если она не обучена
            if not st.session_state.trained:
                with st.spinner("Обучаем модель (это займет немного времени)..."):
                    trainer = GPTTrainer(st.session_state.model, st.session_state.tokenizer)
                    trainer.train(epochs=10)
                    
                    # Сохраняем модель
                    torch.save(st.session_state.model.state_dict(), 'mini_gpt_model.pth')
                    st.session_state.tokenizer.save_vocab('advanced_tokenizer_vocab.json')
                    st.session_state.trained = True

def main():
    st.title("💬 Мини-GPT чат")
    st.markdown("Поговорите с нейросетью на русском языке")
    
    # Автоматически инициализируем модель
    initialize_model_auto()
    
    # Чат интерфейс
    st.markdown("---")
    
    # Отображение истории чата
    for i, (user_msg, bot_msg) in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(user_msg)
        with st.chat_message("assistant"):
            st.write(bot_msg)
    
    # Поле ввода
    user_input = st.chat_input("Напишите что-нибудь...")
    
    if user_input and st.session_state.model is not None:
        # Показываем сообщение пользователя
        with st.chat_message("user"):
            st.write(user_input)
        
        # Генерируем ответ
        with st.chat_message("assistant"):
            with st.spinner("Думаю..."):
                try:
                    generated_text = generate_text(
                        st.session_state.model,
                        st.session_state.tokenizer,
                        user_input,
                        max_length=30,
                        temperature=0.8
                    )
                    
                    if not generated_text.strip():
                        generated_text = "Извините, не могу придумать ответ. Попробуйте другой вопрос."
                    
                    st.write(generated_text)
                    
                except Exception as e:
                    st.write(f"Произошла ошибка: {str(e)}")
                    generated_text = "Извините, произошла ошибка."
        
        # Сохраняем в историю
        st.session_state.chat_history.append((user_input, generated_text))
        
        # Ограничиваем историю последними 15 сообщениями
        if len(st.session_state.chat_history) > 15:
            st.session_state.chat_history = st.session_state.chat_history[-15:]
        
        # Перезапускаем для обновления
        st.rerun()
    
    # Кнопка очистки в боковой панели
    with st.sidebar:
        st.header("Управление")
        if st.button("🗑️ Очистить историю чата"):
            st.session_state.chat_history = []
            st.rerun()
        
        # Показываем статус модели
        if st.session_state.model is not None:
            st.success("✅ Модель загружена")
            if st.session_state.trained:
                st.success("✅ Модель обучена")
        
        # Простые настройки
        st.markdown("**Подсказки:**")
        st.markdown("- Пишите простые фразы")
        st.markdown("- Задавайте вопросы")
        st.markdown("- Обсуждайте повседневные темы")

if __name__ == "__main__":
    main()
