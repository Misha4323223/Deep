"""
Streamlit приложение с интеграцией DeepPavlov
Полноценная русская нейросеть на основе готовых компонентов DeepPavlov
"""

import streamlit as st
import os
from deeppavlov_integration import initialize_deeppavlov_model, get_deeppavlov_response

# Настройка страницы
st.set_page_config(
    page_title="Мини-GPT с DeepPavlov",
    page_icon="🤖",
    layout="wide"
)

# Инициализация сессии
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'model_initialized' not in st.session_state:
    st.session_state.model_initialized = False
if 'initialization_error' not in st.session_state:
    st.session_state.initialization_error = None

def initialize_model_once():
    """Инициализирует модель один раз при загрузке"""
    if not st.session_state.model_initialized:
        with st.spinner("Загружаем модель DeepPavlov (это может занять несколько минут)..."):
            try:
                success = initialize_deeppavlov_model()
                if success:
                    st.session_state.model_initialized = True
                    st.success("Модель DeepPavlov успешно загружена!")
                else:
                    st.session_state.initialization_error = "Не удалось загрузить модель DeepPavlov"
                    st.error("Ошибка загрузки модели DeepPavlov")
            except Exception as e:
                st.session_state.initialization_error = str(e)
                st.error(f"Ошибка инициализации: {e}")

def main():
    st.title("🤖 Мини-GPT с DeepPavlov")
    st.markdown("**Полноценная русская нейросеть на основе DeepPavlov**")
    
    # Инициализируем модель
    initialize_model_once()
    
    # Показываем статус модели
    if st.session_state.initialization_error:
        st.error(f"Ошибка модели: {st.session_state.initialization_error}")
        if st.button("Попробовать снова"):
            st.session_state.model_initialized = False
            st.session_state.initialization_error = None
            st.rerun()
        return
    
    if not st.session_state.model_initialized:
        st.info("Инициализация модели...")
        return
    
    # Интерфейс чата
    st.markdown("---")
    
    # Показать историю чата
    for i, (user_msg, bot_msg) in enumerate(st.session_state.chat_history):
        with st.container():
            st.markdown(f"**Вы:** {user_msg}")
            st.markdown(f"**Нейросеть:** {bot_msg}")
            st.markdown("---")
    
    # Поле ввода
    user_input = st.text_input(
        "Напишите сообщение:",
        placeholder="Привет! Как дела?",
        key="user_input"
    )
    
    # Кнопки
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        send_button = st.button("Отправить", type="primary")
    
    with col2:
        clear_button = st.button("Очистить историю")
    
    # Обработка ввода
    if send_button and user_input.strip():
        with st.spinner("Генерирую ответ..."):
            try:
                response = get_deeppavlov_response(user_input.strip())
                
                # Добавляем в историю
                st.session_state.chat_history.append((user_input.strip(), response))
                
                # Очищаем поле ввода
                st.rerun()
                
            except Exception as e:
                st.error(f"Ошибка генерации ответа: {e}")
    
    # Очистка истории
    if clear_button:
        st.session_state.chat_history = []
        st.rerun()
    
    # Информация о модели
    with st.sidebar:
        st.header("О модели")
        st.markdown("""
        **DeepPavlov Integration**
        
        ✅ Готовая русская диалоговая модель
        ✅ Профессиональная архитектура  
        ✅ Высокое качество генерации
        ✅ Оптимизированная для русского языка
        
        **Возможности:**
        - Естественный диалог на русском
        - Понимание контекста  
        - Качественные ответы
        - Быстрая генерация
        - Fallback режим при недоступности моделей
        
        **Статус загрузки:**
        """)
        
        if st.session_state.model_initialized:
            st.success("Модель готова к работе")
        else:
            st.warning("Модель загружается...")

if __name__ == "__main__":
    main()