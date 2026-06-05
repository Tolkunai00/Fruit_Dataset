import streamlit as st
import requests

api_url = "http://127.0.0.1:8000/predict/"

st.set_page_config(page_title="Fruit Audio", layout="centered")

st.markdown(
    "<h1 style='text-align: center;'>Fruit Audio</h1>",
    unsafe_allow_html=True
)

st.write("### Выберите способ ввода аудио")

if "mode" not in st.session_state:
    st.session_state.mode = None

if "uploaded_file_data" not in st.session_state:
    st.session_state.uploaded_file_data = None

if "recorded_file_data" not in st.session_state:
    st.session_state.recorded_file_data = None

col1, col2 = st.columns(2)

with col1:
    if st.button("Загрузить файл", key="btn_upload"):
        st.session_state.mode = "upload"

with col2:
    if st.button("Записать голос", key="btn_record"):
        st.session_state.mode = "record"

file_to_send = None

if st.session_state.mode == "upload":
    uploaded_file = st.file_uploader(
        "Загрузите аудио",
        type=["wav", "flac", "ogg", "mp3"],
        key="uploader_audio"
    )

    if uploaded_file is not None:
        st.session_state.uploaded_file_data = {
            "name": uploaded_file.name,
            "bytes": uploaded_file.getvalue(),
            "type": uploaded_file.type or "application/octet-stream"
        }
        st.session_state.recorded_file_data = None

if st.session_state.mode == "record":
    st.write("Запись")
    audio_value = st.audio_input(" ", key="recorder_audio")

    if audio_value is not None:
        st.session_state.recorded_file_data = {
            "name": audio_value.name if hasattr(audio_value, "name") else "recorded_audio.wav",
            "bytes": audio_value.getvalue(),
            "type": audio_value.type if hasattr(audio_value, "type") and audio_value.type else "application/octet-stream"
        }
        st.session_state.uploaded_file_data = None

if st.session_state.uploaded_file_data:
    st.audio(st.session_state.uploaded_file_data["bytes"])
    file_to_send = (
        st.session_state.uploaded_file_data["name"],
        st.session_state.uploaded_file_data["bytes"],
        st.session_state.uploaded_file_data["type"]
    )

if st.session_state.recorded_file_data:
    st.audio(st.session_state.recorded_file_data["bytes"])
    file_to_send = (
        st.session_state.recorded_file_data["name"],
        st.session_state.recorded_file_data["bytes"],
        st.session_state.recorded_file_data["type"]
    )

if file_to_send and st.button("Отправить", key="btn_send"):
    with st.spinner("Обработка..."):
        try:
            response = requests.post(
                api_url,
                files={"file": file_to_send},
                timeout=60
            )

            st.write("Статус ответа:", response.status_code)

            if response.status_code == 200:
                result = response.json()
                st.success(f"Результат: {result}")
            else:
                st.error(f"Ошибка запроса к серверу: {response.status_code}")
                try:
                    st.json(response.json())
                except Exception:
                    st.text(response.text)

        except requests.exceptions.ConnectionError:
            st.error("Нет соединения с backend. Проверь, запущен ли FastAPI на 127.0.0.1:8000")
        except Exception as e:
            st.error(f"Произошла ошибка: {e}")