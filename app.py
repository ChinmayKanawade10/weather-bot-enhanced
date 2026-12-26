import streamlit as st
import bot

#STREAMLIT UI
st.title("🌦️ Weather-Bot")
st.subheader("Get your weather report!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])

user_query = st.chat_input("Ask about the weather...")

if user_query:
    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.spinner("Checking the weather..."):
        city = bot.extract_city(user_query)
        if city:
            weather_details = bot.get_weather(city)
            bot_response = bot.generate_response(weather_details, user_query)
        else:
            bot_response = "Which city do you mean? Please write its name in the question, for example: Is it raining in Pune?"

    st.chat_message("assistant").markdown(bot_response)
    st.session_state.messages.append({"role": "assistant", "content": bot_response})
