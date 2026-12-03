responses = {
    "hi": "hello",
    "how are you": "i am fine",
    "what is your name": "my name is chatbot",
    "where are you from": "i am from india",
    "good morning": "good morning to you",
    "good night": "sweet dreams",
    "bye": "goodbye",
    "thank you": "you are welcome",
    "who created you": "a student created me",
    "what is ai": "artificial intelligence is the simulation of human intelligence"
}

print("Chatbot Ready!")

while True:
    user = input("You: ").lower()

    if user == "exit":
        break

    print("Bot:", responses.get(user, "I don't understand."))
